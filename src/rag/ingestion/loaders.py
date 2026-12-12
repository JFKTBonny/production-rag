"""Turn files into clean ``Document`` objects.

Garbage in, garbage out applies to RAG more than to anything else: if the
loader keeps navigation menus, cookie banners or broken PDF hyphenation, those
fragments get embedded, retrieved and shown to the LLM.

Design choices
--------------
* **Structure is preserved as Markdown headings.** HTML <h1>-<h6> are rewritten
  to ``#`` headings so the chunker can track *where* each chunk lives
  (see chunking.py). This single trick noticeably improves retrieval.
* **One bad file never kills a batch.** Errors are logged with the path and
  the loader moves on; ingestion reports how many files failed.
* **Source ids are stable.** We use the path relative to the current working
  directory so the same file always maps to the same id, which is what makes
  incremental re-indexing and evaluation ground truth possible.
* **Optional formats are optional dependencies.** PDF and HTML support needs
  ``pip install production-rag[loaders]``; Markdown and text always work.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from rag.models import Document

log = logging.getLogger(__name__)

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst"}
HTML_SUFFIXES = {".html", ".htm"}
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | HTML_SUFFIXES | PDF_SUFFIXES

_MD_TITLE_RE = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.MULTILINE)


def source_id(path: Path) -> str:
    """Stable id: path relative to the CWD when possible, else absolute."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def normalize_text(text: str) -> str:
    """Make whitespace predictable without destroying structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = text.replace("\u00a0", " ")  # non-breaking spaces break keyword search
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join words hyphenated across lines (PDFs)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line
    return text.strip()


def _load_text(path: Path) -> tuple[str, str | None]:
    text = path.read_text(encoding="utf-8", errors="replace")
    match = _MD_TITLE_RE.search(text)
    return text, (match.group(1).strip() if match else None)


def _load_html(path: Path) -> tuple[str, str | None]:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError("HTML support needs: pip install 'production-rag[loaders]'") from exc

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    # Boilerplate that would otherwise pollute every chunk of every page.
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else None
    # Rewrite headings as Markdown so the chunker sees the document outline.
    for level in range(1, 7):
        for h in soup.find_all(f"h{level}"):
            h.replace_with(f"\n\n{'#' * level} {h.get_text(' ', strip=True)}\n\n")
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
    body = soup.body or soup
    return body.get_text("\n"), title


def _load_pdf(path: Path) -> tuple[str, str | None]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support needs: pip install 'production-rag[loaders]'") from exc

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    if not any(p.strip() for p in pages):
        # Scanned PDF: there is no text layer. Needs OCR (e.g. Tesseract,
        # a cloud OCR API, or a vision model) - out of scope here, but we log
        # loudly instead of silently indexing nothing.
        log.warning("pdf has no extractable text (scanned?)", extra={"path": str(path)})
    meta_title = reader.metadata.title if reader.metadata and reader.metadata.title else None
    return "\n\n".join(pages), meta_title


def load_file(path: Path) -> Document:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        raw, title = _load_text(path)
    elif suffix in HTML_SUFFIXES:
        raw, title = _load_html(path)
    elif suffix in PDF_SUFFIXES:
        raw, title = _load_pdf(path)
    else:
        raise ValueError(f"unsupported file type: {suffix}")

    stat = path.stat()
    return Document(
        source=source_id(path),
        text=normalize_text(raw),
        title=title or path.stem.replace("-", " ").replace("_", " ").title(),
        metadata={
            "file_type": suffix.lstrip("."),
            "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
            "size_bytes": stat.st_size,
        },
    )


def iter_files(root: Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_SUFFIXES
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )


def iter_documents(root: Path, errors: list[str] | None = None) -> Iterator[Document]:
    """Yield a Document for every supported file under ``root``.

    Failures are appended to ``errors`` (if given) and logged, never raised.
    """
    for path in iter_files(root):
        try:
            doc = load_file(path)
        except Exception as exc:
            log.exception("failed to load file", extra={"path": str(path)})
            if errors is not None:
                errors.append(f"{path}: {exc}")
            continue
        if not doc.text:
            log.warning("skipping empty document", extra={"path": str(path)})
            continue
        yield doc

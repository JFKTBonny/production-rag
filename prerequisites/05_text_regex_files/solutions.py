"""Module 05 reference solutions. Try the exercises first!"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_CITATION_RE = re.compile(r"\[(\d+)\]")
# Lazily take characters up to [.!?] followed by whitespace, or the end of the
# text; then swallow the whitespace. Every character lands in exactly one match.
_SENTENCE_RE = re.compile(r".+?(?:[.!?](?=\s)|$)\s*", re.DOTALL)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = "\n".join(line.rstrip(" \t") for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_heading(line: str) -> tuple[int, str] | None:
    m = _HEADING_RE.match(line)
    return (len(m.group(1)), m.group(2)) if m else None


def extract_citations(text: str, num_sources: int) -> tuple[str, list[int]]:
    seen: dict[int, None] = {}  # dicts keep insertion order: an ordered set

    def replace(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if 1 <= n <= num_sources:
            seen.setdefault(n, None)
            return m.group(0)
        return ""

    cleaned = _CITATION_RE.sub(replace, text)
    return cleaned, list(seen)


def split_sentences(text: str) -> list[str]:
    return _SENTENCE_RE.findall(text)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_documents(root: Path, suffixes: tuple[str, ...] = (".md", ".txt")) -> list[str]:
    root = Path(root)
    wanted = {s.lower() for s in suffixes}
    found = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in wanted:
            continue
        rel = path.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        found.append(rel.as_posix())
    return sorted(found)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))

"""Turn the model's [n] markers into verifiable Citation objects.

Never trust citations blindly. Models occasionally cite [7] when only six
sources were provided. Such a citation points at nothing, so we remove it from
the text and log it: a rising rate of invalid citations is an early warning
that a prompt or model change has degraded grounding.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from rag.generation.prompts import NO_ANSWER_TOKEN
from rag.models import Citation, RetrievedChunk

log = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d{1,3})\]")
_SNIPPET_CHARS = 240


def is_no_answer(text: str) -> bool:
    """True when the model abstained. Tolerates stray whitespace/punctuation."""
    return text.strip().strip(".").strip() == NO_ANSWER_TOKEN or not text.strip()


def _snippet(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _SNIPPET_CHARS else text[: _SNIPPET_CHARS - 1].rstrip() + "…"


def extract_citations(text: str, contexts: Sequence[RetrievedChunk]) -> tuple[str, list[Citation]]:
    """Return (cleaned_text, citations ordered by first appearance)."""
    invalid: list[int] = []
    seen: dict[int, Citation] = {}

    def replace(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if not 1 <= n <= len(contexts):
            invalid.append(n)
            return ""
        if n not in seen:
            chunk = contexts[n - 1]
            seen[n] = Citation(
                number=n,
                chunk_id=chunk.id,
                source=chunk.document_source,
                header=chunk.header,
                snippet=_snippet(chunk.text),
            )
        return match.group(0)

    cleaned = _CITATION_RE.sub(replace, text)
    if invalid:
        cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)  # tidy " ." left behind
        log.warning("invalid citations removed", extra={"invalid": invalid})
    return cleaned.strip(), list(seen.values())

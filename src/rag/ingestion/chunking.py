"""Split Documents into retrievable Chunks.

Chunking is the most under-rated decision in a RAG system. Retrieval can only
ever return what the chunker produced, so a chunk that cuts a sentence in half,
or mixes two unrelated sections, caps your answer quality no matter how good
the embedding model or LLM is.

The algorithm (structure-aware recursive splitting)
---------------------------------------------------
1. **Sections.** Split the document at Markdown headings, remembering the
   heading path ("Refunds > Enterprise"). Chunks never cross a section
   boundary, so one chunk never mixes two topics. Headings inside fenced code
   blocks are ignored.

2. **Pieces.** If a section is over budget, split it recursively on the
   "strongest" separator available: blank line (paragraph), newline, sentence
   end, then space. Only when all else fails do we cut mid-word.

3. **Sentences.** Each piece is further cut into sentences. Sentences are the
   unit we *merge* and *overlap* with, so overlap always repeats whole
   sentences rather than half a word.

4. **Merge with overlap.** Greedily pack sentences into chunks up to the token
   budget. When a chunk is full, the next one starts with the last few
   sentences of the previous one (up to ``overlap_tokens``), so a fact that
   straddles a boundary is fully present in at least one chunk.

Separators are kept attached to the text, so joining pieces reproduces the
original text exactly (tested in tests/test_chunking.py).

Trade-offs worth knowing
------------------------
* Token counts are summed per sentence; BPE tokenization of the joined text can
  differ by a token or two. Keep a margin below the embedding model's limit.
* Very short sections produce small chunks. That is usually fine (they are
  precise), but if your corpus is full of one-line sections, consider merging
  siblings under a common parent heading.
* Tables and code are split like prose. For code-heavy corpora, use a
  language-aware splitter (e.g. by function) instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag.ingestion.tokens import TokenCounter, approx_token_count
from rag.models import Chunk, Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
# Lazily take characters up to a sentence end followed by whitespace (or the end
# of the text), then swallow the trailing whitespace. Every character of the
# input belongs to exactly one match, so "".join(matches) == input.
_SENTENCE_RE = re.compile(r".+?(?:[.!?](?=\s)|$)\s*", re.DOTALL)
SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True, slots=True)
class Section:
    heading_path: tuple[str, ...]
    text: str


def split_sections(text: str) -> list[Section]:
    """Split Markdown text into sections keyed by their heading path."""
    sections: list[Section] = []
    path: list[tuple[int, str]] = []  # stack of (level, title)
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(Section(tuple(title for _, title in path), body))
        buffer.clear()

    for line in text.split("\n"):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue
        match = None if in_fence else _HEADING_RE.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2).strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, title))
        else:
            buffer.append(line)
    flush()
    return sections


def _hard_split(text: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Last resort: cut by characters (e.g. a 5,000-char URL or base64 blob)."""
    out: list[str] = []
    start = 0
    total = max(count(text), 1)
    while start < len(text):
        end = min(len(text), start + max(1, len(text) * max_tokens // total))
        while end > start + 1 and count(text[start:end]) > max_tokens:
            end = start + max(1, int((end - start) * 0.8))
        out.append(text[start:end])
        start = end
    return out


def split_recursive(
    text: str,
    max_tokens: int,
    count: TokenCounter,
    separators: tuple[str, ...] = SEPARATORS,
) -> list[str]:
    """Split ``text`` into pieces of at most ``max_tokens`` using the strongest
    separator that works. Separators stay attached to the preceding piece."""
    if count(text) <= max_tokens:
        return [text]
    if not separators:
        return _hard_split(text, max_tokens, count)

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return split_recursive(text, max_tokens, count, rest)

    out: list[str] = []
    for i, part in enumerate(parts):
        piece = part + sep if i < len(parts) - 1 else part
        if piece:
            out.extend(split_recursive(piece, max_tokens, count, rest))
    return out


def split_sentences(text: str) -> list[str]:
    return _SENTENCE_RE.findall(text)


def merge_with_overlap(
    units: list[str], max_tokens: int, overlap_tokens: int, count: TokenCounter
) -> list[str]:
    """Greedily pack ``units`` into chunks, repeating trailing units as overlap."""
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    sizes = {id(u): count(u) for u in units}  # count each unit once

    for unit in units:
        size = sizes[id(unit)]
        if current and current_tokens + size > max_tokens:
            chunks.append("".join(current))
            # Carry whole trailing units forward, up to the overlap budget.
            tail: list[str] = []
            tail_tokens = 0
            for prev in reversed(current):
                prev_size = sizes[id(prev)]
                if tail_tokens + prev_size > overlap_tokens:
                    break
                tail.insert(0, prev)
                tail_tokens += prev_size
            # The overlap must never push the new chunk over budget.
            while tail and tail_tokens + size > max_tokens:
                tail_tokens -= sizes[id(tail.pop(0))]
            current, current_tokens = tail, tail_tokens
        current.append(unit)
        current_tokens += size

    if current:
        chunks.append("".join(current))
    return [c.strip() for c in chunks if c.strip()]


def chunk_text(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    count: TokenCounter = approx_token_count,
) -> list[str]:
    """Chunk one section's text (no heading handling)."""
    units: list[str] = []
    for piece in split_recursive(text, max_tokens, count):
        units.extend(split_sentences(piece))
    return merge_with_overlap(units, max_tokens, overlap_tokens, count)


def chunk_document(
    doc: Document,
    max_tokens: int = 350,
    overlap_tokens: int = 50,
    count: TokenCounter = approx_token_count,
) -> list[Chunk]:
    """Split a Document into Chunks that respect its heading structure."""
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")

    chunks: list[Chunk] = []
    for section in split_sections(doc.text):
        # The document title usually duplicates the top-level H1; drop it from
        # the path so headers read "Refund Policy > Enterprise", not
        # "Refund Policy > Refund Policy > Enterprise".
        path = section.heading_path
        if path and doc.title and path[0].strip().lower() == doc.title.strip().lower():
            path = path[1:]
        for text in chunk_text(section.text, max_tokens, overlap_tokens, count):
            chunks.append(
                Chunk(
                    document_source=doc.source,
                    index=len(chunks),
                    text=text,
                    token_count=count(text),
                    title=doc.title,
                    heading_path=path,
                    metadata=dict(doc.metadata),
                )
            )
    return chunks

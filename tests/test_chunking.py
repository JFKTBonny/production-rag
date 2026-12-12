from itertools import pairwise

from rag.ingestion import approx_token_count, chunk_document
from rag.ingestion.chunking import (
    chunk_text,
    merge_with_overlap,
    split_recursive,
    split_sections,
    split_sentences,
)
from rag.models import Document

count = approx_token_count


def test_sections_track_heading_path():
    text = "# Guide\nintro\n## Install\nsteps\n### Linux\napt\n## Usage\nrun it"
    sections = split_sections(text)
    assert [s.heading_path for s in sections] == [
        ("Guide",),
        ("Guide", "Install"),
        ("Guide", "Install", "Linux"),
        ("Guide", "Usage"),  # popping back up a level works
    ]
    assert sections[2].text == "apt"


def test_headings_inside_code_fences_are_ignored():
    text = "# Doc\n```bash\n# this is a comment, not a heading\necho hi\n```\nafter"
    sections = split_sections(text)
    assert len(sections) == 1
    assert "# this is a comment" in sections[0].text


def test_sentence_split_is_lossless():
    text = "First sentence. Second one!  Third?\n\nNew paragraph with 3.14 in it. End"
    assert "".join(split_sentences(text)) == text
    assert len(split_sentences(text)) == 5


def test_recursive_split_respects_budget_and_is_lossless():
    paragraph = "word " * 300  # ~375 tokens with the approx counter
    text = f"{paragraph}\n\n{paragraph}"
    pieces = split_recursive(text, 100, count)
    assert all(count(p) <= 100 for p in pieces)
    assert "".join(pieces) == text


def test_hard_split_for_unbreakable_text():
    blob = "x" * 5000  # no separators at all, e.g. base64
    pieces = split_recursive(blob, 100, count)
    assert all(count(p) <= 100 for p in pieces)
    assert "".join(pieces) == blob


def test_merge_overlap_repeats_whole_trailing_units():
    units = [f"Sentence number {i} is here. " for i in range(20)]  # ~8 tokens each
    chunks = merge_with_overlap(units, max_tokens=40, overlap_tokens=10, count=count)
    assert len(chunks) > 1
    for prev, nxt in pairwise(chunks):
        first_sentence_of_next = nxt.split(". ")[0] + "."
        assert first_sentence_of_next in prev  # overlap: the boundary is in both chunks
    assert all(count(c) <= 40 for c in chunks)


def test_zero_overlap_produces_disjoint_chunks():
    units = [f"S{i}. " for i in range(50)]
    chunks = merge_with_overlap(units, max_tokens=10, overlap_tokens=0, count=count)
    joined = " ".join(chunks)
    for i in range(50):
        assert joined.count(f"S{i}.") == 1


def test_chunk_text_every_sentence_survives():
    text = " ".join(f"Fact {i} is important." for i in range(200))
    chunks = chunk_text(text, max_tokens=60, overlap_tokens=10, count=count)
    for i in range(200):
        assert any(f"Fact {i} is" in c for c in chunks), i


def test_chunk_document_headers_and_ids():
    doc = Document(
        source="docs/refunds.md",
        title="Refund Policy",
        text="# Refund Policy\nIntro text.\n## Annual plans\nRefunds within 14 days.",
    )
    chunks = chunk_document(doc, max_tokens=50, overlap_tokens=5, count=count)
    assert [c.heading_path for c in chunks] == [(), ("Annual plans",)]  # H1 == title is dropped
    assert chunks[1].header == "Refund Policy > Annual plans"
    assert chunks[1].embedding_text().startswith("Refund Policy > Annual plans\n\n")
    assert [c.index for c in chunks] == [0, 1]
    assert len({c.id for c in chunks}) == 2


def test_chunk_ids_are_stable_across_runs():
    doc = Document(source="a.md", text="# A\nsome text here. more text.", title="A")
    first = [c.id for c in chunk_document(doc, 50, 5, count)]
    second = [c.id for c in chunk_document(doc, 50, 5, count)]
    assert first == second

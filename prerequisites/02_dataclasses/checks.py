import dataclasses
import hashlib


def _chunk(m, **kw):
    base = {"source": "refunds.md", "index": 0, "text": "Refunds within 14 days."}
    base.update(kw)
    return m.Chunk(**base)


def check_chunk_is_frozen_dataclass(m):
    """Chunk is a frozen, slotted dataclass with the right fields"""
    c = _chunk(m)
    assert dataclasses.is_dataclass(c), "decorate Chunk with @dataclass"
    names = [f.name for f in dataclasses.fields(c)]
    assert names == ["source", "index", "text", "title", "heading_path", "metadata"], names
    try:
        c.text = "x"
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("Chunk must be frozen")
    assert not hasattr(c, "__dict__"), "use slots=True"


def check_chunk_defaults(m):
    """defaults: title None, heading_path (), metadata a fresh dict"""
    a, b = _chunk(m), _chunk(m, index=1)
    assert a.title is None and a.heading_path == ()
    assert a.metadata == {} and a.metadata is not b.metadata, "each instance needs its own dict"


def check_chunk_validation(m):
    """__post_init__ rejects a negative index and empty text"""
    for kw in ({"index": -1}, {"text": "   "}, {"text": ""}):
        try:
            _chunk(m, **kw)
        except ValueError:
            continue
        raise AssertionError(f"Chunk(**{kw}) should raise ValueError")


def check_chunk_header(m):
    """header joins title and heading path, skipping empty parts"""
    assert _chunk(m, title="Refunds", heading_path=("Annual",)).header == "Refunds > Annual"
    assert _chunk(m, heading_path=("A", "B")).header == "A > B"
    assert _chunk(m).header == ""


def check_chunk_id(m):
    """id is a stable, content-based hash"""
    c = _chunk(m)
    expected = hashlib.sha256(b"refunds.md|0|Refunds within 14 days.").hexdigest()[:16]
    assert c.id == expected, f"expected {expected}, got {c.id}"
    assert c.id == _chunk(m).id, "same content -> same id"
    assert c.id != _chunk(m, index=1).id


def check_embedding_text(m):
    """embedding_text prepends the header when there is one"""
    assert _chunk(m, title="T").embedding_text() == "T\n\nRefunds within 14 days."
    assert _chunk(m).embedding_text() == "Refunds within 14 days."


def check_retrieved_chunk(m):
    """RetrievedChunk is mutable and score follows the priority order"""
    r = m.RetrievedChunk(id="1", text="t")
    assert r.score == 0.0
    r.scores["keyword"] = 0.2
    assert r.score == 0.2
    r.scores["vector"] = 0.7
    assert r.score == 0.7
    r.scores["rerank"] = 0.95
    assert r.score == 0.95
    assert m.RetrievedChunk(id="2", text="t").scores == {}, "scores must not be shared"


def check_helpers(m):
    """retitle copies via replace; to_retrieved converts"""
    c = _chunk(m, title="Old")
    c2 = m.retitle(c, "New")
    assert c2.title == "New" and c.title == "Old" and c2.text == c.text
    r = m.to_retrieved(c, 0.5)
    assert (r.id, r.text, r.scores) == (c.id, c.text, {"vector": 0.5})


CHECKS = [
    check_chunk_is_frozen_dataclass,
    check_chunk_defaults,
    check_chunk_validation,
    check_chunk_header,
    check_chunk_id,
    check_embedding_text,
    check_retrieved_chunk,
    check_helpers,
]

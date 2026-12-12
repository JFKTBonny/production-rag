import hashlib
import tempfile
from pathlib import Path


def check_normalize_whitespace(m):
    """normalize_whitespace cleans line endings, NBSP, trailing space, blank runs"""
    raw = "  Title\u00a0here  \r\n\r\n\r\n\r\nBody\t \rEnd  \n"
    assert m.normalize_whitespace(raw) == "Title here\n\nBody\nEnd", repr(
        m.normalize_whitespace(raw)
    )
    assert m.normalize_whitespace("a\n\nb") == "a\n\nb", "two newlines must be kept"


def check_parse_heading(m):
    """parse_heading handles levels, spacing and non-headings"""
    cases = {
        "## Annual plans": (2, "Annual plans"),
        "###  Spaced  ": (3, "Spaced"),
        "# E-4012: storage quorum lost": (1, "E-4012: storage quorum lost"),
        "#NoSpace": None,
        "####### Too deep": None,
        "text # not": None,
        "": None,
    }
    for line, expected in cases.items():
        got = m.parse_heading(line)
        assert got == expected, f"parse_heading({line!r}) = {got!r}, expected {expected!r}"


def check_extract_citations(m):
    """extract_citations keeps valid citations in first-appearance order"""
    text, nums = m.extract_citations("A [2]. B [1][2]. C [9].", 2)
    assert nums == [2, 1], nums
    assert text == "A [2]. B [1][2]. C .", repr(text)
    assert m.extract_citations("No citations.", 3) == ("No citations.", [])
    assert m.extract_citations("Zero [0].", 3) == ("Zero .", []), "[0] is invalid"


def check_split_sentences(m):
    """split_sentences is lossless and doesn't split on decimals"""
    text = "Pi is 3.14. Next!  Last"
    assert m.split_sentences(text) == ["Pi is 3.14. ", "Next!  ", "Last"], m.split_sentences(text)
    multi = "First line.\nSecond? Yes.\n\nNew para"
    parts = m.split_sentences(multi)
    assert "".join(parts) == multi, "joining the sentences must give back the text"
    assert len(parts) == 4, parts
    assert m.split_sentences("") == []


def check_content_hash(m):
    """content_hash is sha256 of the UTF-8 bytes"""
    assert m.content_hash("\u00e9") == hashlib.sha256("\u00e9".encode()).hexdigest()
    assert m.content_hash("a") != m.content_hash("a ")


def check_find_documents(m):
    """find_documents filters suffixes, skips hidden paths, sorts"""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for rel in [
            "b.md",
            "a.TXT",
            "sub/c.md",
            "sub/image.png",
            ".git/config.md",
            "sub/.cache/x.md",
            ".env.md",
        ]:
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
        got = m.find_documents(root)
        assert got == ["a.TXT", "b.md", "sub/c.md"], got
        assert m.find_documents(root, (".png",)) == ["sub/image.png"]


CHECKS = [
    check_normalize_whitespace,
    check_parse_heading,
    check_extract_citations,
    check_split_sentences,
    check_content_hash,
    check_find_documents,
]

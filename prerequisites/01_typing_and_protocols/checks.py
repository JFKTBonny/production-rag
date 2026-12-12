from typing import get_type_hints


def check_first_or_none(m):
    """first_or_none handles empty and non-empty sequences"""
    assert m.first_or_none([3, 4]) == 3
    assert m.first_or_none(("x",)) == "x", "should accept tuples too (Sequence)"
    assert m.first_or_none([]) is None
    assert m.first_or_none("") is None


def check_parse_provider(m):
    """parse_provider normalises and validates"""
    assert m.parse_provider(" OpenAI ") == "openai"
    assert m.parse_provider("local") == "local"
    for bad in ["", "azure", "local2"]:
        try:
            m.parse_provider(bad)
        except ValueError:
            continue
        raise AssertionError(f"parse_provider({bad!r}) should raise ValueError")


def check_count_all(m):
    """count_all applies any callable counter"""
    assert m.count_all(["a b", "c"], lambda s: len(s.split())) == [2, 1]
    assert m.count_all([], len) == []
    assert m.count_all(("ab", "abc"), len) == [2, 3]


def check_longest(m):
    """longest uses the counter, keeps the first on ties, handles empty"""
    assert m.longest(["aaa", "b c d e"], len) == "b c d e"
    assert m.longest(["aaa", "b c d e"], lambda s: len(s.split())) == "b c d e"
    assert m.longest(["ab", "cd"], len) == "ab", "ties: return the first one"
    assert m.longest([], len) is None


def check_vowel_embedder(m):
    """VowelEmbedder satisfies the Embedder protocol without inheriting"""
    e = m.VowelEmbedder()
    assert m.Embedder not in type(e).__mro__, "do not inherit from Embedder: that's the point"
    assert isinstance(e, m.Embedder), "missing model_name, dim or embed_query"
    assert e.model_name == "vowels" and e.dim == 5
    assert e.embed_query("Idea") == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert all(isinstance(x, float) for x in e.embed_query("aaa")), "return floats"


def check_embed_all(m):
    """embed_all works with any conforming object and rejects others"""
    assert m.embed_all(m.VowelEmbedder(), ["a", "uu"]) == [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 2.0],
    ]

    class Other:  # a completely unrelated class with the right shape
        model_name, dim = "len", 1

        def embed_query(self, text):
            return [float(len(text))]

    assert m.embed_all(Other(), ["abc"]) == [[3.0]]
    try:
        m.embed_all(object(), ["x"])
    except TypeError:
        pass
    else:
        raise AssertionError("embed_all(object(), ...) should raise TypeError")


def check_annotations(m):
    """signatures keep their type hints"""
    m.longest(["a"], len)  # must be implemented first
    hints = get_type_hints(m.longest, vars(m))
    assert "return" in hints and "counter" in hints, "keep the annotations on longest"


CHECKS = [
    check_first_or_none,
    check_parse_provider,
    check_count_all,
    check_longest,
    check_vowel_embedder,
    check_embed_all,
    check_annotations,
]

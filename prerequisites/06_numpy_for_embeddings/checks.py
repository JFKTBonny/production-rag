import time

import numpy as np


def check_normalize(m):
    """l2_normalize gives unit rows as float32"""
    X = np.array([[3.0, 4.0], [0.0, 2.0]])
    out = m.l2_normalize(X)
    assert out.dtype == np.float32, f"dtype should be float32, got {out.dtype}"
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 1.0]], rtol=1e-6)
    np.testing.assert_allclose(m.l2_normalize(np.array([0.0, 5.0])), [0.0, 1.0])


def check_normalize_edge_cases(m):
    """l2_normalize keeps zero vectors at zero and doesn't mutate input"""
    X = np.array([[0.0, 0.0], [1.0, 1.0]])
    before = X.copy()
    out = m.l2_normalize(X)
    assert not np.isnan(out).any(), "zero vector produced nan: clip the norm"
    np.testing.assert_array_equal(out[0], [0.0, 0.0])
    np.testing.assert_array_equal(X, before)


def check_top_k_correct(m):
    """cosine_top_k returns the best rows, best first, by cosine"""
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [10.0, 10.0], [-1.0, 0.0]])
    idx, scores = m.cosine_top_k(np.array([2.0, 2.1]), matrix, 2)
    assert list(np.asarray(idx)) == [2, 1], f"got {idx}"
    assert scores[0] >= scores[1]
    assert abs(scores[0] - 0.9994) < 1e-3, "use cosine, not raw dot product"
    idx_all, _ = m.cosine_top_k(np.array([1.0, 0.0]), matrix, 10)
    assert len(idx_all) == 4 and int(idx_all[-1]) == 3


def check_top_k_fast(m):
    """cosine_top_k is vectorised (50k x 128 in well under a second)"""
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(50_000, 128)).astype(np.float32)
    query = matrix[123] + 0.01
    start = time.perf_counter()
    idx, _ = m.cosine_top_k(query, matrix, 5)
    elapsed = time.perf_counter() - start
    assert int(idx[0]) == 123
    assert elapsed < 1.0, f"took {elapsed:.2f}s: avoid Python loops over rows"


def check_assemble(m):
    """assemble_vectors merges cached and fresh rows"""
    cached = {0: np.ones(3), 3: np.full(3, 3.0)}
    fresh = np.array([[7.0] * 3, [8.0] * 3, [9.0] * 3])
    matrix, missing = m.assemble_vectors(5, 3, cached, fresh)
    assert missing == [1, 2, 4]
    assert matrix.dtype == np.float32 and matrix.shape == (5, 3)
    np.testing.assert_array_equal(matrix[:, 0], [1, 7, 8, 3, 9])


def check_assemble_edge_cases(m):
    """assemble_vectors handles all-cached and validates fresh"""
    matrix, missing = m.assemble_vectors(2, 2, {0: np.ones(2), 1: np.ones(2)}, np.zeros((0, 2)))
    assert missing == [] and matrix.sum() == 4
    try:
        m.assemble_vectors(3, 2, {}, np.zeros((2, 2)))
    except ValueError:
        return
    raise AssertionError("wrong number of fresh rows should raise ValueError")


def check_memory(m):
    """index_memory_gb uses the dtype's item size"""
    assert abs(m.index_memory_gb(1_000_000, 384) - 1.536) < 1e-9
    assert abs(m.index_memory_gb(1_000_000, 384, "float64") - 3.072) < 1e-9
    assert abs(m.index_memory_gb(2_000_000, 768, "float16") - 3.072) < 1e-9


def check_rrf(m):
    """rrf_scores fuses ranked lists"""
    scores = m.rrf_scores([[2, 0, 1], [0, 3]], n=5, k=60)
    assert len(scores) == 5
    np.testing.assert_allclose(scores[0], 1 / 62 + 1 / 61)
    np.testing.assert_allclose(scores[2], 1 / 61)
    np.testing.assert_allclose(scores[3], 1 / 62)
    assert scores[4] == 0
    assert int(np.argmax(scores)) == 0, "agreement between retrievers should win"


CHECKS = [
    check_normalize,
    check_normalize_edge_cases,
    check_top_k_correct,
    check_top_k_fast,
    check_assemble,
    check_assemble_edge_cases,
    check_memory,
    check_rrf,
]

"""Module 06 reference solutions. Try the exercises first!"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)  # axis=-1 works for 1-D and 2-D
    return v / np.clip(norms, 1e-12, None)  # division creates a new array: input untouched


def cosine_top_k(query: np.ndarray, matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    scores = l2_normalize(matrix) @ l2_normalize(query)
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=int), np.array([], dtype=np.float32)
    # argpartition finds the top k in O(n); then sort only those k.
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return top, scores[top]


def assemble_vectors(
    n: int,
    dim: int,
    cached: dict[int, np.ndarray],
    fresh: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    matrix = np.zeros((n, dim), dtype=np.float32)
    for i, vec in cached.items():
        matrix[i] = vec
    missing = [i for i in range(n) if i not in cached]
    fresh = np.asarray(fresh, dtype=np.float32).reshape(-1, dim) if len(fresh) else fresh
    if len(fresh) != len(missing):
        raise ValueError(f"expected {len(missing)} fresh vectors, got {len(fresh)}")
    if missing:
        matrix[missing] = fresh  # fancy-index assignment: all missing rows at once
    return matrix, missing


def index_memory_gb(num_vectors: int, dim: int, dtype: str = "float32") -> float:
    return num_vectors * dim * np.dtype(dtype).itemsize / 1e9


def rrf_scores(rankings: Sequence[Sequence[int]], n: int, k: int = 60) -> np.ndarray:
    scores = np.zeros(n, dtype=np.float64)
    for ranking in rankings:
        ids = np.asarray(ranking, dtype=int)
        if ids.size:
            ranks = np.arange(1, len(ids) + 1)
            np.add.at(scores, ids, 1.0 / (k + ranks))  # safe even if an id repeats
    return scores


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))

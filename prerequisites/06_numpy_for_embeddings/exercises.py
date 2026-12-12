"""Module 06 exercises: NumPy for embeddings.

No Python loops over vector ELEMENTS or ROWS (a loop over a few cache entries
in exercise 3 is fine). Some checks use large inputs and a time limit.

    python prerequisites/06_numpy_for_embeddings/exercises.py
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


# ----------------------------------------------------------------------------- 1
def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalise each ROW of a 2-D array (or a single 1-D vector) to length 1.

    - Return float32.
    - Zero vectors must stay zero (no nan): clip norms to at least 1e-12.
    - Do not modify the input array.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 2
def cosine_top_k(query: np.ndarray, matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, scores) of the k rows of `matrix` most similar to `query`
    by COSINE similarity, best first.

    Inputs are NOT necessarily normalised. If k > number of rows, return all rows.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 3
def assemble_vectors(
    n: int,
    dim: int,
    cached: dict[int, np.ndarray],
    fresh: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    """Mirror the embedding cache in src/rag/pipeline.py.

    Build an (n, dim) float32 matrix. Row i comes from cached[i] when present.
    The remaining row indices ("missing", in increasing order) are filled, in
    order, with the rows of `fresh` (shape (len(missing), dim)).

    Return (matrix, missing). Raise ValueError if fresh has the wrong number of rows.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 4
def index_memory_gb(num_vectors: int, dim: int, dtype: str = "float32") -> float:
    """Raw storage for the vectors in GB (1 GB = 1e9 bytes).
    Use np.dtype(dtype).itemsize; don't hard-code byte sizes."""
    raise NotImplementedError


# ----------------------------------------------------------------------------- 5
def rrf_scores(rankings: Sequence[Sequence[int]], n: int, k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion with arrays.

    `rankings` is a list of ranked lists of row ids (best first), one list per
    retriever. Return an array of length n where entry i is the sum over
    rankings of 1 / (k + rank), rank being 1-based; ids absent from a ranking
    contribute nothing. (A loop over the few rankings is fine.)
    """
    raise NotImplementedError


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))

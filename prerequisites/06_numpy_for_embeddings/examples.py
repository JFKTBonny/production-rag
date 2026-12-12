"""Runnable tour of NumPy for embeddings.

python prerequisites/06_numpy_for_embeddings/examples.py
"""

from __future__ import annotations

import time

import numpy as np

rng = np.random.default_rng(0)

# --- shapes and dtypes --------------------------------------------------------------
M = rng.normal(size=(5, 4)).astype(np.float32)
print("matrix shape:", M.shape, "dtype:", M.dtype)
print(
    "float32 vs float64 for 1M x 384:",
    f"{1_000_000 * 384 * 4 / 1e9:.2f} GB vs {1_000_000 * 384 * 8 / 1e9:.2f} GB",
)

# --- axes and keepdims ----------------------------------------------------------------
X = np.array([[3.0, 4.0], [6.0, 8.0]])
print("sum axis=0 (per column):", X.sum(axis=0))
print("norm axis=1 (per row):", np.linalg.norm(X, axis=1))
print("with keepdims:", np.linalg.norm(X, axis=1, keepdims=True).shape)
print("normalised rows:\n", X / np.linalg.norm(X, axis=1, keepdims=True))

# --- the two broadcasting bugs you WILL meet ------------------------------------------
Y = np.array([[3.0, 4.0], [0.0, 2.0]])
norms = np.linalg.norm(Y, axis=1)  # shape (2,): [5, 2]
print("SILENT bug, (2,2)/(2,) divides each COLUMN:\n", Y / norms)
print("correct, (2,2)/(2,1) divides each ROW:\n", Y / norms[:, None])
try:
    Y / np.array([1.0, 2.0, 3.0])  # (2,2) / (3,): incompatible
except ValueError as exc:
    print("LOUD bug:", exc)

# --- cosine = dot product of normalised vectors -------------------------------------------
a, b = np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.5])
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
an, bn = a / np.linalg.norm(a), b / np.linalg.norm(b)
print(f"cosine={cos:.6f}  dot of normalised={an @ bn:.6f}")

# --- vector search in one line ---------------------------------------------------------
docs = rng.normal(size=(10_000, 384)).astype(np.float32)
docs /= np.linalg.norm(docs, axis=1, keepdims=True)
query = docs[42] + 0.05 * rng.normal(size=384).astype(np.float32)  # near doc 42
query /= np.linalg.norm(query)

start = time.perf_counter()
scores = docs @ query  # (10000, 384) @ (384,) -> (10000,)
top = np.argsort(scores)[::-1][:3]
print(
    f"top-3 indices {top.tolist()} scores {np.round(scores[top], 3).tolist()} "
    f"in {(time.perf_counter() - start) * 1000:.1f} ms"
)

start = time.perf_counter()
slow = [sum(float(x) * float(y) for x, y in zip(row, query, strict=True)) for row in docs[:500]]
per_row = (time.perf_counter() - start) / 500
print(f"pure-Python loop would take ~{per_row * 10_000 * 1000:.0f} ms for 10k rows")

# --- fancy indexing: fill rows from a cache --------------------------------------------
vectors = np.zeros((5, 3), dtype=np.float32)
cached = {0: [1, 1, 1], 3: [3, 3, 3]}
for i, v in cached.items():
    vectors[i] = v
missing = [i for i in range(5) if i not in cached]
vectors[missing] = np.array([[9, 9, 9]] * len(missing))  # "freshly embedded"
print("filled:\n", vectors)

# --- views vs copies -----------------------------------------------------------------
base = np.arange(6)
view, copy = base[1:3], base[[1, 2]]
view[0] = 100
copy[1] = -1
print("base after writing to view and copy:", base)

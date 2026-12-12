# 06 · NumPy for embeddings

**Time:** 2 hours · **Needed for:** `embeddings.py`, `pipeline.py` (embedding cache), `store/memory.py`, understanding vector search

An **embedding** is a list of numbers (a vector) that represents the meaning of a text.
Texts with similar meanings get vectors that point in similar directions. Vector search
amounts to "find the stored vectors closest to the query vector". NumPy is how Python
handles vectors and matrices efficiently.

---

## 1. Arrays: shape and dtype

```python
import numpy as np

v = np.array([0.1, 0.3, -0.2], dtype=np.float32)  # one embedding
v.shape  # (3,)        -> 1-D: a vector
M = np.zeros((1000, 384), dtype=np.float32)  # 1,000 chunks × 384 dimensions
M.shape  # (1000, 384) -> 2-D: a matrix, one ROW per chunk
M.ndim, M.size, M.nbytes  # 2, 384000, 1536000 bytes
```

**Why `float32`?** NumPy defaults to `float64`, which uses twice the memory for precision
embeddings don't need. One million 384-dimensional vectors take 1.5 GB as float32 and
3 GB as float64. Every vector in the repo is cast with `np.asarray(x, dtype=np.float32)`.

## 2. Vectorised operations: no Python loops

NumPy applies an operation to a whole array at once, in compiled C code:

```python
a = np.array([1.0, 2.0, 3.0])
a * 2  # array([2., 4., 6.])
a + a  # element-wise
a.sum(), a.max(), a.argmax()  # 6.0, 3.0, 2 (the INDEX of the maximum)
```

A Python `for` loop over a million numbers takes about 100 ms; the vectorised equivalent
takes about 1 ms. Always look for the array operation.

## 3. Axes

For a 2-D matrix of shape `(rows, cols)`:

- `axis=0` collapses the rows, giving one value **per column**
- `axis=1` (or `axis=-1`, "the last axis") collapses the columns, giving one value **per row**

```python
M = np.array([[3.0, 4.0], [6.0, 8.0]])
M.sum(axis=0)  # [ 9., 12.]  per column
np.linalg.norm(M, axis=1)  # [ 5., 10.]  the length of each ROW vector
np.linalg.norm(M, axis=1, keepdims=True)  # [[ 5.], [10.]]  shape (2, 1): keeps the axis
```

`keepdims=True` keeps the result 2-D, so it can be combined with `M` through broadcasting.

## 4. Broadcasting

When two arrays have different shapes, NumPy *stretches* dimensions of size 1 to make them fit:

```python
M / np.linalg.norm(M, axis=1, keepdims=True)
# (2, 2) / (2, 1): each row is divided by its own length
```

Shapes are compared from the right; two dimensions are compatible if they are equal or
one of them is 1. Shape errors such as `operands could not be broadcast together with shapes
(2,2) (2,)` are the most common NumPy bug. **Print `.shape` constantly while you learn.**

## 5. Normalisation and cosine similarity

The **length** (L2 norm) of a vector is `sqrt(sum(v**2))`. **Normalising** divides a vector
by its length, so it ends up with length 1:

```python
unit = v / np.linalg.norm(v)
```

**Cosine similarity** measures the angle between two vectors: 1 means the same
direction, 0 means unrelated (perpendicular), and -1 means opposite:

```
cos(a, b) = (a · b) / (|a| × |b|)
```

**The key trick:** if both vectors are already normalised, the denominator is 1, so
**cosine similarity equals the dot product**. That's why every embedder in the repo
returns normalised vectors: searching becomes a single matrix multiplication.

```python
scores = M_normalized @ query_normalized  # (n, d) @ (d,) -> (n,): one score per chunk
```

`@` is matrix multiplication (the same as `np.matmul`); `np.dot` does the same thing for these shapes.
Watch out for zero vectors: dividing by a norm of 0 produces `nan`. Clip the norm to a
tiny minimum first, as `l2_normalize` does in `embeddings.py`.

pgvector's `<=>` operator returns cosine **distance**, which is `1 - similarity`. That's
why the SQL in `store/postgres.py` computes `1 - (embedding <=> query)`.

## 6. Top-k: sorting scores

```python
scores = np.array([0.2, 0.9, 0.5, 0.7])
order = np.argsort(scores)[::-1]  # indices sorted by score, best first: [1, 3, 2, 0]
top2 = order[:2]  # [1, 3]
scores[top2]  # [0.9, 0.7]
```

`argsort` returns **indices**, not values: use them to pick both the scores and the matching
chunks. For a large `n` and a small `k`, `np.argpartition(-scores, k)[:k]` finds the top k
without sorting everything, but you then need to sort those k yourself.

## 7. Indexing: slicing, boolean masks and fancy indexing

```python
M[0]  # first row (one vector)
M[:, 0]  # first column
M[2:5]  # rows 2, 3, 4 (a VIEW: shares memory with M!)
M[scores > 0.5]  # boolean mask: rows whose score is above 0.5
M[[4, 0, 2]]  # "fancy" indexing with a list of row numbers: returns a COPY
M[[1, 3]] = new_rows  # assign several rows at once
```

`pipeline.py` uses the last form for the embedding cache. It builds a matrix of zeros, fills
the rows it found in the cache, embeds only the missing texts, and writes them in with
`vectors[missing] = fresh`.

**Views vs copies:** a slice (`M[2:5]`) is a *view*, so writing to it changes `M`. Fancy
indexing returns a *copy*. When in doubt, call `.copy()`.

## 8. Combining arrays

```python
np.stack([v1, v2, v3])  # list of (d,) vectors -> (3, d) matrix
np.vstack([batch1, batch2])  # stack matrices vertically: (n1, d) + (n2, d) -> (n1+n2, d)
np.asarray(x, dtype=np.float32)  # convert, avoiding a copy when x already matches
```

`OpenAIEmbedder.embed_documents` embeds batches and joins them with `np.vstack`.

---

## Exercises

```bash
python prerequisites/06_numpy_for_embeddings/examples.py
python prerequisites/06_numpy_for_embeddings/exercises.py
```

You'll write the core of an in-memory vector store: normalisation, cosine top-k, the
embedding-cache fill-in, and a memory estimator. **No Python loops over vector elements**:
the checks time some functions on large inputs.

## ✅ Check yourself

1. What shape do you get from `M @ q` if `M` is (1000, 384) and `q` is (384,)?
2. Why can the repo use the dot product as its similarity measure?
3. What does `keepdims=True` change, and why does it matter for broadcasting?
4. How much memory do 2 million 768-dimensional float32 vectors take?

<details><summary>Answers</summary>

1. `(1000,)`: one score per chunk.
2. Every vector is L2-normalised, so the dot product equals cosine similarity.
3. The reduced axis is kept with size 1, e.g. `(n, 1)` instead of `(n,)`. `M / norms` then divides each row by its own norm.
4. 2,000,000 × 768 × 4 bytes ≈ 6.1 GB (5.7 GiB), before index overhead.
</details>

**Further reading:** [NumPy: the absolute basics](https://numpy.org/doc/stable/user/absolute_beginners.html) ·
[Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)

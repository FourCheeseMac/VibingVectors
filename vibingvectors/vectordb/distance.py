"""Distance / similarity functions.

The whole idea of a vector database rests on one function: "how close are
these two vectors?". Three common answers:

* **cosine similarity** -- the angle between vectors, ignoring their length.
  1.0 = same direction, 0 = unrelated (orthogonal), -1 = opposite.
* **dot product** -- cosine * |a| * |b|. If every vector is normalised to
  length 1, dot product *is* cosine similarity, and it's cheaper. That's why
  we normalise everything on the way in.
* **euclidean (L2) distance** -- straight-line distance. For unit vectors
  ``L2^2 = 2 - 2*cos``, so it ranks results identically to cosine.

Internally every index works with a *distance* (smaller = closer), because
that's what heaps and "nearest" naturally use. For cosine/dot we use
``distance = 1 - similarity``.
"""

from __future__ import annotations

import numpy as np

METRICS = ("cosine", "dot", "l2")


def normalize(v: np.ndarray) -> np.ndarray:
    """Scale vector(s) to length 1. Works on a single vector or a 2-D batch."""
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 1:
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def distances(query: np.ndarray, matrix: np.ndarray, metric: str) -> np.ndarray:
    """Distance from one query vector to every row of ``matrix`` (vectorised).

    ``matrix`` rows are assumed already normalised for cosine.
    """
    if metric in ("cosine", "dot"):
        return 1.0 - matrix @ query
    if metric == "l2":
        diff = matrix - query
        return np.einsum("ij,ij->i", diff, diff)  # squared L2; same ordering, no sqrt needed
    raise ValueError(f"unknown metric {metric!r}")


def distance(a: np.ndarray, b: np.ndarray, metric: str) -> float:
    if metric in ("cosine", "dot"):
        return float(1.0 - a @ b)
    d = a - b
    return float(d @ d)


def to_similarity(dist: float, metric: str) -> float:
    """Turn an internal distance back into the score users expect (higher = better)."""
    if metric in ("cosine", "dot"):
        return 1.0 - dist
    return -dist

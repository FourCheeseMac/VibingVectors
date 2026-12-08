"""Flat (brute-force) index: compare the query with every vector.

This is the simplest possible "index" -- there's no structure at all. It is
*exact* (100% recall by definition), which makes it the ground truth that the
approximate indexes (IVF, HNSW) are measured against.

Cost: one dot product per stored vector, so O(N). With numpy that's one
matrix-vector multiply, which is genuinely fast up to ~a million vectors.
Many production systems use exactly this for small collections.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..distance import distances
from ..trace import Trace, tadd
from .base import Index


class FlatIndex(Index):
    kind = "flat"

    def add(self, slot: int, trace: Trace | None = None) -> None:
        tadd(trace, "flat", f"slot {slot}: nothing to do -- a flat index has no structure to update")

    def reset(self) -> None:
        pass

    def search(self, query: np.ndarray, k: int, allowed: np.ndarray | None,
               trace: Trace | None = None, **params: Any) -> list[tuple[float, int]]:
        store = self.store
        n = store.count
        if n == 0:
            return []
        mat = store.vectors[:n]
        if allowed is not None:
            # Pre-filtering: only score the rows we're allowed to return.
            candidates = np.flatnonzero(allowed[:n])
            tadd(trace, "flat", f"pre-filter: {len(candidates):,} of {n:,} slots are eligible "
                 f"(deleted or filtered-out rows are skipped before any math)",
                 eligible=int(len(candidates)), total=n)
            if len(candidates) == 0:
                return []
            d = distances(query, mat[candidates], self.metric)
        else:
            candidates = np.arange(n)
            d = distances(query, mat, self.metric)
        kk = min(k, len(d))
        # argpartition finds the k smallest in O(N) without sorting everything.
        top = np.argpartition(d, kk - 1)[:kk]
        top = top[np.argsort(d[top])]
        tadd(trace, "flat", f"computed {len(d):,} distances (one matrix multiply), kept the {kk} smallest",
             distance_computations=int(len(d)))
        if trace is not None:
            trace.extra["distance_computations"] = int(len(d))
        return [(float(d[i]), int(candidates[i])) for i in top]

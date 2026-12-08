"""The interface every index implements.

An *index* answers one question: "which stored vectors are nearest to this
query?". It does **not** own the vectors -- the VectorStore does. The index
only keeps whatever extra structure makes the question fast (nothing for Flat,
clusters for IVF, a graph for HNSW) and refers to vectors by *slot number*
(their row in the store's matrix).

``allowed`` is a boolean array over slots: False means "never return this one"
(it's deleted, or it fails the metadata filter). Indexes decide *how* to honour
it -- that choice is one of the most interesting trade-offs in vector search.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..trace import Trace

if TYPE_CHECKING:
    from ..storage import VectorStore


class Index(ABC):
    kind: str = "base"

    def __init__(self, metric: str, **params: Any):
        self.metric = metric
        self.params = params
        self.store: VectorStore | None = None

    def attach(self, store: "VectorStore") -> None:
        self.store = store

    @abstractmethod
    def add(self, slot: int, trace: Trace | None = None) -> None: ...

    @abstractmethod
    def search(self, query: np.ndarray, k: int, allowed: np.ndarray | None,
               trace: Trace | None = None, **params: Any) -> list[tuple[float, int]]:
        """Return up to k (distance, slot) pairs, closest first."""

    def remove(self, slot: int, trace: Trace | None = None) -> None:
        """Called on delete. Default: nothing -- the `allowed` mask hides tombstones."""

    def rebuild(self, slots: list[int], trace: Trace | None = None) -> None:
        self.reset()
        for s in slots:
            self.add(s)

    @abstractmethod
    def reset(self) -> None: ...

    def save(self, folder: Path) -> None:  # pragma: no cover - default: nothing to save
        pass

    def load(self, folder: Path) -> bool:
        """Load saved structure. Return False if nothing saved (caller rebuilds)."""
        return False

    def stats(self) -> dict[str, Any]:
        return {"kind": self.kind, "metric": self.metric, **self.params}

"""VectorStore: where the vectors, documents and metadata physically live.

Layout in memory:

    slot:       0        1        2        3   ...      <- row number in the matrix
    vectors:  [0.02,..][-0.1,..][0.07,..][...]          <- float32 matrix, shape (capacity, dim)
    ids:      "a1"     "a2"     "a1"     ...            <- your ids
    deleted:  True     False    False    ...            <- tombstones
    id_to_slot: {"a1": 2, "a2": 1}                      <- slot 0 was "a1" before it was updated

Why slots + tombstones instead of just deleting rows? Removing row 0 from a
matrix would shift every other row's number, and every index (the HNSW graph,
the IVF lists, BM25 postings) refers to rows *by number*. So a delete just
flips a flag; the space is reclaimed later by compaction, which renumbers
everything in one go and rebuilds the indexes.

The matrix grows by doubling (like a Python list), so appending is amortised O(1).

On disk, a snapshot is:
    vectors.npy   -- the matrix (only the used rows)
    deleted.npy   -- the tombstone flags
    records.jsonl -- one line per slot: id, document, metadata
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class VectorStore:
    def __init__(self, dim: int, capacity: int = 1024):
        self.dim = dim
        self.vectors = np.zeros((capacity, dim), dtype=np.float32)
        self.deleted = np.zeros(capacity, dtype=bool)
        self.count = 0                         # slots used so far (live + tombstoned)
        self.ids: list[str] = []
        self.documents: list[str | None] = []
        self.metadatas: list[dict[str, Any] | None] = []
        self.id_to_slot: dict[str, int] = {}

    @property
    def capacity(self) -> int:
        return len(self.vectors)

    @property
    def live_count(self) -> int:
        return len(self.id_to_slot)

    @property
    def tombstones(self) -> int:
        return self.count - self.live_count

    def _grow(self) -> None:
        new_cap = self.capacity * 2
        v = np.zeros((new_cap, self.dim), dtype=np.float32)
        v[: self.count] = self.vectors[: self.count]
        d = np.zeros(new_cap, dtype=bool)
        d[: self.count] = self.deleted[: self.count]
        self.vectors, self.deleted = v, d

    def append(self, id: str, vector: np.ndarray, document: str | None, metadata: dict | None) -> tuple[int, bool]:
        """Write into the next slot. Returns (slot, grew?)."""
        grew = False
        if self.count == self.capacity:
            self._grow()
            grew = True
        slot = self.count
        self.vectors[slot] = vector
        self.deleted[slot] = False
        self.ids.append(id)
        self.documents.append(document)
        self.metadatas.append(metadata or {})
        self.id_to_slot[id] = slot
        self.count += 1
        return slot, grew

    def tombstone(self, slot: int) -> None:
        self.deleted[slot] = True
        if self.id_to_slot.get(self.ids[slot]) == slot:
            del self.id_to_slot[self.ids[slot]]

    def live_slots(self) -> list[int]:
        return np.flatnonzero(~self.deleted[: self.count]).tolist()

    def nbytes(self) -> int:
        return int(self.count * self.dim * 4)

    # ------------------------------------------------------------------ persistence
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors[: self.count])
        np.save(folder / "deleted.npy", self.deleted[: self.count])
        with open(folder / "records.jsonl", "w", encoding="utf-8") as fh:
            for i in range(self.count):
                rec = {"id": self.ids[i]}
                if not self.deleted[i]:          # don't keep text of dead rows around
                    rec["document"] = self.documents[i]
                    rec["metadata"] = self.metadatas[i]
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, folder: Path, dim: int) -> "VectorStore":
        vecs = np.load(folder / "vectors.npy")
        deleted = np.load(folder / "deleted.npy")
        n = len(vecs)
        store = cls(dim, capacity=max(1024, 1 << (max(n, 1) - 1).bit_length()))
        store.vectors[:n] = vecs
        store.deleted[:n] = deleted
        store.count = n
        with open(folder / "records.jsonl", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                rec = json.loads(line)
                store.ids.append(rec["id"])
                store.documents.append(rec.get("document"))
                store.metadatas.append(rec.get("metadata") or {})
                if not deleted[i]:
                    store.id_to_slot[rec["id"]] = i
        return store

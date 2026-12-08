"""IVF (Inverted File) index: partition the space into clusters.

THE INTUITION
-------------
Run k-means to find `nlist` cluster centres ("centroids"). Every vector is
filed under its nearest centroid -- an *inverted list*, like the index at the
back of a book: centroid 17 → [slot 4, slot 90, slot 1203, ...].

To search: compare the query with the centroids (cheap: only `nlist` of them),
pick the `nprobe` closest clusters, and brute-force only the vectors filed
there. With nlist=256 and nprobe=8 you scan ~3% of the data.

The catch: a true neighbour can sit just across a cluster boundary, in a
cluster you didn't probe. Raising nprobe fixes that at the cost of speed.
That's the recall/latency dial for IVF.

IVF needs *training* (k-means) before it can file anything, so vectors that
arrive before training are parked in a pending list and filed at train time.
Real systems (FAISS, pgvector ivfflat, Milvus) have exactly this requirement;
it's why pgvector tells you to build ivfflat indexes *after* loading data.

FILTERING here is *post-filtering*: we gather candidates from the probed
clusters, then drop the ones that fail the filter. If the filter is strict,
you can end up with fewer than k results -- so we widen nprobe and retry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..distance import distances, normalize
from ..trace import Trace, tadd
from .base import Index


def kmeans(data: np.ndarray, k: int, iters: int = 15, seed: int = 0, spherical: bool = True,
           trace: Trace | None = None) -> np.ndarray:
    """Plain Lloyd's k-means (k-means++ seeding). Spherical = centroids re-normalised (for cosine)."""
    rng = np.random.default_rng(seed)
    n = len(data)
    k = min(k, n)
    # k-means++: pick spread-out starting centroids
    centroids = [data[rng.integers(n)]]
    d2 = np.full(n, np.inf, dtype=np.float32)
    for _ in range(1, k):
        diff = data - centroids[-1]
        d2 = np.minimum(d2, np.einsum("ij,ij->i", diff, diff))
        probs = d2 / d2.sum() if d2.sum() > 0 else None
        centroids.append(data[rng.choice(n, p=probs)])
    c = np.array(centroids, dtype=np.float32)
    for it in range(iters):
        assign = np.argmax(data @ c.T, axis=1) if spherical else np.argmin(
            ((data[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new = np.zeros_like(c)
        np.add.at(new, assign, data)
        counts = np.bincount(assign, minlength=k)
        empty = counts == 0
        new[~empty] /= counts[~empty, None]
        new[empty] = data[rng.integers(n, size=int(empty.sum()))]   # re-seed empty clusters
        moved = float(np.abs(new - c).mean())
        c = normalize(new) if spherical else new
        if moved < 1e-5:
            break
    tadd(trace, "ivf", f"k-means trained {k} centroids on {n:,} vectors in {it + 1} iterations")
    return c


class IVFIndex(Index):
    kind = "ivf"

    def __init__(self, metric: str, nlist: int = 0, nprobe: int = 8, seed: int = 0, **_: Any):
        super().__init__(metric, nlist=nlist, nprobe=nprobe)
        self.nlist_requested = nlist     # 0 = choose automatically (~4*sqrt(N)) at training time
        self.nprobe = nprobe
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self.centroids: np.ndarray | None = None
        self.lists: list[list[int]] = []
        self.assignment: dict[int, int] = {}
        self.pending: list[int] = []

    @property
    def trained(self) -> bool:
        return self.centroids is not None

    def train(self, trace: Trace | None = None) -> None:
        store = self.store
        live = np.flatnonzero(~store.deleted[: store.count])
        if len(live) == 0:
            return
        nlist = self.nlist_requested or max(1, int(4 * np.sqrt(len(live))))
        nlist = min(nlist, len(live))
        sample = live
        if len(live) > 50_000:  # train on a sample, as FAISS recommends (~30-250 points per centroid)
            sample = np.random.default_rng(self.seed).choice(live, 50_000, replace=False)
        self.centroids = kmeans(store.vectors[sample], nlist, seed=self.seed,
                                spherical=self.metric != "l2", trace=trace)
        self.lists = [[] for _ in range(len(self.centroids))]
        self.assignment = {}
        todo = live.tolist()      # every live vector, including the ones parked in `pending`
        self.pending = []
        # file everything (in bulk)
        for start in range(0, len(todo), 8192):
            chunk = np.array(todo[start:start + 8192])
            a = self._nearest_centroid(store.vectors[chunk])
            for s, c in zip(chunk.tolist(), a.tolist()):
                self.lists[c].append(s)
                self.assignment[s] = c
        sizes = [len(l) for l in self.lists]
        tadd(trace, "ivf", f"filed {len(todo):,} vectors into {len(self.lists)} lists "
             f"(sizes min {min(sizes)}, median {int(np.median(sizes))}, max {max(sizes)})")

    def _nearest_centroid(self, vecs: np.ndarray) -> np.ndarray:
        if self.metric == "l2":
            return np.argmin(((vecs[:, None, :] - self.centroids[None]) ** 2).sum(-1), axis=1)
        return np.argmax(vecs @ self.centroids.T, axis=1)

    def add(self, slot: int, trace: Trace | None = None) -> None:
        if not self.trained:
            self.pending.append(slot)
            tadd(trace, "ivf", f"slot {slot}: index not trained yet → parked in pending list "
                 f"({len(self.pending)} waiting; training happens on first search)")
            return
        c = int(self._nearest_centroid(self.store.vectors[[slot]])[0])
        self.lists[c].append(slot)
        self.assignment[slot] = c
        tadd(trace, "ivf", f"slot {slot}: nearest centroid is #{c} → appended to its list "
             f"(now {len(self.lists[c])} entries)", centroid=c)

    def remove(self, slot: int, trace: Trace | None = None) -> None:
        c = self.assignment.pop(slot, None)
        if c is not None:
            self.lists[c].remove(slot)
            tadd(trace, "ivf", f"slot {slot}: removed from list #{c}")

    def rebuild(self, slots: list[int], trace: Trace | None = None) -> None:
        self.reset()
        self.train(trace)

    def search(self, query: np.ndarray, k: int, allowed: np.ndarray | None,
               trace: Trace | None = None, nprobe: int | None = None, **_: Any) -> list[tuple[float, int]]:
        if not self.trained:
            self.train(trace)
            if not self.trained:
                return []
        nprobe = min(nprobe or self.nprobe, len(self.centroids))
        cd = distances(query, self.centroids, self.metric)
        order = np.argsort(cd)
        total_computed = len(self.centroids)
        while True:
            probe = order[:nprobe]
            cand = np.array([s for c in probe for s in self.lists[c]], dtype=np.int64)
            before = len(cand)
            if allowed is not None and len(cand):
                cand = cand[allowed[cand]]
            tadd(trace, "ivf", f"compared query with {len(self.centroids)} centroids; probing the {nprobe} "
                 f"closest → {before:,} candidates, {len(cand):,} pass the filter/tombstone check (post-filter)",
                 nprobe=nprobe, probed=[int(p) for p in probe[:32]], candidates=before, kept=int(len(cand)))
            if len(cand):
                d = distances(query, self.store.vectors[cand], self.metric)
                total_computed += len(cand)
            if len(cand) >= k or nprobe >= len(self.centroids):
                break
            nprobe = min(len(self.centroids), nprobe * 2)
            tadd(trace, "ivf", f"fewer than k={k} survivors → widening search to nprobe={nprobe}")
        if trace is not None:
            trace.extra["ivf_probed"] = [int(p) for p in order[:nprobe]]
            trace.extra["distance_computations"] = total_computed
        if len(cand) == 0:
            return []
        kk = min(k, len(cand))
        top = np.argpartition(d, kk - 1)[:kk]
        top = top[np.argsort(d[top])]
        tadd(trace, "ivf", f"total distance computations: {total_computed:,} (vs {self.store.count:,} for flat)",
             distance_computations=total_computed)
        return [(float(d[i]), int(cand[i])) for i in top]

    def stats(self) -> dict[str, Any]:
        sizes = [len(l) for l in self.lists] or [0]
        return {**super().stats(), "trained": self.trained, "nlist": len(self.lists),
                "pending": len(self.pending), "list_size_min": min(sizes), "list_size_max": max(sizes),
                "list_size_mean": round(float(np.mean(sizes)), 1)}

    def save(self, folder: Path) -> None:
        if not self.trained:
            return
        assign = np.array(sorted(self.assignment.items()), dtype=np.int64).reshape(-1, 2)
        np.savez(folder / "ivf.npz", centroids=self.centroids, assign=assign)

    def load(self, folder: Path) -> bool:
        f = folder / "ivf.npz"
        if not f.exists():
            return False
        z = np.load(f)
        self.reset()
        self.centroids = z["centroids"]
        self.lists = [[] for _ in range(len(self.centroids))]
        for s, c in z["assign"].tolist():
            self.lists[c].append(s)
            self.assignment[s] = c
        return True

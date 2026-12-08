"""HNSW: Hierarchical Navigable Small World graphs.

This is the index behind most production vector databases (Qdrant, Weaviate,
Milvus, pgvector's `hnsw`, Chroma, Lucene/Elastic, hnswlib, FAISS's IndexHNSW).
Paper: Malkov & Yashunin, 2016, https://arxiv.org/abs/1603.09320

THE INTUITION
-------------
Imagine every vector is a person, and each person knows ~16 others who are
"similar" to them. To find the person most similar to a stranger, start with
anyone, ask "who do you know that's more like this stranger?", walk to them,
repeat. You arrive in a few hops because the graph is a *small world*.

The "hierarchical" part fixes the slow start: like an express-train network,
a few nodes also live on higher layers where links are long-range. You ride
the express layer to the right neighbourhood, then step down to local layers.

    layer 2:   A ------------------------------ B          (very few nodes, long hops)
    layer 1:   A -------- C -------- D -------- B          (more nodes)
    layer 0:   A - E - C - F - G - D - H - I - B - ...     (every node, short hops)

Each node gets a random top layer: level = floor(-ln(U) * mL), so ~1/M of
nodes reach layer 1, ~1/M^2 reach layer 2, ... (a geometric distribution, just
like a skip list).

PARAMETERS
----------
* M               -- links per node per layer (layer 0 allows 2*M). More = better recall, more memory.
* ef_construction -- beam width while *building*. More = better graph, slower inserts.
* ef_search       -- beam width while *searching*. More = better recall, slower queries.
                     This is the knob you turn at query time to trade speed for accuracy.

DELETES
-------
Removing a node from a graph can disconnect it (the node may be the only
bridge between two regions). So, like most real implementations, we
*tombstone*: the node stays in the graph and keeps routing traffic, but is
never returned as a result. Compaction (Collection.compact) rebuilds the graph
without tombstones once enough pile up.
"""

from __future__ import annotations

import heapq
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from ..distance import distances
from ..trace import Trace, tadd
from .base import Index

MAX_TRACE_NODES = 600   # cap the per-layer visit lists we hand to the UI


class HNSWIndex(Index):
    kind = "hnsw"

    def __init__(self, metric: str, M: int = 16, ef_construction: int = 100,
                 ef_search: int = 64, seed: int = 42, **_: Any):
        super().__init__(metric, M=M, ef_construction=ef_construction, ef_search=ef_search, seed=seed)
        self.M = M
        self.M0 = 2 * M                    # layer 0 is denser: it's where the final, precise search happens
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.mL = 1.0 / math.log(M)        # level multiplier from the paper
        self.rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.levels: dict[int, int] = {}                 # slot -> top layer of that node
        self.links: dict[int, list[list[int]]] = {}      # slot -> [neighbours at layer 0, layer 1, ...]
        self.entry_point: int | None = None
        self.max_level: int = -1
        self._visit_tag = np.zeros(0, dtype=np.int32)    # "visited" marks, reset by bumping an epoch counter
        self._epoch = 0

    def _vec(self, slot: int) -> np.ndarray:
        return self.store.vectors[slot]

    def _new_epoch(self) -> int:
        n = self.store.capacity
        if len(self._visit_tag) < n:
            self._visit_tag = np.zeros(n, dtype=np.int32)
            self._epoch = 0
        self._epoch += 1
        return self._epoch

    def _random_level(self) -> int:
        # 1 - random() is in (0, 1], so log() is safe.
        return int(-math.log(1.0 - self.rng.random()) * self.mL)

    # ------------------------------------------------------------------ core search on one layer
    def _search_layer(self, q: np.ndarray, entry_points: list[tuple[float, int]], ef: int, layer: int,
                      allowed: np.ndarray | None = None, record: list | None = None,
                      counter: list[int] | None = None) -> list[tuple[float, int]]:
        """Beam search on one layer (Algorithm 2 in the paper).

        candidates: min-heap of nodes still to expand (closest first)
        results:    max-heap (negated) of the best `ef` nodes found so far

        Expand the closest candidate; look at its neighbours; any neighbour
        closer than our current worst result joins both heaps. Stop when the
        closest remaining candidate is further than the worst result -- nothing
        left can improve the answer.

        `allowed` implements *in-graph filtering*: every node can be walked
        through, but only allowed nodes may enter `results`.
        """
        epoch = self._new_epoch()
        tag = self._visit_tag
        candidates: list[tuple[float, int]] = []
        results: list[tuple[float, int]] = []          # stored as (-dist, slot)
        for d, s in entry_points:
            tag[s] = epoch
            heapq.heappush(candidates, (d, s))
            if allowed is None or allowed[s]:
                heapq.heappush(results, (-d, s))
            if record is not None:
                record.append((s, d))

        while candidates:
            d_c, c = heapq.heappop(candidates)
            if len(results) >= ef and d_c > -results[0][0]:
                break
            node_links = self.links[c]
            if layer >= len(node_links):
                continue
            nbrs = node_links[layer]
            if not nbrs:
                continue
            nbrs = np.asarray(nbrs, dtype=np.int64)
            nbrs = nbrs[tag[nbrs] != epoch]              # skip already-visited (vectorised)
            if len(nbrs) == 0:
                continue
            tag[nbrs] = epoch
            dists = distances(q, self.store.vectors[nbrs], self.metric)
            if counter is not None:
                counter[0] += len(nbrs)
            worst = -results[0][0] if results else float("inf")
            for dn, n in zip(dists.tolist(), nbrs.tolist()):
                if record is not None and len(record) < MAX_TRACE_NODES:
                    record.append((n, dn))
                if len(results) < ef or dn < worst:
                    heapq.heappush(candidates, (dn, n))
                    if allowed is None or allowed[n]:
                        heapq.heappush(results, (-dn, n))
                        if len(results) > ef:
                            heapq.heappop(results)
                        worst = -results[0][0]
        return sorted((-nd, s) for nd, s in results)

    # ------------------------------------------------------------------ neighbour selection
    def _select_neighbors(self, base: np.ndarray, candidates: list[tuple[float, int]], m: int) -> list[int]:
        """The diversity heuristic (Algorithm 4).

        Naively you'd link to the m closest candidates. But if they're all
        clustered on one side, the graph gets "cliquey" and searches can't
        escape local neighbourhoods. The heuristic only keeps a candidate if it
        is closer to `base` than to any neighbour already kept -- i.e. it
        covers a *new direction*. Leftover slots are filled with the closest
        pruned candidates so nodes still get m links.
        """
        if len(candidates) <= m:
            return [s for _, s in candidates]
        kept: list[int] = []
        pruned: list[int] = []
        for d, s in sorted(candidates):
            if len(kept) >= m:
                break
            if kept:
                d_to_kept = distances(self._vec(s), self.store.vectors[kept], self.metric)
                if (d_to_kept < d).any():
                    pruned.append(s)
                    continue
            kept.append(s)
        for s in pruned:
            if len(kept) >= m:
                break
            kept.append(s)
        return kept

    # ------------------------------------------------------------------ insert
    def add(self, slot: int, trace: Trace | None = None) -> None:
        q = self._vec(slot)
        level = self._random_level()
        self.levels[slot] = level
        self.links[slot] = [[] for _ in range(level + 1)]
        tadd(trace, "hnsw", f"slot {slot}: rolled random level {level} "
             f"(P(level≥1)≈1/{self.M}, so most nodes live only on layer 0)", level=level)

        if self.entry_point is None:
            self.entry_point, self.max_level = slot, level
            tadd(trace, "hnsw", "graph was empty: this node becomes the entry point")
            return

        ep = self.entry_point
        cur = [(float(distances(q, self.store.vectors[[ep]], self.metric)[0]), ep)]

        # Phase 1: greedy descent through layers above the new node's level (ef=1: just follow the closest).
        for layer in range(self.max_level, level, -1):
            cur = self._search_layer(q, cur, ef=1, layer=layer)
            tadd(trace, "hnsw", f"layer {layer}: greedy hop → closest is slot {cur[0][1]} "
                 f"(dist {cur[0][0]:.4f})", layer=layer, node=cur[0][1])

        # Phase 2: on each layer the node belongs to, beam-search for candidates and link to the best M.
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(q, cur, ef=self.ef_construction, layer=layer)
            m = self.M0 if layer == 0 else self.M
            chosen = self._select_neighbors(q, found, self.M)
            self.links[slot][layer] = list(chosen)
            pruned_events = 0
            for n in chosen:
                nl = self.links[n][layer]
                nl.append(slot)
                if len(nl) > m:
                    # Neighbour is over capacity: re-select its links with the same heuristic.
                    vn = self._vec(n)
                    cand = list(zip(distances(vn, self.store.vectors[nl], self.metric).tolist(), nl))
                    self.links[n][layer] = self._select_neighbors(vn, cand, m)
                    pruned_events += 1
            tadd(trace, "hnsw", f"layer {layer}: beam search (ef={self.ef_construction}) found "
                 f"{len(found)} candidates → linked to {len(chosen)} diverse neighbours"
                 + (f"; {pruned_events} neighbour lists were over capacity and got pruned" if pruned_events else ""),
                 layer=layer, neighbors=chosen[:16], pruned=pruned_events)
            cur = found

        if level > self.max_level:
            tadd(trace, "hnsw", f"new node's level {level} > old top {self.max_level}: it is the new entry point")
            self.entry_point, self.max_level = slot, level

    # ------------------------------------------------------------------ query
    def search(self, query: np.ndarray, k: int, allowed: np.ndarray | None,
               trace: Trace | None = None, ef_search: int | None = None, **_: Any) -> list[tuple[float, int]]:
        if self.entry_point is None:
            return []
        ef = max(ef_search or self.ef_search, k)
        counter = [1]
        ep = self.entry_point
        cur = [(float(distances(query, self.store.vectors[[ep]], self.metric)[0]), ep)]
        path_info = []
        tadd(trace, "hnsw", f"start at entry point slot {ep} on top layer {self.max_level}",
             entry_point=ep, max_level=self.max_level)

        for layer in range(self.max_level, 0, -1):
            rec: list | None = [] if trace is not None else None
            before = cur[0][1]
            cur = self._search_layer(query, cur, ef=1, layer=layer, record=rec, counter=counter)
            tadd(trace, "hnsw", f"layer {layer}: greedy walk from slot {before} → slot {cur[0][1]} "
                 f"(dist {cur[0][0]:.4f})", layer=layer)
            if rec is not None:
                path_info.append({"layer": layer, "from": before, "to": cur[0][1],
                                  "visited": [[int(s), round(float(d), 5)] for s, d in rec]})

        rec = [] if trace is not None else None
        filtered = allowed is not None and not bool(allowed[: self.store.count].all())
        found = self._search_layer(query, cur, ef=ef, layer=0, allowed=allowed, record=rec, counter=counter)
        tadd(trace, "hnsw", f"layer 0: beam search with ef={ef}"
             + (" (in-graph filter: walk through any node, only admit allowed ones)" if filtered else "")
             + f" → {len(found)} results", layer=0, ef=ef)
        tadd(trace, "hnsw", f"total distance computations: {counter[0]:,} "
             f"(a flat scan would need {self.store.count:,})",
             distance_computations=counter[0], n=self.store.count)
        if trace is not None:
            path_info.append({"layer": 0, "from": cur[0][1], "to": found[0][1] if found else None,
                              "visited": [[int(s), round(float(d), 5)] for s, d in rec]})
            trace.extra["hnsw_path"] = path_info
            trace.extra["distance_computations"] = counter[0]
        return found[:k]

    # ------------------------------------------------------------------ introspection for the UI
    def layer_sizes(self) -> list[int]:
        sizes = [0] * (self.max_level + 1)
        for lvl in self.levels.values():
            for i in range(lvl + 1):
                sizes[i] += 1
        return sizes

    def graph_view(self, layer: int, around: list[int] | None = None, limit: int = 300) -> dict[str, Any]:
        """Nodes + edges of one layer. For big layers, a BFS neighbourhood around `around`."""
        nodes_on_layer = [s for s, lvl in self.levels.items() if lvl >= layer]
        if len(nodes_on_layer) <= limit:
            chosen = set(nodes_on_layer)
        else:
            seeds = [s for s in (around or [self.entry_point]) if s is not None and self.levels.get(s, -1) >= layer]
            if not seeds:
                seeds = nodes_on_layer[:1]
            chosen, frontier = set(seeds), list(seeds)
            while frontier and len(chosen) < limit:
                nxt = []
                for s in frontier:
                    for n in self.links[s][layer]:
                        if n not in chosen and len(chosen) < limit:
                            chosen.add(n)
                            nxt.append(n)
                frontier = nxt
        edges = []
        for s in chosen:
            for n in self.links[s][layer]:
                if n in chosen and s < n:
                    edges.append([s, n])
        return {"layer": layer, "nodes": sorted(chosen), "edges": edges,
                "total_on_layer": len(nodes_on_layer)}

    def stats(self) -> dict[str, Any]:
        n = len(self.levels)
        deg0 = [len(l[0]) for l in self.links.values()] if n else [0]
        return {**super().stats(), "nodes": n, "max_level": self.max_level, "entry_point": self.entry_point,
                "layer_sizes": self.layer_sizes(), "avg_degree_layer0": round(float(np.mean(deg0)), 2)}

    # ------------------------------------------------------------------ persistence
    def save(self, folder: Path) -> None:
        """Store the graph as flat arrays (CSR style): no pickle, just numbers."""
        slots = np.array(sorted(self.levels), dtype=np.int64)
        levels = np.array([self.levels[s] for s in slots], dtype=np.int64)
        offsets, flat = [0], []
        for s in slots:
            for layer_links in self.links[s]:
                flat.extend(layer_links)
                offsets.append(len(flat))
        np.savez(folder / "hnsw.npz", slots=slots, levels=levels,
                 offsets=np.array(offsets, dtype=np.int64), flat=np.array(flat, dtype=np.int64),
                 meta=np.array([-1 if self.entry_point is None else self.entry_point, self.max_level]))

    def load(self, folder: Path) -> bool:
        f = folder / "hnsw.npz"
        if not f.exists():
            return False
        z = np.load(f)
        self.reset()
        slots, levels, offsets, flat = z["slots"], z["levels"], z["offsets"], z["flat"]
        i = 0
        for s, lvl in zip(slots.tolist(), levels.tolist()):
            self.levels[s] = lvl
            ls = []
            for _ in range(lvl + 1):
                ls.append(flat[offsets[i]:offsets[i + 1]].tolist())
                i += 1
            self.links[s] = ls
        ep, ml = z["meta"].tolist()
        self.entry_point = None if ep < 0 else ep
        self.max_level = ml
        return True

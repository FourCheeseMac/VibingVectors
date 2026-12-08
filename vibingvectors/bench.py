"""Benchmark: the recall vs. speed trade-off, measured on the real data.

"Approximate" nearest-neighbour search means exactly that: HNSW and IVF can
miss some true neighbours in exchange for doing far less work. This measures
by how much, using Flat (exact) as ground truth:

    recall@k = |ANN top-k ∩ exact top-k| / k

Queries are stored vectors with a little noise added (so the answer isn't
trivially "the vector itself"), which mimics real queries landing *near*
documents rather than exactly on them.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .vectordb import Collection, Trace
from .vectordb.distance import normalize


def run_benchmark(col: Collection, n_queries: int = 50, k: int = 10, seed: int = 0,
                  ef_values=(8, 16, 32, 64, 128, 256), nprobe_values=(1, 2, 4, 8, 16, 32),
                  log=None) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    live = np.array(col.store.live_slots())
    picks = rng.choice(live, size=min(n_queries, len(live)), replace=False)
    Q = normalize(col.store.vectors[picks] + rng.normal(scale=0.03, size=(len(picks), col.dim)).astype(np.float32))

    def run(index: str, **params) -> dict[str, Any]:
        lat, comps, results = [], [], []
        for q in Q:
            tr = Trace("bench")
            t0 = time.perf_counter()
            hits = col.query(vector=q, k=k, index=index, trace=tr, **params)
            lat.append((time.perf_counter() - t0) * 1000)
            comps.append(tr.extra.get("distance_computations", 0))
            results.append([h["id"] for h in hits])
        return {"lat": lat, "comps": comps, "results": results}

    if log:
        log("exact (flat) ground truth…")
    flat = run("flat")
    truth = flat["results"]

    def summarize(name: str, param: str | None, value: Any, r: dict) -> dict[str, Any]:
        rec = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(r["results"], truth)]))
        return {"index": name, "param": param, "value": value, "recall": round(rec, 4),
                "latency_ms_mean": round(float(np.mean(r["lat"])), 3),
                "latency_ms_p95": round(float(np.percentile(r["lat"], 95)), 3),
                "distance_computations": int(np.mean(r["comps"]))}

    rows = [summarize("flat", None, None, flat)]
    build = {}
    if "hnsw" in col.indexes:
        for ef in ef_values:
            if log:
                log(f"hnsw ef_search={ef}")
            rows.append(summarize("hnsw", "ef_search", ef, run("hnsw", ef_search=ef)))
    if "ivf" not in col.indexes:
        if log:
            log("building IVF (k-means training)…")
        t0 = time.perf_counter()
        col.ensure_index("ivf")
        build["ivf_build_s"] = round(time.perf_counter() - t0, 2)
    for p in nprobe_values:
        if log:
            log(f"ivf nprobe={p}")
        rows.append(summarize("ivf", "nprobe", p, run("ivf", nprobe=p)))
    return {"n": int(col.store.live_count), "queries": len(Q), "k": k, "rows": rows, **build,
            "ivf": col.indexes["ivf"].stats()}

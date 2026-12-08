"""Advanced: the *shape* of the data. kNN graph → UMAP → HDBSCAN + Leiden → centroids.

Everything else in this project answers "what is near THIS query?". This module
asks a different question: "what groups exist in the whole collection, without
any query at all?" That is *unsupervised learning* on the vectors.

The pipeline (read docs/ADVANCED.md for the long version):

  1. points      one vector per recall (the mean of its problem chunks), ~30k points
  2. kNN graph   for every point, its k most similar points (exact cosine)
  3. UMAP        squash 384-D into 2-D (for your eyes) and 10-D (for clustering),
                 keeping each point's neighbours as neighbours
  4. HDBSCAN     find *dense* regions in the 10-D map; sparse points become "noise"
  5. Leiden      find *communities* in UMAP's weighted neighbour graph: groups of points
                 with many more edges inside the group than between groups
  6. centroids   the average 384-D vector of each cluster, re-normalised. It is a
                 "typical member" you can search with, route queries to, or label.
  7. labels      c-TF-IDF: the words unusually common in a cluster vs the others
  8. compare     how much the two methods agree with each other (ARI/NMI) and with
                 NHTSA's own human-made component labels

Results go to <db>/<collection>/analysis/ and are served by the "Clusters" tab.
They are a derived snapshot: insert/delete more recalls and you must re-run it.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .vectordb import Collection, Trace
from .vectordb.bm25 import tokenize
from .vectordb.trace import tadd

ANALYSIS_DIR = "analysis"

DEFAULTS = dict(
    k=30,                    # neighbours in the kNN graph
    viz_neighbors=15,        # UMAP 2-D: smaller = more local detail
    viz_min_dist=0.35,       # UMAP 2-D: how tightly points may pack (visual only; higher = more spread out)
    cluster_dims=10,         # UMAP for clustering: a few more dims keeps more structure than 2
    min_cluster_size=40,     # HDBSCAN: smallest group worth calling a cluster
    min_samples=10,          # HDBSCAN: how conservative; higher = more points called noise
    resolution=1.0,          # Leiden: higher = more, smaller communities
    min_community=15,        # Leiden communities smaller than this are reported as "tiny" (-1)
    seed=42,
)

# Words that are everywhere in recall text and make useless labels.
LABEL_STOPWORDS = set("""
vehicle vehicles may certain recall recalled could increasing increase risk crash injury injuries
model models year years dealers dealer will free charge owners owner notified manufacturer
condition result resulting cause causing occur which also within without due potential possible
affected subject equipped some all one two new replace replaced inspect remedy notification
defect consequence summary description notes component components
recalling inc llc corp corporation company co ltd america usa us north international group
""".split())


def brand_words(texts: list[str], metas: list[dict]) -> set[str]:
    """Words that are really brand or model names: in most recalls that mention them, they are also
    part of that recall's make or manufacturer. ("ford" → brand; "trailer" → appears all
    over the place in non-trailer-brand recalls, so it stays a defect word.)"""
    df: Counter = Counter()
    branded: Counter = Counter()
    for text, m in zip(texts, metas):
        own = set(tokenize(" ".join((m.get("makes") or []) + (m.get("models") or []) + [m.get("manufacturer") or ""])))
        for t in set(tokenize(text)):
            df[t] += 1
            if t in own:
                branded[t] += 1
    return {t for t, n in branded.items() if df[t] >= 3 and n / df[t] >= 0.5}


# ---------------------------------------------------------------------------- 1. points

def recall_points(col: Collection, trace: Trace | None = None) -> tuple[list[str], np.ndarray, list[dict], list[str]]:
    """Group live chunks by campaign and average them into one vector per recall.

    Why average? A recall has 1-3 "problem" chunks (defect + consequence) and
    1-3 "remedy" chunks. We want to group recalls by *what went wrong*, so we
    use the problem chunks; old recalls with only a NOTES field fall back to
    whatever chunks they have. The mean of unit vectors is then re-normalised.
    """
    store = col.store
    groups: dict[str, tuple[list[int], list[int]]] = {}
    for s in store.live_slots():
        m = store.metadatas[s] or {}
        c = m.get("campno")
        if not c:
            continue
        g = groups.setdefault(c, ([], []))
        (g[0] if m.get("chunk_type") == "problem" else g[1]).append(s)
    campnos = sorted(groups)
    X = np.empty((len(campnos), store.dim), dtype=np.float32)
    metas, texts = [], []
    for i, c in enumerate(campnos):
        problem, other = groups[c]
        slots = problem or other
        v = store.vectors[slots].mean(axis=0)
        X[i] = v / (np.linalg.norm(v) or 1.0)
        metas.append(store.metadatas[slots[0]] or {})
        # drop the context header line ("Recall X ... HONDA: CR-V ...") so labels describe defects, not brands
        texts.append(" ".join((store.documents[s] or "").split("\n", 1)[-1] for s in slots))
    tadd(trace, "points", f"{len(store.live_slots()):,} live chunks → {len(campnos):,} recall vectors "
         f"(mean of problem chunks, re-normalised)", chunks=len(store.live_slots()), points=len(campnos))
    return campnos, X, metas, texts


# ---------------------------------------------------------------------------- 2. kNN graph

def knn_graph(X: np.ndarray, k: int, trace: Trace | None = None, block: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Exact k nearest neighbours by cosine, computed in blocks of rows.

    Each block is one matrix multiply (block × N similarities), then
    argpartition picks the top k without fully sorting N numbers. At 30k points
    this is ~1 billion dot products and takes seconds. At 30 million you would
    build the same graph with an approximate index (the HNSW from LEARN.md
    chapter 5 or NN-descent): that is exactly what UMAP does on its own when
    you don't hand it a graph.

    Returns (indices, cosine distances), both N × k, with each point itself in column 0
    (UMAP's convention).
    """
    n = len(X)
    k = min(k, n)
    idx = np.empty((n, k), dtype=np.int32)
    sim = np.empty((n, k), dtype=np.float32)
    for a in range(0, n, block):
        b = min(n, a + block)
        S = X[a:b] @ X.T
        rows = np.arange(b - a)
        S[rows, np.arange(a, b)] = 2.0                    # force "self" to rank first, even among exact duplicates
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, axis=1)
        order = np.argsort(-ps, axis=1)
        idx[a:b] = np.take_along_axis(part, order, axis=1)
        sim[a:b] = np.take_along_axis(ps, order, axis=1)
    sim[:, 0] = 1.0
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    tadd(trace, "knn", f"exact {k}-NN graph: {n:,} × {n:,} cosine similarities in blocks of {block}; "
         f"median similarity to the {k - 1}th neighbour = {float(np.median(sim[:, -1])):.3f}",
         n=n, k=k, edges=n * (k - 1), median_kth_sim=round(float(np.median(sim[:, -1])), 4))
    return idx, dist


# ---------------------------------------------------------------------------- 3. UMAP

def run_umap(X: np.ndarray, knn: tuple[np.ndarray, np.ndarray], n_neighbors: int, n_components: int,
             min_dist: float, seed: int, trace: Trace | None = None, label: str = ""):
    """Fit UMAP from our precomputed kNN graph. Returns (embedding, fuzzy graph).

    UMAP in two moves:
      (a) turn each point's k neighbours into weighted edges. The weight is
          "how sure are we these two are neighbours", scaled per point so dense
          and sparse regions count equally. This is the *fuzzy graph*.
      (b) place points in low-D and nudge them until the low-D neighbour graph
          looks like (a): neighbours pull together, random non-neighbours push apart.
    """
    import umap  # imported lazily: numba compiles on first import (~10 s)

    t = time.perf_counter()
    idx, dist = knn
    reducer = umap.UMAP(compatibility_layout=True, n_jobs=1, n_neighbors=n_neighbors, n_components=n_components, min_dist=min_dist,
                        metric="cosine", random_state=seed,
                        precomputed_knn=(np.ascontiguousarray(idx[:, :n_neighbors]),
                                         np.ascontiguousarray(dist[:, :n_neighbors])))
    with warnings.catch_warnings():               # "transform unavailable": expected, we gave it our own graph
        warnings.simplefilter("ignore", UserWarning)
        Z = reducer.fit_transform(X).astype(np.float32)
    g = reducer.graph_
    tadd(trace, "umap", f"UMAP{label}: 384-D → {n_components}-D using {n_neighbors} neighbours, "
         f"min_dist={min_dist}; fuzzy graph has {g.nnz // 2:,} weighted edges",
         n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist,
         fuzzy_edges=int(g.nnz // 2), seconds=round(time.perf_counter() - t, 1))
    return Z, g


# ---------------------------------------------------------------------------- 4. HDBSCAN

def run_hdbscan(Z: np.ndarray, min_cluster_size: int, min_samples: int,
                trace: Trace | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Density clustering. Returns (labels with -1 = noise, membership strength 0..1).

    HDBSCAN in three moves:
      (a) "core distance" = distance to your min_samples-th neighbour (small = you live
          somewhere dense). Distances are stretched so sparse points look farther away.
      (b) build a tree by raising a density threshold: at low density everything is one
          blob; as it rises the blob splits into islands and points drop off as noise.
      (c) keep the islands that survive the longest ("excess of mass") and are at least
          min_cluster_size big. No need to say how many clusters you want.
    """
    from sklearn.cluster import HDBSCAN

    t = time.perf_counter()
    h = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                cluster_selection_method="eom", copy=True).fit(Z)
    labels, prob = _relabel_by_size(h.labels_), h.probabilities_.astype(np.float32)
    n_clusters = int(labels.max() + 1)
    noise = float((labels < 0).mean())
    tadd(trace, "hdbscan", f"HDBSCAN found {n_clusters} dense clusters; {noise:.0%} of recalls are noise "
         f"(not dense enough to belong anywhere)", clusters=n_clusters, noise_fraction=round(noise, 4),
         min_cluster_size=min_cluster_size, min_samples=min_samples,
         seconds=round(time.perf_counter() - t, 1))
    return labels, prob


# ---------------------------------------------------------------------------- 5. Leiden

def run_leiden(graph, resolution: float, min_community: int, seed: int,
               trace: Trace | None = None) -> tuple[np.ndarray, float]:
    """Community detection on UMAP's fuzzy kNN graph. Returns (labels, modularity).

    Leiden in three moves (repeated until nothing improves):
      (a) local moving: move single nodes to the neighbouring community that most
          improves the *quality* score (here: modularity with a resolution knob:
          "edges inside communities minus what you'd expect by chance").
      (b) refinement: split each community into well-connected sub-communities.
          This is what Leiden adds over the older Louvain method, and it
          guarantees no community is internally disconnected.
      (c) aggregation: collapse each community into a single node and repeat on that
          smaller graph.
    Every point gets a community (no noise), so we report communities smaller than
    min_community as -1 ("tiny") to keep the picture readable.
    """
    import igraph as ig
    import leidenalg

    t = time.perf_counter()
    coo = graph.tocoo()
    keep = coo.row < coo.col                              # the fuzzy graph is symmetric: keep each edge once
    edges = np.column_stack([coo.row[keep], coo.col[keep]])
    g = ig.Graph(n=graph.shape[0], edges=edges.tolist(), directed=False)
    g.es["weight"] = coo.data[keep].astype(float).tolist()
    part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights="weight",
                                    resolution_parameter=resolution, seed=seed, n_iterations=-1)
    raw = np.asarray(part.membership)
    modularity = float(g.modularity(part.membership, weights="weight"))
    sizes = np.bincount(raw)
    raw = np.where(sizes[raw] >= min_community, raw, -1)
    labels = _relabel_by_size(raw)
    tiny = int((sizes < min_community).sum())
    tadd(trace, "leiden", f"Leiden found {labels.max() + 1} communities (+{tiny} tiny ones under {min_community} "
         f"members, holding {float((labels < 0).mean()):.1%} of recalls); modularity = {modularity:.3f}",
         communities=int(labels.max() + 1), tiny=tiny, modularity=round(modularity, 4), resolution=resolution,
         graph_edges=len(edges), seconds=round(time.perf_counter() - t, 1))
    return labels, modularity


def _relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Renumber clusters 0, 1, 2... from biggest to smallest; -1 stays -1."""
    out = np.full(len(labels), -1, dtype=np.int32)
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    for new, old in enumerate(ids[np.argsort(-counts, kind="stable")]):
        out[labels == old] = new
    return out


# ---------------------------------------------------------------------------- 6+7. centroids & labels

def ctfidf(texts: list[str], labels: np.ndarray, top: int = 6,
           exclude: set[str] = frozenset()) -> dict[int, list[tuple[str, float]]]:
    """Class-based TF-IDF: treat each cluster as ONE big document and ask which
    words (and two-word phrases) are frequent in it but rare across clusters.

        score(term, cluster) = tf(term in cluster) × log(1 + avg_words_per_cluster / total_freq(term))
    """
    per: dict[int, Counter] = {}
    for text, lab in zip(texts, labels):
        if lab < 0:
            continue
        toks = [t for t in tokenize(text)
                if t not in LABEL_STOPWORDS and t not in exclude and len(t) > 2 and not t.isdigit()]
        c = per.setdefault(int(lab), Counter())
        c.update(toks)
        c.update(f"{a} {b}" for a, b in zip(toks, toks[1:]) if a != b)
    if not per:
        return {}
    total = Counter()
    for c in per.values():
        total.update(c)
    avg = sum(sum(c.values()) for c in per.values()) / len(per)
    out = {}
    for lab, c in per.items():
        n = sum(c.values()) or 1
        scored = [(t, (f / n) * math.log(1 + avg / total[t])) for t, f in c.items() if f >= 3]
        scored.sort(key=lambda x: -x[1])
        chosen: list[tuple[str, float]] = []
        for t, s in scored:                                # skip a word already covered by a chosen phrase
            if any(t in ch or ch in t for ch, _ in chosen):
                continue
            chosen.append((t, round(s, 5)))
            if len(chosen) == top:
                break
        out[lab] = chosen
    return out


def describe_clusters(labels: np.ndarray, X: np.ndarray, Y2: np.ndarray, campnos: list[str], metas: list[dict],
                      texts: list[str], prob: np.ndarray | None = None,
                      exclude: set[str] = frozenset()) -> tuple[list[dict], np.ndarray]:
    """Centroid, size, cohesion, labels and facets for each cluster. Returns (clusters, centroid matrix)."""
    terms = ctfidf(texts, labels, exclude=exclude)
    n_clusters = int(labels.max() + 1) if len(labels) else 0
    C = np.zeros((n_clusters, X.shape[1]), dtype=np.float32)
    out = []
    for c in range(n_clusters):
        members = np.flatnonzero(labels == c)
        mean = X[members].mean(axis=0)
        # The length of the mean of unit vectors is a free tightness score:
        # 1.0 = all members identical, ~0 = pointing every which way.
        cohesion = float(np.linalg.norm(mean))
        C[c] = mean / (cohesion or 1.0)
        sims = X[members] @ C[c]
        order = members[np.argsort(-sims)]
        comp = Counter(_component_group(metas[i]) for i in members)
        makes = Counter(m for i in members for m in (metas[i].get("makes") or [])[:3])
        years = [metas[i].get("report_year") for i in members if metas[i].get("report_year")]
        units = sum(int(metas[i].get("units_affected") or 0) for i in members)
        t = terms.get(c, [])
        out.append({
            "id": c,
            "size": int(len(members)),
            "name": " · ".join(w for w, _ in t[:3]) or f"cluster {c}",
            "terms": t,
            "cohesion": round(cohesion, 4),
            "mean_membership": round(float(prob[members].mean()), 3) if prob is not None else None,
            # where to draw the label: the median is robust to a few stray members far away
            "xy": [round(float(v), 4) for v in np.median(Y2[members], axis=0)],
            "medoid": campnos[int(order[0])],             # the real recall closest to the centroid
            "examples": [campnos[int(i)] for i in order[:5]],
            "components": [[k, v] for k, v in comp.most_common(4)],
            "makes": [[k, v] for k, v in makes.most_common(5)],
            "years": [int(min(years)), int(np.median(years)), int(max(years))] if years else None,
            "units_affected": units,
            "do_not_drive": int(sum(bool(metas[i].get("do_not_drive")) for i in members)),
        })
    return out, C


def _component_group(meta: dict) -> str:
    """'AIR BAGS: FRONTAL: DRIVER SIDE' → 'AIR BAGS' (NHTSA's top-level category)."""
    return (meta.get("component") or "UNKNOWN").split(":")[0].strip() or "UNKNOWN"


# ---------------------------------------------------------------------------- 8. compare

def compare(hdb: np.ndarray, leiden: np.ndarray, metas: list[dict], trace: Trace | None = None) -> dict[str, Any]:
    """Agreement scores. 1.0 = identical groupings, ~0 = no better than chance.

    ARI (adjusted Rand index) counts pairs of points: are they together in both, or apart in both?
    NMI (normalised mutual information) asks: if I know a point's group under A, how much does that
    tell me about its group under B?
    """
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    comp = np.array([_component_group(m) for m in metas])
    both = (hdb >= 0) & (leiden >= 0)
    res = {
        "hdbscan_vs_leiden": {"ari": round(float(adjusted_rand_score(hdb[both], leiden[both])), 4),
                              "nmi": round(float(normalized_mutual_info_score(hdb[both], leiden[both])), 4),
                              "points_compared": int(both.sum())},
        "hdbscan_vs_component": {"nmi": round(float(normalized_mutual_info_score(comp[hdb >= 0], hdb[hdb >= 0])), 4)},
        "leiden_vs_component": {"nmi": round(float(normalized_mutual_info_score(comp[leiden >= 0], leiden[leiden >= 0])), 4)},
    }
    # crosswalk: for each HDBSCAN cluster, the Leiden community holding most of its members
    cross = []
    for c in range(int(hdb.max() + 1)):
        m = leiden[hdb == c]
        m = m[m >= 0]
        if len(m):
            best, cnt = Counter(m.tolist()).most_common(1)[0]
            cross.append([c, int(best), round(cnt / int((hdb == c).sum()), 3)])
    res["crosswalk"] = cross
    tadd(trace, "compare", f"agreement HDBSCAN↔Leiden: ARI={res['hdbscan_vs_leiden']['ari']}, "
         f"NMI={res['hdbscan_vs_leiden']['nmi']}; NMI with NHTSA component labels: "
         f"HDBSCAN {res['hdbscan_vs_component']['nmi']}, Leiden {res['leiden_vs_component']['nmi']}",
         **{k: v for k, v in res.items() if k != "crosswalk"})
    return res


# ---------------------------------------------------------------------------- the whole pipeline

def analyze(col: Collection, trace: Trace | None = None, out_dir: Path | None = None, **params) -> dict[str, Any]:
    p = {**DEFAULTS, **params}
    out_dir = Path(out_dir or col.folder / ANALYSIS_DIR)
    t0 = time.perf_counter()
    timings = {}

    def tick(name):
        nonlocal t0
        timings[name] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()

    campnos, X, metas, texts = recall_points(col, trace); tick("points")
    knn = knn_graph(X, p["k"] + 1, trace); tick("knn")                    # +1 because column 0 is the point itself
    Y2, _ = run_umap(X, knn, p["viz_neighbors"], 2, p["viz_min_dist"], p["seed"], trace, " (map)"); tick("umap_2d")
    Zc, fuzzy = run_umap(X, knn, p["k"], p["cluster_dims"], 0.0, p["seed"], trace, " (for clustering)"); tick("umap_10d")
    hdb, prob = run_hdbscan(Zc, p["min_cluster_size"], p["min_samples"], trace); tick("hdbscan")
    leiden, modularity = run_leiden(fuzzy, p["resolution"], p["min_community"], p["seed"], trace); tick("leiden")

    # normalise the 2-D map into [0, 1] × [0, 1] for drawing
    lo, hi = np.percentile(Y2, 0.5, axis=0), np.percentile(Y2, 99.5, axis=0)
    Y2 = np.clip((Y2 - lo) / np.maximum(hi - lo, 1e-9), -0.05, 1.05).astype(np.float32)

    brands = brand_words(texts, metas)
    tadd(trace, "label", f"{len(brands):,} brand/model words (ford, silverado, forest, river...) kept out of cluster names "
         f"so names describe defects; the clusters themselves still see them")
    hdb_clusters, hdb_C = describe_clusters(hdb, X, Y2, campnos, metas, texts, prob, brands)
    lei_clusters, lei_C = describe_clusters(leiden, X, Y2, campnos, metas, texts, exclude=brands)
    tadd(trace, "centroid", f"computed {len(hdb_clusters)} HDBSCAN + {len(lei_clusters)} Leiden centroids "
         f"(mean member vector, re-normalised) and c-TF-IDF labels")
    tick("describe")
    metrics = compare(hdb, leiden, metas, trace); tick("compare")
    metrics["leiden_modularity"] = round(modularity, 4)
    metrics["hdbscan_noise_fraction"] = round(float((hdb < 0).mean()), 4)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "recall_vectors.npy", X)
    np.savez(out_dir / "centroids.npz", hdbscan=hdb_C, leiden=lei_C)
    np.savez(out_dir / "points.npz", xy=Y2, hdbscan=hdb, hdbscan_prob=prob, leiden=leiden,
             campnos=np.array(campnos))
    (out_dir / "points.json").write_text(json.dumps(_points_payload(campnos, Y2, hdb, prob, leiden, metas)),
                                         encoding="utf-8")
    summary = {
        "params": p, "timings_s": timings, "metrics": metrics, "n_points": len(campnos),
        "source": {"live_chunks": col.store.live_count, "last_lsn": col.wal.last_lsn,
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")},
        "hdbscan": hdb_clusters, "leiden": lei_clusters,
        "trace": trace.to_dict() if trace else None,
    }
    (out_dir / "clusters.json").write_text(json.dumps(summary), encoding="utf-8")
    tadd(trace, "save", f"wrote analysis to {out_dir}", files=sorted(f.name for f in out_dir.iterdir()))
    if trace:
        summary["trace"] = trace.to_dict()
        (out_dir / "clusters.json").write_text(json.dumps(summary), encoding="utf-8")
    return summary


def _points_payload(campnos, Y2, hdb, prob, leiden, metas) -> dict[str, Any]:
    """Column-oriented arrays (much smaller than a list of objects) plus lookup tables."""
    make_counts = Counter((m.get("makes") or ["?"])[0] for m in metas)
    makes = [k for k, _ in make_counts.most_common()]
    comps = [k for k, _ in Counter(_component_group(m) for m in metas).most_common()]
    mi, ci = {k: i for i, k in enumerate(makes)}, {k: i for i, k in enumerate(comps)}
    return {
        "n": len(campnos),
        "campno": campnos,
        "x": [round(float(v), 4) for v in Y2[:, 0]],
        "y": [round(float(v), 4) for v in Y2[:, 1]],
        "hdbscan": hdb.tolist(),
        "prob": [round(float(v), 2) for v in prob],
        "leiden": leiden.tolist(),
        "year": [int(m.get("report_year") or 0) for m in metas],
        "make": [mi[(m.get("makes") or ["?"])[0]] for m in metas],
        "comp": [ci[_component_group(m)] for m in metas],
        "units": [int(m.get("units_affected") or 0) for m in metas],
        "dnd": [1 if (m.get("do_not_drive") or m.get("park_outside")) else 0 for m in metas],
        "makes": makes,
        "comps": comps,
    }


# ---------------------------------------------------------------------------- using the result

class ClusterMap:
    """A loaded analysis, for the server: place a new query onto the map and route it to clusters."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.summary = json.loads((folder / "clusters.json").read_text(encoding="utf-8"))
        pts = np.load(folder / "points.npz")
        self.xy, self.campnos = pts["xy"], [str(c) for c in pts["campnos"]]
        self.labels = {"hdbscan": pts["hdbscan"], "leiden": pts["leiden"]}
        self.X = np.load(folder / "recall_vectors.npy")
        cz = np.load(folder / "centroids.npz")
        self.centroids = {"hdbscan": cz["hdbscan"], "leiden": cz["leiden"]}
        self.index_of = {c: i for i, c in enumerate(self.campnos)}

    @staticmethod
    def exists(folder: Path) -> bool:
        return (folder / "clusters.json").exists() and (folder / "points.npz").exists()

    def locate(self, q: np.ndarray, k: int = 10, n_similar: int = 300) -> dict[str, Any]:
        """Where would this query land?

        UMAP can't place new points here (we gave it a precomputed graph), so we use the
        simple, honest trick: put the query at the similarity-weighted average position of
        its k nearest recalls. Then compare it to every centroid: the nearest centroid is
        the cluster it "belongs" to. That centroid lookup is the same idea IVF uses to pick
        which lists to scan, here with centroids found by density/graph instead of k-means.
        """
        sims = self.X @ q
        top = np.argpartition(-sims, k)[:k]
        top = top[np.argsort(-sims[top])]
        w = np.maximum(sims[top], 0) ** 4 + 1e-9                # sharpen: the closest few dominate
        xy = (self.xy[top] * w[:, None]).sum(0) / w.sum()
        similar = np.argpartition(-sims, n_similar)[:n_similar]
        similar = similar[np.argsort(-sims[similar])]
        routes = {}
        for method, C in self.centroids.items():
            cs = C @ q
            order = np.argsort(-cs)[:5]
            routes[method] = [{"id": int(c), "similarity": round(float(cs[c]), 4)} for c in order]
        return {"xy": [round(float(v), 4) for v in xy],
                "neighbors": [{"i": int(i), "campno": self.campnos[i], "similarity": round(float(sims[i]), 4)}
                              for i in top],
                "similar": similar.tolist(),
                "similar_sims": [round(float(s), 3) for s in sims[similar]],
                "routes": routes}

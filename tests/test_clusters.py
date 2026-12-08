"""Tests for the advanced clustering pipeline (kNN graph → UMAP → HDBSCAN + Leiden → centroids).

A synthetic collection of 4 clear defect topics, embedded with the hashing embedder:
no model download, no NHTSA files. UMAP's numba code compiles on first use, so the
first test here takes ~20-30 s.
"""

import random

import numpy as np
import pytest
from sklearn.metrics import homogeneity_score

from vibingvectors.clusters import ClusterMap, analyze, brand_words, ctfidf, knn_graph
from vibingvectors.embeddings import HashingEmbedder
from vibingvectors.ingest import COLLECTION
from vibingvectors.vectordb import Trace, VectorDB

TOPICS = {
    "AIR BAGS": "the air bag inflator may rupture and metal fragments may strike occupants",
    "SERVICE BRAKES": "brake fluid may leak from the master cylinder reducing braking ability",
    "SEAT BELTS": "the seat belt buckle may not latch properly and fail to restrain the occupant",
    "TIRES": "the tire tread may separate from the sidewall causing sudden loss of pressure",
}
FILLER = "dashboard engine bracket wiring sensor module harness cover clip panel housing switch".split()
MAKES = ["ZORBA", "QUILL", "MERIDIAN"]
PER_TOPIC = 90


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("cl")
    rnd = random.Random(0)
    emb = HashingEmbedder()
    db = VectorDB(root)
    col = db.create_collection(COLLECTION, emb.dim, embedder=emb.name)
    ids, docs, metas, truth = [], [], [], []
    n = 0
    for t, (comp, text) in enumerate(TOPICS.items()):
        for _ in range(PER_TOPIC):
            n += 1
            make = rnd.choice(MAKES)
            campno = f"24V{n:03d}000"
            extra = " ".join(rnd.sample(FILLER, 2))
            header = f"Recall {campno}. {make}: MODEL 2020. Component: {comp}."
            meta = {"campno": campno, "makes": [make], "models": [f"{make} MODEL"], "component": comp,
                    "manufacturer": f"{make} Motors", "report_year": 2000 + n % 25, "units_affected": n}
            ids.append(f"{campno}:problem")
            docs.append(f"{header}\n{make} Motors is recalling certain vehicles. {text} {extra}")
            metas.append({**meta, "chunk_type": "problem"})
            ids.append(f"{campno}:remedy")                 # identical for every recall: must NOT drive clustering
            docs.append(f"{header}\nDealers will replace the part free of charge.")
            metas.append({**meta, "chunk_type": "remedy"})
            truth.append(t)
    col.upsert(ids, emb.embed(docs), docs, metas)
    tr = Trace("analyze")
    summary = analyze(col, tr, k=10, viz_neighbors=10, min_cluster_size=15, min_samples=5, min_community=10)
    yield {"db": db, "col": col, "summary": summary, "truth": np.array(truth), "trace": tr, "root": root}
    db.close()


def test_knn_graph_is_exact_and_self_first():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 16)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    idx, dist = knn_graph(X, 8)
    assert (idx[:, 0] == np.arange(200)).all() and np.allclose(dist[:, 0], 0)
    brute = np.argsort(-(X @ X.T), axis=1)[:, :8]
    assert all(set(a) == set(b) for a, b in zip(idx, brute))
    assert (np.diff(dist, axis=1) >= -1e-6).all()          # sorted nearest-first


def test_one_point_per_recall_and_files(built):
    s = built["summary"]
    assert s["n_points"] == len(TOPICS) * PER_TOPIC
    folder = built["col"].folder / "analysis"
    for f in ("clusters.json", "points.json", "points.npz", "centroids.npz", "recall_vectors.npy"):
        assert (folder / f).exists()
    phases = [st.phase for st in built["trace"].steps]
    for p in ("points", "knn", "umap", "hdbscan", "leiden", "centroid", "compare"):
        assert p in phases


def test_hdbscan_and_leiden_recover_the_topics(built):
    pts = np.load(built["col"].folder / "analysis" / "points.npz")
    truth = built["truth"]
    for method in ("hdbscan", "leiden"):
        lab = pts[method]
        keep = lab >= 0
        assert keep.mean() > 0.7, method
        # Purity, not an exact match: each found cluster must hold ONE topic. HDBSCAN may also split a
        # topic by make, because the text says "ZORBA Motors is recalling..." (the brand effect from ADVANCED.md A7).
        assert homogeneity_score(truth[keep], lab[keep]) > 0.95, method
        assert len(set(lab[keep])) >= len(TOPICS), method
    assert built["summary"]["metrics"]["hdbscan_vs_leiden"]["nmi"] > 0.8


def test_centroids_names_and_cohesion(built):
    clusters = built["summary"]["hdbscan"]
    names = " ".join(c["name"] for c in clusters)
    for word in ("inflator", "brake", "buckle", "tread"):
        assert word in names
    for c in clusters:
        assert 0 < c["cohesion"] <= 1.0001 and c["medoid"] in c["examples"]
        assert not any(t.startswith(("zorba", "quill", "meridian")) for t, _ in c["terms"])   # brand words kept out


def test_brand_words_and_ctfidf():
    texts = ["zorba motors brake leak", "zorba motors brake fluid", "quill tire tread", "quill tire sidewall", "brake noise"]
    metas = [{"makes": ["ZORBA"]}, {"makes": ["ZORBA"]}, {"makes": ["QUILL"]}, {"makes": ["QUILL"]}, {"makes": ["X"]}]
    assert {"zorba"} <= brand_words(texts * 2, metas * 2)
    assert "brake" not in brand_words(texts * 2, metas * 2)
    terms = ctfidf(["brake fluid leak"] * 3 + ["tire tread sidewall"] * 3, np.array([0, 0, 0, 1, 1, 1]))
    assert "brake" in " ".join(t for t, _ in terms[0]) and "tire" in " ".join(t for t, _ in terms[1])


def test_locate_routes_query_to_its_cluster(built):
    cm = ClusterMap(built["col"].folder / "analysis")
    q = HashingEmbedder().embed(["the seat belt buckle will not latch"])[0]
    r = cm.locate(q, k=5, n_similar=20)
    best = r["routes"]["hdbscan"][0]["id"]
    assert "buckle" in built["summary"]["hdbscan"][best]["name"] or "belt" in built["summary"]["hdbscan"][best]["name"]
    assert 0 <= r["xy"][0] <= 1.1 and len(r["similar"]) == 20


def test_cluster_api(built):
    from fastapi.testclient import TestClient

    from vibingvectors.server import create_app

    built["db"].close()
    c = TestClient(create_app(built["root"]))
    s = c.get("/api/clusters").json()
    assert s["ready"] and not s["stale"] and len(s["hdbscan"]) >= 4
    pts = c.get("/api/clusters/points").json()
    assert pts["n"] == len(pts["x"]) == len(TOPICS) * PER_TOPIC
    assert c.get("/api/clusters/point/0").json()["campno"] == pts["campno"][0]
    loc = c.post("/api/clusters/locate", json={"query": "tire tread separates"}).json()
    assert loc["routes"]["leiden"] and len(loc["neighbors"]) == 10

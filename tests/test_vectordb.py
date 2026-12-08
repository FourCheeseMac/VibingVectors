"""Tests for the vector database itself (no model downloads, no NHTSA files needed)."""

import numpy as np
import pytest

from vibingvectors.vectordb import Trace, VectorDB
from vibingvectors.vectordb.bm25 import BM25Index, reciprocal_rank_fusion, tokenize
from vibingvectors.vectordb.distance import distance, normalize
from vibingvectors.vectordb.filters import matches
from vibingvectors.vectordb.wal import WriteAheadLog

DIM = 32


def clustered(n, seed=0, dim=DIM, k=10):
    rng = np.random.default_rng(seed)
    centers = normalize(rng.normal(size=(k, dim)))
    return normalize(centers[rng.integers(k, size=n)] + rng.normal(scale=0.15, size=(n, dim))).astype(np.float32)


@pytest.fixture
def col(tmp_path):
    db = VectorDB(tmp_path)
    c = db.create_collection("t", DIM, indexes={"hnsw": {"M": 16, "ef_construction": 100}})
    X = clustered(1500)
    c.upsert([f"id{i}" for i in range(len(X))], X, [f"document number {i} about group {i % 5}" for i in range(len(X))],
             [{"group": i % 5, "even": i % 2 == 0, "tags": ["a", "b"] if i % 3 == 0 else ["c"]} for i in range(len(X))])
    yield c
    db.close()


def test_normalize_and_cosine():
    v = normalize(np.array([3.0, 4.0]))
    assert np.isclose(np.linalg.norm(v), 1.0)
    assert np.isclose(distance(v, v, "cosine"), 0.0, atol=1e-6)


def recall_at(col, index, queries, k=10, **params):
    total = 0.0
    for q in queries:
        truth = {r["id"] for r in col.query(q, k=k, index="flat")}
        got = {r["id"] for r in col.query(q, k=k, index=index, **params)}
        total += len(truth & got) / k
    return total / len(queries)


def test_hnsw_recall_is_high(col):
    Q = clustered(50, seed=7)
    assert recall_at(col, "hnsw", Q, ef_search=100) >= 0.95


def test_ivf_recall_improves_with_nprobe(col):
    col.ensure_index("ivf", nlist=32)
    Q = clustered(50, seed=8)
    low, high = recall_at(col, "ivf", Q, nprobe=1), recall_at(col, "ivf", Q, nprobe=16)
    assert high >= low and high >= 0.9


def test_flat_finds_exact_self(col):
    v = col.get("id42", include_vector=True)["vector"]
    assert col.query(np.array(v), k=1, index="flat")[0]["id"] == "id42"


def test_delete_is_never_returned(col):
    v = np.array(col.get("id7", include_vector=True)["vector"])
    assert col.query(v, k=1)[0]["id"] == "id7"
    assert col.delete(["id7"]) == 1
    for idx in ("hnsw", "flat"):
        assert all(r["id"] != "id7" for r in col.query(v, k=20, index=idx))
    assert col.get("id7") is None
    assert col.store.tombstones == 1


def test_update_tombstones_old_slot(col):
    old = col.get("id3")["slot"]
    tr = Trace("upsert")
    (new,) = col.upsert(["id3"], clustered(1, seed=99), ["replaced"], [{}], trace=tr)
    assert new != old and col.store.deleted[old]
    assert col.get("id3")["document"] == "replaced"
    assert any("update is a delete + insert" in s.message for s in tr.steps)


def test_metadata_filter(col):
    q = clustered(1, seed=5)[0]
    for idx in ("hnsw", "flat"):
        res = col.query(q, k=10, where={"group": 2}, index=idx)
        assert res and all(r["metadata"]["group"] == 2 for r in res)
    res = col.query(q, k=10, where={"$and": [{"even": True}, {"tags": {"$contains": "a"}}]})
    assert all(r["metadata"]["even"] and "a" in r["metadata"]["tags"] for r in res)


def test_filter_operators():
    m = {"year": 2015, "makes": ["HONDA", "ACURA"], "name": "Civic Hybrid"}
    assert matches(m, {"year": {"$gte": 2010, "$lt": 2020}})
    assert matches(m, {"makes": {"$contains": "honda"}})
    assert matches(m, {"name": {"$contains": "hybrid"}})
    assert matches(m, {"$or": [{"year": 1999}, {"year": {"$in": [2015, 2016]}}]})
    assert not matches(m, {"$not": {"year": 2015}})
    assert matches(m, {"missing": {"$exists": False}})


def test_keyword_and_hybrid(col):
    res = col.query(text="number 1234", k=3, mode="keyword")
    assert res[0]["id"] == "id1234"
    v = np.array(col.get("id10", include_vector=True)["vector"])
    res = col.query(v, text="number 10", k=5, mode="hybrid")
    assert res[0]["id"] == "id10" and res[0]["vector_rank"] and res[0]["keyword_rank"]


def test_bm25_idf_prefers_rare_words():
    b = BM25Index()
    for i, t in enumerate(["the brake failed", "the brake works", "airbag rupture", "the brake squeaks"]):
        b.add(i, t)
    assert b.idf("airbag") > b.idf("brake")
    assert b.search("airbag", 1)[0][1] == 2
    assert tokenize("The Air-Bag!") == ["air", "bag"]


def test_rrf():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert [s for _, s in fused][:2] == [1, 3]


def test_wal_replay_after_crash(tmp_path):
    db = VectorDB(tmp_path)
    c = db.create_collection("w", DIM)
    X = clustered(30)
    c.upsert([f"a{i}" for i in range(20)], X[:20])
    c.checkpoint()
    c.upsert(["late"], X[20:21])
    c.delete(["a0"])
    c.wal.close()
    with open(c.folder / "wal.log", "ab") as fh:
        fh.write(b'deadbeef {"lsn":99,"op":"ups')     # torn final record
    db._open.clear()
    tr = Trace("open")
    c2 = VectorDB(tmp_path).get_collection("w", tr)
    assert c2.get("late") is not None and c2.get("a0") is None
    assert c2.recovery_report["replayed"] == 2 and c2.recovery_report["torn_tail_records"] == 1
    # recovered DB keeps working and survives another restart
    c2.upsert(["after"], X[21:22])
    c2.close()
    c3 = VectorDB(tmp_path).get_collection("w")
    assert c3.get("after") is not None and c3.get("late") is not None


def test_wal_checksum_detects_corruption(tmp_path):
    w = WriteAheadLog(tmp_path / "x.log")
    w.append({"op": "delete", "id": "a"})
    w.append({"op": "delete", "id": "b"})
    w.close()
    data = (tmp_path / "x.log").read_bytes().replace(b'"a"', b'"z"')
    (tmp_path / "x.log").write_bytes(data)
    statuses = [s for _, s in WriteAheadLog.read(tmp_path / "x.log")]
    assert statuses == ["corrupt", "ok"]


def test_snapshot_roundtrip_preserves_graph(col, tmp_path):
    col.checkpoint()
    q = clustered(1, seed=3)[0]
    before = [r["id"] for r in col.query(q, k=5)]
    col.close()
    c2 = VectorDB(col.folder.parent).get_collection("t")
    assert [r["id"] for r in c2.query(q, k=5)] == before
    assert c2.indexes["hnsw"].stats()["nodes"] == col.indexes["hnsw"].stats()["nodes"]


def test_compaction_removes_tombstones(col):
    col.delete([f"id{i}" for i in range(100)])
    q = clustered(1, seed=11)[0]
    before = [r["id"] for r in col.query(q, k=5, index="flat")]
    stats = col.compact()
    assert stats["removed"] == 100 and col.store.tombstones == 0 and col.store.count == 1400
    assert [r["id"] for r in col.query(q, k=5, index="flat")] == before
    assert recall_at(col, "hnsw", clustered(20, seed=12), ef_search=100) >= 0.95


def test_trace_records_hnsw_path(col):
    tr = Trace("q")
    col.query(clustered(1, seed=1)[0], k=5, trace=tr)
    path = tr.extra["hnsw_path"]
    assert path[-1]["layer"] == 0 and tr.extra["distance_computations"] < col.store.count

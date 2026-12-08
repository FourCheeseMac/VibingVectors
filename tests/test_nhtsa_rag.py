"""Tests for the NHTSA loader, chunking and the RAG pipeline (offline mode, hashing embedder).

They build tiny fake NHTSA zip files in the same format as the real ones, so
they run without the real data or any model download.
"""

import io
import zipfile

import pytest

from vibingvectors.embeddings import HashingEmbedder
from vibingvectors.nhtsa import chunk_recall, clean, load_recalls
from vibingvectors.rag import QueryAnalyzer, RAGPipeline
from vibingvectors.vectordb import VectorDB


def row(record_id, campno, make, model, year, comp, defect, cons, remedy, potaff="100", rcdate="20200115",
        dnd="No"):
    f = [""] * 29
    f[0], f[1], f[2], f[3], f[4], f[6] = str(record_id), campno, make, model, year, comp
    f[7], f[10], f[11], f[14], f[15] = "ACME", "V", potaff, "Acme Motors", rcdate
    f[19], f[20], f[21] = defect, cons, remedy
    f[22] = "OWNERS MAY ALSO CONTACT THE NATIONAL HIGHWAY TRAFFIC SAFETY ADMINISTRATION'S HOTLINE."
    f[27], f[28] = dnd, "No"
    return "\t".join(f)


def write_zip(path, name, lines):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, "\n".join(lines) + "\n")


@pytest.fixture
def data_dir(tmp_path):
    rows = [
        row(1, "20V001000", "HONDA", "CIVIC", "2016", "AIR BAGS:FRONTAL", "THE AIR BAG INFLATOR MAY RUPTURE.",
            "METAL FRAGMENTS MAY STRIKE OCCUPANTS.", "DEALERS WILL REPLACE THE INFLATOR."),
        row(2, "20V001000", "HONDA", "CIVIC", "2017", "AIR BAGS:FRONTAL", "THE AIR BAG INFLATOR MAY RUPTURE.",
            "METAL FRAGMENTS MAY STRIKE OCCUPANTS.", "DEALERS WILL REPLACE THE INFLATOR."),
        row(3, "20V001000", "ACURA", "ILX", "2016", "AIR BAGS:FRONTAL", "THE AIR BAG INFLATOR MAY RUPTURE.",
            "METAL FRAGMENTS MAY STRIKE OCCUPANTS.", "DEALERS WILL REPLACE THE INFLATOR."),
        row(4, "21V002000", "FORD", "F-150", "2019", "SERVICE BRAKES", "BRAKE FLUID MAY LEAK FROM THE MASTER CYLINDER.",
            "REDUCED BRAKING INCREASES CRASH RISK.", "DEALERS WILL REPLACE THE MASTER CYLINDER.", rcdate="20210301",
            dnd="Yes"),
        row(5, "22V003000", "TOYOTA", "CAMRY", "2020", "SEAT BELTS", "THE SEAT BELT BUCKLE MAY NOT LATCH.",
            "AN UNLATCHED BELT INCREASES INJURY RISK.", "DEALERS WILL REPLACE THE BUCKLE.", rcdate="20220601"),
    ]
    write_zip(tmp_path / "FLAT_RCL_POST_2010.zip", "FLAT_RCL_POST_2010.txt", rows)
    write_zip(tmp_path / "FLAT_RCL_Qrtly_Rpts.zip", "q.txt", [
        "ACME\t20V001000\t\tAIR BAG\t20200201\t\t1\t2020-1\t1000\t100\t0\t0\t20200401",
        "ACME\t20V001000\t\tAIR BAG\t20200201\t\t2\t2020-2\t1000\t400\t0\t0\t20200701",
    ])
    with zipfile.ZipFile(tmp_path / "RCL_FROM_2020_2024.zip", "w") as z:
        z.writestr("x.csv", '"NHTSA ID","DOCUMENT NAME","MAKE","MODEL","MODEL YEAR","SUMMARY"\n'
                            '"20V001","RCONL-20V001-1.pdf","HONDA","CIVIC","2016","Owner letter."\n')
    return tmp_path


def test_grouping_and_joins(data_dir):
    recalls = load_recalls(data_dir)
    assert len(recalls) == 3                              # 5 rows → 3 campaigns
    r = next(r for r in recalls if r.campno == "20V001000")
    assert r.vehicles == {"HONDA": {"CIVIC": [2016, 2017]}, "ACURA": {"ILX": [2016]}}
    assert r.years == [2016, 2017] and r.makes == ["ACURA", "HONDA"]
    assert r.completion_rate == 0.4                       # latest quarterly report wins
    assert r.documents == ["RCONL-20V001-1.pdf: Owner letter."]
    assert "NATIONAL HIGHWAY" not in r.notes               # boilerplate stripped
    assert next(r for r in recalls if r.campno == "21V002000").do_not_drive


def test_chunks_have_headers_and_metadata(data_dir):
    r = next(r for r in load_recalls(data_dir) if r.campno == "20V001000")
    chunks = chunk_recall(r)
    assert [c["metadata"]["chunk_type"] for c in chunks] == ["problem", "remedy"]
    for c in chunks:
        assert c["text"].startswith("Recall 20V001000") and "HONDA: CIVIC 2016–2017" in c["text"]
        assert c["metadata"]["years"] == [2016, 2017]


def test_long_text_is_windowed(data_dir):
    r = load_recalls(data_dir)[0]
    r.defect = " ".join(f"word{i}" for i in range(400))
    parts = [c for c in chunk_recall(r, max_words=100, overlap=20) if c["metadata"]["chunk_type"] == "problem"]
    assert len(parts) >= 4 and parts[0]["id"].endswith(":problem:0")


def test_clean():
    assert clean("A  <A HREF=X>link</A> B.") == "A B"


@pytest.fixture
def pipeline(data_dir, tmp_path):
    emb = HashingEmbedder()
    chunks = [c for r in load_recalls(data_dir) for c in chunk_recall(r)]
    col = VectorDB(tmp_path / "db").create_collection("recalls", emb.dim, indexes={"hnsw": {"M": 4}})
    col.upsert([c["id"] for c in chunks], emb.embed([c["text"] for c in chunks]),
               [c["text"] for c in chunks], [c["metadata"] for c in chunks])
    return RAGPipeline(col, emb)


def test_query_analyzer(pipeline):
    a = pipeline.retriever.analyzer.analyze("are there recalls on my 2019 Ford F-150?")
    assert a == {"years": [2019], "makes": ["FORD"], "models": ["FORD F-150"]}
    f = QueryAnalyzer.to_filter(a)
    assert f["$and"][0] == {"makes": {"$contains": "FORD"}}


def test_rag_offline_end_to_end(pipeline):
    r = pipeline.ask("2019 Ford brake fluid leak", k=2, llm="offline")
    assert r["hits"][0]["metadata"]["campno"] == "21V002000"
    assert "[1]" in r["prompt"]["user"] and "DO NOT DRIVE" in r["prompt"]["user"]
    assert r["model"].startswith("offline")
    assert set(r["timings"]) >= {"embed_ms", "search_ms", "generate_ms"}


def test_filter_relaxation(pipeline):
    r = pipeline.ask("1999 Honda airbag", k=2, llm="offline")   # no 1999 Hondas → relax to make only
    assert r["relaxed"] and r["filter_label"] == "make"
    assert r["hits"][0]["metadata"]["campno"] == "20V001000"

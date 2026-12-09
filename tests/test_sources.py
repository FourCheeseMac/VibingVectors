"""Tests for the extra NHTSA sources and federated retrieval.

Tiny fake files in each real format (tab-separated flat files inside zips, and
CSVs), so no NHTSA download is needed. Embeddings use the hashing embedder.
"""

import csv
import zipfile

import pytest

from vibingvectors.embeddings import HashingEmbedder
from vibingvectors.ingest import ingest
from vibingvectors.rag import RAGPipeline, build_prompt
from vibingvectors.sources import SOURCES, available, chunk_complaint, load_complaints
from vibingvectors.vectordb import VectorDB


def _zip(path, name, rows):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, "".join("\t".join(r) + "\n" for r in rows))


def _cmpl(odino, make, model, year, comp, ldate, text, crash="N", injured="0", vin="1HGCM82633A"):
    r = [""] * 51
    r[0], r[1], r[2], r[3], r[4], r[5] = odino + "0", odino, f"{make} Inc", make, model, year
    r[6], r[8], r[9], r[10], r[11] = crash, "N", injured, "0", comp
    r[12], r[13], r[14], r[16], r[19], r[20], r[45] = "SPRINGFIELD", "IL", vin, ldate, text, "IVOQ", "V"
    r[50] = "Jane Q Public"       # operator name: must never reach the database
    return r


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    _zip(d / "FLAT_CMPL.zip", "FLAT_CMPL.txt", [
        _cmpl("11000001", "ZORBA", "GLIDER", "2021", "AIR BAGS", "20240105",
              "THE AIR BAG DID NOT DEPLOY WHEN I HIT THE DEER. *JB", crash="Y", injured="1"),
        _cmpl("11000001", "ZORBA", "GLIDER", "2021", "SEAT BELTS", "20240105",
              "THE AIR BAG DID NOT DEPLOY WHEN I HIT THE DEER. *JB", crash="Y", injured="1"),
        _cmpl("11000002", "QUILL", "MAPLE", "2019", "SERVICE BRAKES", "20240310",
              "BRAKE PEDAL WENT TO THE FLOOR AND THE CAR TOOK LONGER TO STOP."),
        _cmpl("10000003", "QUILL", "MAPLE", "2010", "ENGINE", "20150101", "OLD COMPLAINT ABOUT THE ENGINE."),
    ])
    inv = ["PE24001", "ZORBA", "GLIDER", "2021", "AIR BAGS", "Zorba Inc", "20240201", "", "24V100000",
           "Air bag non-deployment", "THE OFFICE OF DEFECTS INVESTIGATION RECEIVED REPORTS OF FRONTAL AIR BAGS "
           "THAT DID NOT DEPLOY IN FRONTAL CRASHES."]
    _zip(d / "FLAT_INV.zip", "FLAT_INV.txt", [inv, [*inv[:3], "2022", *inv[4:]]])
    tsb = ["10200001", "", "20230601", "SB-23-001", "20230515", "", "Service Bulletin/Repair Instructions",
           "QUILL", "MAPLE", "2019", "SERVICE BRAKES,SUSPENSION", "Brakes", "Hydraulics",
           "Soft brake pedal: bleed the brake system and replace the master cylinder seal."]
    _zip(d / "TSBS_RECEIVED_2020-2024.zip", "TSBS.txt",
         [tsb, [*tsb[:9], "2020", *tsb[10:]], ["10200002", "", "20290101", "X", "29130401", "", "Other", "ZORBA",
                                                "GLIDER", "2021", "ELECTRICAL SYSTEM", "", "", "Typo'd date bulletin."]])
    with open(d / "Safercar_data.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["MAKE", "MODEL", "MODEL_YR", "BODY_STYLE", "VEHICLE_CLASS",
                                           "OVERALL_STARS", "OVERALL_FRNT_STARS", "FRNT_DRIV_STARS",
                                           "ROLLOVER_STARS", "ROLLOVER_POSSIBILITY", "BACKUP_CAMERA"])
        w.writeheader()
        w.writerow({"MAKE": "ZORBA", "MODEL": "GLIDER", "MODEL_YR": "2021", "BODY_STYLE": "4 DR",
                    "VEHICLE_CLASS": "Passenger Car", "OVERALL_STARS": "5", "OVERALL_FRNT_STARS": "4",
                    "FRNT_DRIV_STARS": "4", "ROLLOVER_STARS": "4", "ROLLOVER_POSSIBILITY": "0.12",
                    "BACKUP_CAMERA": "Standard"})
    return d


def test_complaints_grouped_filtered_and_private(data):
    recs = load_complaints(data, since=2024)
    assert [r["odino"] for r in recs] == ["11000001", "11000002"]          # 2015 one dropped by `since`
    r = recs[0]
    assert r["components"] == ["AIR BAGS", "SEAT BELTS"]                   # two rows → one complaint
    (c,) = chunk_complaint(r)
    assert c["text"].endswith("HIT THE DEER.")                             # analyst initials stripped
    assert "CRASH" in c["text"] and "1 injured" in c["text"]
    blob = str(c)
    for private in ("1HGCM82633A", "SPRINGFIELD", "Jane"):                  # VIN, city, operator name
        assert private not in blob
    assert c["metadata"]["source"] == "complaints" and c["metadata"]["makes"] == ["ZORBA"]


def test_investigation_bulletin_rating_parsing(data):
    (inv,) = SOURCES["investigations"].load(data)
    assert inv["type"] == "Preliminary Evaluation" and inv["closed"] is None
    (c,) = SOURCES["investigations"].chunk(inv)
    assert "STILL OPEN" in c["text"] and "Led to recall 24V100000" in c["text"]
    assert c["metadata"]["years"] == [2021, 2022] and c["metadata"]["recall_campno"] == "24V100000"

    bul = SOURCES["bulletins"].load(data)
    good = next(b for b in bul if b["nhtsa_id"] == "10200001")
    assert good["components"] == ["SERVICE BRAKES", "SUSPENSION"]
    assert good["vehicles"].years == [2019, 2020]
    typo = next(b for b in bul if b["nhtsa_id"] == "10200002")
    assert typo["issued"] is None          # 2913 and 2029 are impossible dates → treated as unknown

    (rt,) = SOURCES["ratings"].load(data)
    (c,) = SOURCES["ratings"].chunk(rt)
    assert "overall 5 of 5 stars" in c["text"] and "12.0% rollover risk" in c["text"]
    assert "backup camera (standard)" in c["text"]
    assert c["metadata"]["stars_overall"] == 5 and c["metadata"]["models"] == ["ZORBA GLIDER"]


def test_available(data):
    assert available(data, "complaints") and available(data, "ratings")
    assert not available(data, "recalls")


@pytest.fixture(scope="module")
def db(data, tmp_path_factory):
    root = tmp_path_factory.mktemp("db")
    out = ingest(db_path=root, data_dir=data, sources=["all"], embedder_name="hashing", log=lambda *_: None)
    assert set(out) == {"complaints", "investigations", "bulletins", "ratings"}   # recalls files absent
    return VectorDB(root)


def test_ingest_one_collection_per_source(db):
    cols = {n: db.get_collection(n) for n in db.list_collections()}
    assert set(cols) == {"complaints", "investigations", "bulletins", "ratings"}
    assert "ivf" in cols["complaints"].indexes and "hnsw" in cols["investigations"].indexes
    assert cols["complaints"].indexes["ivf"].trained         # trained at the end of ingest
    assert cols["complaints"].store.live_count == 2          # default window: complaints since 2024


def test_federated_retrieval_and_prompt(db):
    cols = {n: db.get_collection(n) for n in db.list_collections()}
    rag = RAGPipeline(cols, HashingEmbedder())
    prep = rag.prepare("ZORBA GLIDER air bag did not deploy in a crash", k=4, llm="offline")
    srcs = {h["source"] for h in prep["hits"]}
    assert {"complaints", "investigations"} <= srcs           # balanced mix pulls from several sources
    assert prep["filter"] == {"makes": {"$contains": "ZORBA"}} or "ZORBA" in str(prep["filter"])
    assert {p["source"] for p in prep["per_source"]} == set(cols)
    _, user = build_prompt("q", prep["hits"])
    assert "COMPLAINT (owner complaint 11000001" in user and "INVESTIGATION (NHTSA investigation PE24001" in user

    only = rag.prepare("soft brake pedal", k=3, sources=["bulletins"])
    assert {h["source"] for h in only["hits"]} == {"bulletins"}

    sim = rag.retriever.retrieve("brake pedal went to the floor", k=3, mix="similarity", auto_filter=False)
    s = [h["similarity"] for h in sim["hits"]]
    assert s == sorted(s, reverse=True)                       # similarity mix = global cosine order


def test_fix_mojibake():
    from vibingvectors.sources import fix_mojibake
    assert fix_mojibake("OWNERâ€™S") == "OWNER’S"                    # ’ that was saved twice
    assert fix_mojibake("â€œhiâ€\x9d") == "“hi”"       # 0x9D has no cp1252 char
    for ok in ("plain text", "naïve été", "10 °F", "a â b"):    # correct text is left alone
        assert fix_mojibake(ok) == ok


def test_placeholder_complaints_dropped():
    from vibingvectors.sources import _clean_complaint
    for junk in ("SEE ATTACHED DOCUMENT FOR COMPLAINT", "Please see attachment:", "UNKNOWN", "N/A"):
        assert _clean_complaint(junk) == ""
    assert _clean_complaint("ENGINE FAILURE") == "ENGINE FAILURE"
    assert _clean_complaint("See attached photos. The brakes failed.").startswith("See attached photos")

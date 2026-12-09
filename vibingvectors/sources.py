"""The other NHTSA datasets: complaints, investigations, manufacturer bulletins, crash-test ratings.

Recalls (nhtsa.py) are only one part of the picture. NHTSA publishes
four more datasets, and each one answers a different kind of question:

    source          what it is                                   good for
    ─────────────   ──────────────────────────────────────────   ─────────────────────────────────────
    recalls         official defect campaigns (Part 573)         "is there a recall for…", remedies
    complaints      owners' own reports (unverified!)            "is anyone else seeing this?"
    investigations  NHTSA's defect probes (PE/EA/RQ/DP…)         "is the government looking at it?"
    bulletins       manufacturer communications: service         known problems that never became a
                    bulletins, warranty extensions, OTA updates  recall, and the dealer fix
    ratings         NCAP crash-test stars + safety equipment     "how safe is a 2021 RAV4 in a crash?"

Each source gets its OWN collection in the vector DB. Reasons:
  * the indexes can differ: about 200k complaints get IVF (cheap to build, and
    each insert costs a single centroid lookup), while 5k investigations get HNSW
  * you can rebuild one source without touching the others
  * at query time you choose which sources to search, and the retriever
    merges the results (see rag.py → "federated retrieval")

Every source's flat file has a different layout, but the pattern is always
the one from nhtsa.py: rows → group into one record per real-world thing →
chunk with a context header → (id, text, metadata). The metadata keys that
filters and the UI rely on are the SAME across sources (makes, models, years,
year_min/max, component, report_date/report_year, manufacturer, source, doc_id),
so one filter like {"makes": {"$contains": "HONDA"}} works everywhere.

Formats (field lists from NHTSA's CMPL.txt, INV.txt and TSBS.txt):
  * FLAT_CMPL.zip       tab-separated, no header, 51 fields, one row per complaint × component
  * FLAT_INV.zip        tab-separated, no header, 11 fields, one row per investigation × vehicle
  * TSBS_RECEIVED_*.zip tab-separated, no header, 14 fields, one row per bulletin × vehicle × component
  * MFR_COMMS_RECEIVED_*.zip  CSV with a header: a 5-column "lite" copy of the same
                        bulletins. Used only if the TSBS files are missing.
  * Safercar_data.csv   CSV with a header, one row per tested vehicle variant, ~140 columns
"""

from __future__ import annotations

import csv
import datetime
import io
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .nhtsa import _date, _lines_from_zip, _windows, clean

Progress = Callable[[str], None] | None


# ---------------------------------------------------------------------------- shared helpers
def _ds(d: int | None) -> str:
    return f"{d // 10000}-{d // 100 % 100:02d}-{d % 100:02d}" if d else "unknown date"


_MOJIBAKE = re.compile("[ÂÃâ][\u0080-¿ŒœŠšŸŽžƒ"
                       "ˆ˜–—‘-„†-•…‰‹›€™]{1,2}")


def fix_mojibake(text: str) -> str:
    """Repair double-encoded text: 'OWNERâ€™S' → 'OWNER’S'.

    Some bulletin summaries were saved as UTF-8, read back as Windows-1252 and
    saved again, so one ’ became three characters. Each suspicious run is
    re-encoded as Windows-1252 and decoded as UTF-8; runs that don't decode
    cleanly are left alone.
    """
    def undo(m: re.Match) -> str:
        try:
            # cp1252 leaves 0x81, 0x8D, 0x8F, 0x90, 0x9D undefined; those bytes survive as U+0081… as-is
            raw = b"".join(bytes([ord(ch)]) if 0x80 <= ord(ch) <= 0x9F else ch.encode("cp1252")
                           for ch in m.group(0))
            return raw.decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return m.group(0)
    return _MOJIBAKE.sub(undo, text) if text else text


def _pdate(s: str) -> int | None:
    """YYYYMMDD → int, or None if missing or impossible. The files contain typos like 29130401."""
    d = _date(s)
    return d if d and 1950 <= d // 10000 <= _MAX_YEAR else None


_MAX_YEAR = datetime.date.today().year + 1


def _int(s: str) -> int:
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return 0


class Vehicles:
    """make → model → {years}, plus the 'HONDA: ACCORD 2001–2007; ACURA: TL 2003' summary."""

    def __init__(self):
        self.v: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))

    def add(self, make: str, model: str, year: str) -> None:
        make, model, year = make.strip().upper(), model.strip().upper(), year.strip()
        if not make:
            return
        ys = self.v[make][model or "(unspecified)"]
        if year.isdigit() and year != "9999":
            ys.add(int(year))

    @property
    def makes(self) -> list[str]:
        return sorted(self.v)

    @property
    def models(self) -> list[str]:
        return sorted({f"{mk} {md}" for mk, ms in self.v.items() for md in ms})[:200]

    @property
    def years(self) -> list[int]:
        return sorted({y for ms in self.v.values() for ys in ms.values() for y in ys})

    def summary(self, max_chars: int = 220) -> str:
        parts = []
        for mk in self.makes:
            ms = []
            for md, ys in sorted(self.v[mk].items()):
                ys = sorted(ys)
                ms.append(md + ("" if not ys else f" {ys[0]}" if ys[0] == ys[-1] else f" {ys[0]}–{ys[-1]}"))
            parts.append(f"{mk}: {', '.join(ms)}")
        s = "; ".join(parts)
        if len(s) > max_chars:
            s = s[:max_chars].rsplit(",", 1)[0] + f" … ({sum(len(m) for m in self.v.values())} models)"
        return s or "unspecified vehicle"

    def meta(self) -> dict[str, Any]:
        ys = self.years
        return {"makes": self.makes, "models": self.models, "years": ys,
                "year_min": ys[0] if ys else None, "year_max": ys[-1] if ys else None}


def _chunks(source: str, doc_id: str, header: str, sections: list[tuple[str, str]], meta: dict,
            max_words: int = 120, overlap: int = 25) -> list[dict[str, Any]]:
    """Header + body windows → chunk dicts (same shape nhtsa.chunk_recall produces)."""
    out = []
    for kind, body in sections:
        if not body:
            continue
        parts = _windows(body, max_words, overlap) if max_words else [body]
        for i, part in enumerate(parts):
            cid = f"{doc_id}:{kind}" + (f":{i}" if len(parts) > 1 else "")
            out.append({"id": cid, "text": f"{header}\n{part}",
                        "metadata": {**meta, "source": source, "doc_id": doc_id, "chunk_type": kind,
                                     "part": i, "parts": len(parts)}})
    return out


# ============================================================================ complaints
# 0-based positions in FLAT_CMPL.txt (CMPL.txt numbers them from 1)
CMPL = {n: i for i, n in enumerate(
    "CMPLID ODINO MFR_NAME MAKETXT MODELTXT YEARTXT CRASH FAILDATE FIRE INJURED DEATHS COMPDESC CITY STATE VIN "
    "DATEA LDATE MILES OCCURENCES CDESCR CMPL_TYPE POLICE_RPT_YN PURCH_DT ORIG_OWNER_YN ANTI_BRAKES_YN "
    "CRUISE_CONT_YN NUM_CYLS DRIVE_TRAIN FUEL_SYS FUEL_TYPE TRANS_TYPE VEH_SPEED DOT TIRE_SIZE LOC_OF_TIRE "
    "TIRE_FAIL_TYPE ORIG_EQUIP_YN MANUF_DT SEAT_TYPE RESTRAINT_TYPE DEALER_NAME DEALER_TEL DEALER_CITY "
    "DEALER_STATE DEALER_ZIP PROD_TYPE REPAIRED_YN MEDICAL_ATTN VEHICLES_TOWED_YN STATE_OF_INCIDENT "
    "VEHICLE_OPERATOR".split())}

# Privacy: the file also carries VINs, cities, dealer contacts and (since 2026) the vehicle
# operator's NAME. None of that helps answer safety questions, so it is never read into
# the database. Same rule for any RAG system: index what you need, not what you have.
CMPL_PRIVATE = {"VIN", "CITY", "DEALER_NAME", "DEALER_TEL", "DEALER_CITY", "DEALER_ZIP", "VEHICLE_OPERATOR"}

PRODUCT_TYPES = {"V": "vehicle", "T": "tire", "E": "equipment", "C": "child restraint"}


def load_complaints(data_dir: Path, since: int | None = None, limit: int | None = None,
                    progress: Progress = None) -> list[dict[str, Any]]:
    """FLAT_CMPL.zip → one record per complaint (ODINO), keeping only those received in/after `since`.

    One complaint about brakes AND steering appears as two rows with the same
    ODINO, so rows are grouped. The year filter is applied while streaming, so
    the 1.6 GB file is never held in memory at once.
    """
    path = data_dir / "FLAT_CMPL.zip"
    recs: dict[str, dict[str, Any]] = {}
    veh: dict[str, Vehicles] = {}
    rows = kept = 0
    for line in _lines_from_zip(path):
        c = line.split("\t")
        rows += 1
        if progress and rows % 250_000 == 0:
            progress(f"   read {rows:,} complaint rows → {len(recs):,} complaints kept")
        if len(c) < 21:
            continue
        received = _pdate(c[CMPL["LDATE"]])
        if since and (received or 0) // 10000 < since:
            continue
        odino = c[CMPL["ODINO"]].strip()
        r = recs.get(odino)
        if r is None:
            kept += 1
            r = recs[odino] = {
                "odino": odino, "manufacturer": c[CMPL["MFR_NAME"]].strip(),
                "received": received, "incident": _pdate(c[CMPL["FAILDATE"]]),
                "crash": c[CMPL["CRASH"]] == "Y", "fire": c[CMPL["FIRE"]] == "Y",
                "injured": _int(c[CMPL["INJURED"]]), "deaths": _int(c[CMPL["DEATHS"]]),
                "miles": _int(c[CMPL["MILES"]]), "speed": _int(c[CMPL["VEH_SPEED"]]),
                "state": c[CMPL["STATE"]].strip(), "complaint_type": c[CMPL["CMPL_TYPE"]].strip(),
                "product_type": c[CMPL["PROD_TYPE"]].strip() if len(c) > CMPL["PROD_TYPE"] else "",
                "police_report": c[CMPL["POLICE_RPT_YN"]] == "Y",
                "medical": len(c) > CMPL["MEDICAL_ATTN"] and c[CMPL["MEDICAL_ATTN"]] == "Y",
                "towed": len(c) > CMPL["VEHICLES_TOWED_YN"] and c[CMPL["VEHICLES_TOWED_YN"]] == "Y",
                "description": _clean_complaint(fix_mojibake(c[CMPL["CDESCR"]])), "components": [],
            }
            veh[odino] = Vehicles()
        comp = c[CMPL["COMPDESC"]].strip()
        if comp and comp not in r["components"]:
            r["components"].append(comp)
        veh[odino].add(c[CMPL["MAKETXT"]], c[CMPL["MODELTXT"]], c[CMPL["YEARTXT"]])
    out = []
    for odino, r in recs.items():
        if not r["description"]:
            continue
        r["vehicles"] = veh[odino]
        out.append(r)
    out.sort(key=lambda r: (r["received"] or 0, r["odino"]))
    if limit:
        out = out[-limit:]
    if progress:
        progress(f"   {rows:,} rows → {len(out):,} complaints" + (f" received {since} or later" if since else ""))
    return out


# ~1% of complaints carry no text at all, just a pointer to a PDF we don't have.
# Indexed, they match any question about their make ("See attached document" + a TESLA
# header), so they're dropped: a chunk with nothing to say only takes up a slot.
_PLACEHOLDER = re.compile(r"^((please\s+)?(see|refer\s+to|view)\s+(the\s+)?attach\w*(\s+\w+){0,3}|unknown|n/?a|none|test)[\s:.]*$",
                          re.I)


def _clean_complaint(text: str) -> str:
    text = clean(text)
    text = re.sub(r"\s+\*[A-Z]{1,4}(\s+\*[A-Z]{1,4})*$|\s+TT$", "", text).strip()   # analyst initials
    return "" if _PLACEHOLDER.match(text) else text


def chunk_complaint(r: dict[str, Any]) -> list[dict[str, Any]]:
    """ONE chunk per complaint, not windows.

    A complaint is one short story (median 67 words). The whole text is stored,
    but MiniLM reads only the first 256 word-pieces (~180 words), so the
    vector reflects the opening of very long complaints. That is usually where
    the owner says what happened.
    """
    v: Vehicles = r["vehicles"]
    facts = [x for x in [
        "CRASH" if r["crash"] else "", "FIRE" if r["fire"] else "",
        f"{r['injured']} injured" if r["injured"] else "", f"{r['deaths']} killed" if r["deaths"] else "",
        f"{r['miles']:,} miles" if r["miles"] else "", f"{r['speed']} mph" if r["speed"] else ""] if x]
    comps = "; ".join(r["components"][:4]) or "UNSPECIFIED"
    header = (f"Owner complaint {r['odino']} to NHTSA (received {_ds(r['received'])}). {v.summary()}. "
              f"Component: {comps}." + (f" [{', '.join(facts)}]" if facts else ""))
    meta = {**v.meta(), "component": r["components"][0] if r["components"] else "UNSPECIFIED",
            "components": r["components"], "manufacturer": r["manufacturer"],
            "report_date": r["received"], "report_year": (r["received"] or 0) // 10000 or None,
            "incident_date": r["incident"], "crash": r["crash"], "fire": r["fire"], "injured": r["injured"],
            "deaths": r["deaths"], "miles": r["miles"] or None, "state": r["state"],
            "complaint_type": r["complaint_type"], "product_type": r["product_type"],
            "medical": r["medical"], "towed": r["towed"]}
    return _chunks("complaints", r["odino"], header, [("complaint", r["description"])], meta, max_words=0)


# ============================================================================ investigations
INV = {n: i for i, n in enumerate(
    "ACTION MAKE MODEL YEAR COMPNAME MFR_NAME ODATE CDATE CAMPNO SUBJECT SUMMARY".split())}

# The action number's prefix says what kind of investigation it is
INV_TYPES = {
    "PE": "Preliminary Evaluation", "EA": "Engineering Analysis", "RQ": "Recall Query",
    "DP": "Defect Petition", "AQ": "Audit Query", "RP": "Recall Petition", "IR": "Information Request",
    "CR": "Consumer Report", "EQ": "Equipment Query", "SQ": "Special Query",
}


def load_investigations(data_dir: Path, since: int | None = None, limit: int | None = None,
                        progress: Progress = None) -> list[dict[str, Any]]:
    path = data_dir / "FLAT_INV.zip"
    recs: dict[str, dict[str, Any]] = {}
    rows = 0
    for line in _lines_from_zip(path):
        c = line.split("\t")
        rows += 1
        if len(c) < 10:
            continue
        action = c[INV["ACTION"]].strip()
        r = recs.get(action)
        if r is None:
            r = recs[action] = {
                "action": action, "type": INV_TYPES.get(action[:2], action[:2]),
                "manufacturer": c[INV["MFR_NAME"]].strip(), "opened": _pdate(c[INV["ODATE"]]),
                "closed": _pdate(c[INV["CDATE"]]), "recall": c[INV["CAMPNO"]].strip(),
                "subject": clean(c[INV["SUBJECT"]]),
                "summary": clean(c[INV["SUMMARY"]]) if len(c) > INV["SUMMARY"] else "",
                "components": [], "vehicles": Vehicles(),
            }
        for comp in c[INV["COMPNAME"]].split(","):
            comp = comp.strip()
            if comp and comp not in r["components"]:
                r["components"].append(comp)
        r["vehicles"].add(c[INV["MAKE"]], c[INV["MODEL"]], c[INV["YEAR"]])
    out = sorted(recs.values(), key=lambda r: (r["opened"] or 0, r["action"]))
    if since:
        out = [r for r in out if (r["opened"] or 0) // 10000 >= since]
    if limit:
        out = out[-limit:]
    if progress:
        progress(f"   {rows:,} rows → {len(out):,} investigations")
    return out


def chunk_investigation(r: dict[str, Any]) -> list[dict[str, Any]]:
    v: Vehicles = r["vehicles"]
    status = f"closed {_ds(r['closed'])}" if r["closed"] else "STILL OPEN"
    comps = "; ".join(r["components"][:3]) or "UNSPECIFIED"
    header = (f"NHTSA investigation {r['action']} ({r['type']}, opened {_ds(r['opened'])}, {status}). "
              f"{v.summary()}. Component: {comps}."
              + (f" Led to recall {r['recall']}." if r["recall"] else ""))
    meta = {**v.meta(), "component": r["components"][0] if r["components"] else "UNSPECIFIED",
            "components": r["components"], "manufacturer": r["manufacturer"],
            "report_date": r["opened"], "report_year": (r["opened"] or 0) // 10000 or None,
            "closed_date": r["closed"], "open": not r["closed"], "investigation_type": r["type"],
            "recall_campno": r["recall"] or None, "subject": r["subject"]}
    body = f"Subject: {r['subject']}. {r['summary']}".strip() if r["subject"] else r["summary"]
    return _chunks("investigations", r["action"], header, [("summary", body)], meta)


# ============================================================================ bulletins (manufacturer communications)
TSB = {n: i for i, n in enumerate(
    "NHTSA_ID REPLACED DATE_ADDED DOC_ID MFR_DATE CAMPAIGN COMM_TYPE MAKE MODEL YEAR COMPONENTS "
    "MFR_SYSTEM MFR_SUBSYSTEM SUMMARY".split())}


def load_bulletins(data_dir: Path, since: int | None = None, limit: int | None = None,
                   progress: Progress = None) -> list[dict[str, Any]]:
    """TSBS_RECEIVED_*.zip (6.4M rows!) → one record per communication (NHTSA ID).

    One bulletin that covers 40 vehicles × 3 components is 120 rows that repeat
    the same summary: the same "group before you embed" lesson as recalls,
    at a much bigger ratio (about 24 rows per bulletin).
    `since` filters on the year the manufacturer issued it.
    """
    files = sorted(data_dir.glob("TSBS_RECEIVED_*.zip"))
    if not files:
        return _load_bulletins_csv(data_dir, since, limit, progress)
    recs: dict[str, dict[str, Any]] = {}
    rows = 0
    for path in files:
        for line in _lines_from_zip(path):
            c = line.split("\t")
            rows += 1
            if progress and rows % 1_000_000 == 0:
                progress(f"   read {rows:,} bulletin rows → {len(recs):,} bulletins kept")
            if len(c) < 14:
                continue
            issued = _pdate(c[TSB["MFR_DATE"]]) or _pdate(c[TSB["DATE_ADDED"]])
            if since and (issued or 0) // 10000 < since:
                continue
            nid = c[TSB["NHTSA_ID"]].strip()
            r = recs.get(nid)
            if r is None:
                r = recs[nid] = {
                    "nhtsa_id": nid, "doc_id": c[TSB["DOC_ID"]].strip(), "issued": issued,
                    "added": _pdate(c[TSB["DATE_ADDED"]]), "campaign": c[TSB["CAMPAIGN"]].strip(),
                    "comm_type": re.sub(r"\s*/\s*", " / ", c[TSB["COMM_TYPE"]].strip()) or "Other",
                    "summary": clean(fix_mojibake(c[TSB["SUMMARY"]])), "components": [], "systems": [],
                    "vehicles": Vehicles(),
                }
            for comp in c[TSB["COMPONENTS"]].split(","):
                comp = comp.strip()
                if comp and comp not in r["components"]:
                    r["components"].append(comp)
            sysname = " / ".join(x.strip() for x in (c[TSB["MFR_SYSTEM"]], c[TSB["MFR_SUBSYSTEM"]]) if x.strip())
            if sysname and sysname not in r["systems"] and len(r["systems"]) < 6:
                r["systems"].append(sysname)
            r["vehicles"].add(c[TSB["MAKE"]], c[TSB["MODEL"]], c[TSB["YEAR"]])
    return _finish_bulletins(recs, rows, since, limit, progress)


def _load_bulletins_csv(data_dir: Path, since, limit, progress) -> list[dict[str, Any]]:
    """Fallback: MFR_COMMS_RECEIVED_*.csv. Fewer fields (no dates, no component), same bulletins."""
    recs: dict[str, dict[str, Any]] = {}
    rows = 0
    for path in sorted(data_dir.glob("MFR_COMMS_RECEIVED_*.zip")):
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
            for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")):
                rows += 1
                nid = (row.get("TSB/Document ID") or "").strip()
                if not nid:
                    continue
                r = recs.setdefault(nid, {"nhtsa_id": nid, "doc_id": "", "issued": None, "added": None,
                                          "campaign": "", "comm_type": "Manufacturer communication",
                                          "summary": clean(fix_mojibake(row.get("Concise Summary", ""))), "components": [],
                                          "systems": [], "vehicles": Vehicles()})
                for y in (row.get("Model Year") or "").split(","):
                    r["vehicles"].add(row.get("Make", ""), row.get("Model", ""), y)
    return _finish_bulletins(recs, rows, None, limit, progress)


def _finish_bulletins(recs, rows, since, limit, progress) -> list[dict[str, Any]]:
    out = [r for r in recs.values() if r["summary"]]
    out.sort(key=lambda r: (r["issued"] or 0, r["nhtsa_id"]))
    if limit:
        out = out[-limit:]
    if progress:
        progress(f"   {rows:,} rows → {len(out):,} manufacturer communications"
                 + (f" issued {since} or later" if since else ""))
    return out


def chunk_bulletin(r: dict[str, Any]) -> list[dict[str, Any]]:
    """Summaries are short (median ~60 words), so usually one chunk; long ones get windows."""
    v: Vehicles = r["vehicles"]
    comps = "; ".join(r["components"][:3]) or "UNSPECIFIED"
    header = (f"Manufacturer communication {r['nhtsa_id']}: {r['comm_type']}"
              + (f" {r['doc_id']}" if r["doc_id"] else "") + f" (issued {_ds(r['issued'])}). "
              f"{v.summary()}. Component: {comps}.")
    meta = {**v.meta(), "component": r["components"][0] if r["components"] else "UNSPECIFIED",
            "components": r["components"], "manufacturer": v.makes[0] if v.makes else "",
            "report_date": r["issued"], "report_year": (r["issued"] or 0) // 10000 or None,
            "comm_type": r["comm_type"], "bulletin_no": r["doc_id"], "campaign": r["campaign"] or None,
            "mfr_systems": r["systems"]}
    return _chunks("bulletins", r["nhtsa_id"], header, [("bulletin", r["summary"])], meta)


# ============================================================================ ratings (NCAP)
def load_ratings(data_dir: Path, since: int | None = None, limit: int | None = None,
                 progress: Progress = None) -> list[dict[str, Any]]:
    path = data_dir / "Safercar_data.csv"
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for i, row in enumerate(rows):
        y = _int(row.get("MODEL_YR"))
        if since and y < since:
            continue
        row = {k: (v or "").strip() for k, v in row.items()}
        row["_i"] = i
        out.append(row)
    out.sort(key=lambda r: (_int(r.get("MODEL_YR")), r.get("MAKE", ""), r.get("MODEL", "")))
    if limit:
        out = out[-limit:]
    if progress:
        progress(f"   {len(rows):,} rows → {len(out):,} rated vehicle variants")
    return out


_EQUIP = [  # (column, label): safety features, "Standard"/"Optional"/... in the data
    ("FRNT_COLLISION_WARNING", "forward collision warning"), ("CRASH_IMMINENT_BRAKE", "automatic emergency braking"),
    ("LANE_DEPARTURE_WARNING", "lane departure warning"), ("BLIND_SPOT_DETECTION", "blind spot detection"),
    ("BACKUP_CAMERA", "backup camera"), ("ADAPTIVE_CRUISE_CONTROL", "adaptive cruise control"),
    ("NHTSA_ESC", "electronic stability control"), ("HEAD_SAB", "head side airbags"),
    ("TORSO_SAB", "torso side airbags"), ("KNEE_BOLSTERS", "knee airbags"),
]
_STD = {"S": "standard", "STD": "standard", "STANDARD": "standard", "O": "optional", "OPTIONAL": "optional",
        "AVL": "optional", "A": "optional", "BOTH": "standard on some trims", "YES": "standard"}


def _stars(s: str) -> int | None:
    return int(s) if s.isdigit() and 1 <= int(s) <= 5 else None


def chunk_rating(r: dict[str, Any]) -> list[dict[str, Any]]:
    """A table row → a sentence ("verbalisation"), with the numbers also kept as metadata.

    Embedding models read text, not columns, so the row is written out the way a
    person would say it. The star ratings ALSO go into metadata, so an exact
    question ("only 5-star cars") becomes a filter instead of a fuzzy match.
    """
    make, model, year = r.get("MAKE", "").upper(), r.get("MODEL", "").upper(), _int(r.get("MODEL_YR"))
    variant = " ".join(x for x in [r.get("BODY_STYLE"), r.get("DRIVE_TRAIN")] if x)
    st = {k: _stars(r.get(c, "")) for k, c in [
        ("overall", "OVERALL_STARS"), ("frontal", "OVERALL_FRNT_STARS"), ("front_driver", "FRNT_DRIV_STARS"),
        ("front_passenger", "FRNT_PASS_STARS"), ("side", "OVERALL_SIDE_STARS"), ("side_pole", "SIDE_POLE_STARS"),
        ("rollover", "ROLLOVER_STARS")]}
    parts = []
    if st["overall"]:
        parts.append(f"overall {st['overall']} of 5 stars")
    if st["frontal"] or st["front_driver"]:
        sub = ", ".join(f"{n} {s}" for n, s in [("driver", st["front_driver"]), ("passenger", st["front_passenger"])] if s)
        parts.append(f"frontal crash {st['frontal'] or '?'} stars" + (f" ({sub})" if sub else ""))
    if st["side"]:
        parts.append(f"side crash {st['side']} stars")
    if st["side_pole"]:
        parts.append(f"side pole {st['side_pole']} stars")
    if st["rollover"]:
        risk = r.get("ROLLOVER_POSSIBILITY", "")
        parts.append(f"rollover {st['rollover']} stars"
                     + (f" ({float(risk) * 100 if float(risk) < 1 else float(risk):.1f}% rollover risk)"
                        if risk and _is_num(risk) and float(risk) > 0 else ""))
    equip = []
    for col, label in _EQUIP:
        v = _STD.get(r.get(col, "").upper())
        if v:
            equip.append(f"{label} ({v})")
    concerns = [r[c] for c in ("FRNT_SAFETY_CONCERN_DRIV", "FRNT_SAFETY_CONCERN_PASS", "SIDE_SAFETY_CONCERN_DRIV",
                               "SIDE_SAFETY_CONCERN_PASS", "POLE_SAFETY_CONCERN", "ROLL_SAFETY_CONCERN") if r.get(c)]
    vclass = r.get("VEHICLE_CLASS") or r.get("VEHICLE_TYPE") or "vehicle"
    title = f"{year} {make} {model}" + (f" {variant}" if variant else "")
    header = f"NCAP crash-test rating: {title} ({vclass.lower()})."
    body = ("NHTSA 5-Star Safety Ratings: " + ("; ".join(parts) if parts else "not rated (equipment data only)") + ". "
            + (f"Safety equipment: {', '.join(equip)}. " if equip else "")
            + (f"Safety concerns noted: {' '.join(dict.fromkeys(concerns))}" if concerns else ""))
    doc_id = f"NCAP-{year}-{re.sub(r'[^A-Z0-9]+', '-', make + ' ' + model).strip('-')}-{r['_i']}"
    meta = {"makes": [make], "models": [f"{make} {model}"], "years": [year] if year else [],
            "year_min": year or None, "year_max": year or None, "component": "CRASH TEST RATING",
            "components": ["CRASH TEST RATING"], "manufacturer": make, "report_date": None, "report_year": year or None,
            "vehicle_class": vclass, "body_style": r.get("BODY_STYLE"), "drive_train": r.get("DRIVE_TRAIN"),
            **{f"stars_{k}": v for k, v in st.items()}, "safety_concern": bool(concerns)}
    return _chunks("ratings", doc_id, header, [("rating", body.strip())], meta, max_words=0)


def _is_num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


# ============================================================================ registry
@dataclass(frozen=True)
class Source:
    name: str                  # collection name in the vector DB
    label: str                 # what the UI calls one item
    files: tuple[str, ...]     # any of these present → source available
    default_since: int | None  # keep the default ingest laptop-sized (see README); --all lifts it
    index: str                 # which ANN index the collection gets
    load: Callable[..., list]
    chunk: Callable[[dict], list]
    describe: str


SOURCES: dict[str, Source] = {s.name: s for s in [
    Source("complaints", "owner complaint", ("FLAT_CMPL.zip",), 2024, "ivf", load_complaints, chunk_complaint,
           "Owners' own reports to NHTSA. Unverified, but they show what people actually experience."),
    Source("investigations", "NHTSA investigation", ("FLAT_INV.zip",), None, "hnsw", load_investigations,
           chunk_investigation, "NHTSA's own defect investigations since 1972, some of which led to recalls."),
    Source("bulletins", "manufacturer communication", ("TSBS_RECEIVED_*.zip", "MFR_COMMS_RECEIVED_*.zip"), 2020,
           "ivf", load_bulletins, chunk_bulletin,
           "Service bulletins, warranty extensions and over-the-air updates manufacturers sent their dealers."),
    Source("ratings", "crash-test rating", ("Safercar_data.csv",), None, "hnsw", load_ratings, chunk_rating,
           "NCAP 5-Star crash-test ratings and safety equipment per vehicle variant."),
]}

# Recalls are the original collection (nhtsa.py); listed here so everything can iterate one registry.
ALL_SOURCES = ["recalls", *SOURCES]
SOURCE_LABELS = {"recalls": "recall", **{k: s.label for k, s in SOURCES.items()}}


def available(data_dir: Path, name: str) -> bool:
    if name == "recalls":
        return (data_dir / "FLAT_RCL_POST_2010.zip").exists()
    return any(any(data_dir.glob(pattern)) for pattern in SOURCES[name].files)

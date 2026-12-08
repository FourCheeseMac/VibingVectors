"""Loading NHTSA's recall files and turning them into chunks.

The raw "flat file" (see data/RCL.txt) has one row per
(campaign × make × model × model-year). One Takata airbag campaign can have
hundreds of rows that all repeat the same defect text. Embedding rows directly
would fill the database with near-identical vectors and every search would
return the same recall ten times. So the pipeline is:

    rows ──group by CAMPNO──▶ Recall (one per campaign, with all its vehicles)
         ──join──▶ quarterly remedy reports (completion rate), owner-letter documents
         ──chunk──▶ "problem" and "remedy" chunks, each with a context header
         ──▶ (id, text, metadata) ready to embed

Lesson that generalises to any RAG project: **most retrieval quality is decided
here, before any vector exists.** Garbage, duplicates or context-free chunks
in → bad answers out, no matter how good the index is.
"""

from __future__ import annotations

import csv
import io
import os
import re
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

# Column positions in FLAT_RCL_*.txt (from data/RCL.txt, 1-based there, 0-based here)
F = {name: i for i, name in enumerate(
    "RECORD_ID CAMPNO MAKETXT MODELTXT YEARTXT MFGCAMPNO COMPNAME MFGNAME BGMAN ENDMAN RCLTYPECD POTAFF "
    "ODATE INFLUENCED_BY MFGTXT RCDATE DATEA RPNO FMVSS DESC_DEFECT CONEQUENCE_DEFECT CORRECTIVE_ACTION "
    "NOTES RCL_CMPT_ID MFR_COMP_NAME MFR_COMP_DESC MFR_COMP_PTNO DO_NOT_DRIVE PARK_OUTSIDE".split())}

RECALL_TYPES = {"V": "vehicle", "E": "equipment", "T": "tire", "C": "child seat", "I": "other (I)", "X": "other (X)"}

FLAT_FILES = ["FLAT_RCL_PRE_2010.zip", "FLAT_RCL_POST_2010.zip"]


# ---------------------------------------------------------------------------- locating data
def find_data_dir(start: Path | None = None) -> Path:
    """$VV_DATA_DIR, else the nearest `data/` folder (walking up) that has the flat files.

    Walking up matters because git worktrees live in subfolders of the main checkout,
    and data/ is git-ignored (too big for git), so it only exists in the main checkout.
    """
    env = os.environ.get("VV_DATA_DIR")
    if env:
        return Path(env)
    here = (start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "data" / FLAT_FILES[1]).exists():
            return p / "data"
    raise FileNotFoundError("couldn't find data/FLAT_RCL_POST_2010.zip; set VV_DATA_DIR")


def _lines_from_zip(path: Path) -> Iterator[str]:
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        with z.open(name) as fh:
            for line in io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline=""):
                yield line.rstrip("\r\n")


# ---------------------------------------------------------------------------- text cleaning
_BOILERPLATE = [
    re.compile(r"OWNERS MAY ALSO CONTACT THE NATIONAL HIGHWAY TRAFFIC SAFETY ADMINISTRATION.*?$", re.I | re.S),
    re.compile(r"<A HREF=[^>]*>.*?</A>", re.I),
    re.compile(r"<[^>]+>"),
]


def clean(text: str) -> str:
    text = text or ""
    for rx in _BOILERPLATE:
        text = rx.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    return text


def _date(s: str) -> int | None:
    s = (s or "").strip()
    return int(s) if len(s) == 8 and s.isdigit() else None


# ---------------------------------------------------------------------------- the Recall record
@dataclass
class Recall:
    campno: str
    manufacturer: str = ""
    mfr_campaign: str = ""
    recall_type: str = ""
    report_date: int | None = None          # Part 573 report received (YYYYMMDD)
    owner_notified: int | None = None
    units_affected: int = 0
    influenced_by: str = ""
    fmvss: str = ""
    defect: str = ""
    consequence: str = ""
    remedy: str = ""
    notes: str = ""
    do_not_drive: bool = False
    park_outside: bool = False
    components: list[str] = field(default_factory=list)
    vehicles: dict[str, dict[str, list[int]]] = field(default_factory=dict)   # make → model → years
    completion_rate: float | None = None     # from quarterly reports
    involved: int | None = None
    remedied: int | None = None
    documents: list[str] = field(default_factory=list)

    @property
    def short_id(self) -> str:      # 10V588000 → 10V588 (the form NHTSA's website and the CSVs use)
        return self.campno[:6]

    @property
    def makes(self) -> list[str]:
        return sorted(self.vehicles)

    @property
    def years(self) -> list[int]:
        return sorted({y for models in self.vehicles.values() for ys in models.values() for y in ys})

    def vehicle_summary(self, max_chars: int = 320) -> str:
        """'HONDA: ACCORD 2001–2007, CIVIC 2001–2005; ACURA: TL 2002–2003'"""
        parts = []
        for make in self.makes:
            models = []
            for model, ys in sorted(self.vehicles[make].items()):
                ys = sorted(ys)
                yr = "" if not ys else (f" {ys[0]}" if ys[0] == ys[-1] else f" {ys[0]}–{ys[-1]}")
                models.append(f"{model}{yr}")
            parts.append(f"{make}: {', '.join(models)}")
        s = "; ".join(parts)
        if len(s) > max_chars:
            n_models = sum(len(m) for m in self.vehicles.values())
            s = s[:max_chars].rsplit(",", 1)[0] + f" … ({n_models} models in total)"
        return s

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["short_id"] = self.short_id
        return d


def load_recalls(data_dir: Path, since: int | None = None, limit: int | None = None,
                 progress=None) -> list[Recall]:
    """Parse both flat files, group rows into Recall records, join the extra files."""
    groups: dict[str, Recall] = {}
    vehicles: dict[str, dict[str, dict[str, set]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    comps: dict[str, list[str]] = defaultdict(list)
    rows = 0
    for fname in FLAT_FILES:
        path = data_dir / fname
        if not path.exists():
            continue
        for line in _lines_from_zip(path):
            c = line.split("\t")
            if len(c) < 23:
                continue
            rows += 1
            campno = c[F["CAMPNO"]].strip()
            if not campno:
                continue
            r = groups.get(campno)
            if r is None:
                r = Recall(
                    campno=campno,
                    manufacturer=(c[F["MFGTXT"]] or c[F["MFGNAME"]]).strip(),
                    mfr_campaign=c[F["MFGCAMPNO"]].strip(),
                    recall_type=c[F["RCLTYPECD"]].strip(),
                    report_date=_date(c[F["RCDATE"]]),
                    owner_notified=_date(c[F["ODATE"]]),
                    influenced_by=c[F["INFLUENCED_BY"]].strip(),
                    fmvss=c[F["FMVSS"]].strip(),
                    defect=clean(c[F["DESC_DEFECT"]]),
                    consequence=clean(c[F["CONEQUENCE_DEFECT"]]),
                    remedy=clean(c[F["CORRECTIVE_ACTION"]]),
                    notes=clean(c[F["NOTES"]]),
                    do_not_drive=len(c) > 27 and c[F["DO_NOT_DRIVE"]].strip().lower() == "yes",
                    park_outside=len(c) > 28 and c[F["PARK_OUTSIDE"]].strip().lower() == "yes",
                )
                groups[campno] = r
            try:
                r.units_affected = max(r.units_affected, int(c[F["POTAFF"]] or 0))
            except ValueError:
                pass
            comp = c[F["COMPNAME"]].strip()
            if comp and comp not in comps[campno]:
                comps[campno].append(comp)
            make, model = c[F["MAKETXT"]].strip(), c[F["MODELTXT"]].strip()
            year = c[F["YEARTXT"]].strip()
            if make:
                ys = vehicles[campno][make][model or "(unspecified)"]
                if year.isdigit() and year != "9999":
                    ys.add(int(year))
            if progress and rows % 50_000 == 0:
                progress(f"parsed {rows:,} rows → {len(groups):,} campaigns")

    for campno, r in groups.items():
        r.components = comps[campno]
        r.vehicles = {mk: {md: sorted(ys) for md, ys in models.items()} for mk, models in vehicles[campno].items()}

    recalls = sorted(groups.values(), key=lambda r: (r.report_date or 0, r.campno))
    if since:
        recalls = [r for r in recalls if (r.report_date or 0) // 10000 >= since]
    if limit:
        recalls = recalls[-limit:]     # most recent N
    if progress:
        progress(f"parsed {rows:,} rows → {len(groups):,} campaigns; keeping {len(recalls):,}")
    _join_quarterly(data_dir, {r.campno: r for r in recalls})
    _join_documents(data_dir, {r.short_id: r for r in recalls})
    return recalls


def _join_quarterly(data_dir: Path, by_campno: dict[str, Recall]) -> None:
    """Latest quarterly report per campaign → how many affected vehicles were actually fixed."""
    path = data_dir / "FLAT_RCL_Qrtly_Rpts.zip"
    if not path.exists():
        return
    latest: dict[str, tuple[int, int, int]] = {}
    for line in _lines_from_zip(path):
        c = line.split("\t")
        if len(c) < 13 or c[1] not in by_campno:
            continue
        try:
            rptno, involved, remedied = int(c[6] or 0), int(c[8] or 0), int(c[9] or 0)
        except ValueError:
            continue
        if c[1] not in latest or rptno > latest[c[1]][0]:
            latest[c[1]] = (rptno, involved, remedied)
    for campno, (_, involved, remedied) in latest.items():
        r = by_campno[campno]
        r.involved, r.remedied = involved, remedied
        if involved > 0:
            r.completion_rate = round(min(1.0, remedied / involved), 4)


def _join_documents(data_dir: Path, by_short: dict[str, Recall]) -> None:
    """The RCL_FROM_*.csv files list owner letters / notices filed for each recall."""
    for path in sorted(data_dir.glob("RCL_FROM_*.zip")):
        with zipfile.ZipFile(path) as z:
            with z.open(z.namelist()[0]) as fh:
                for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")):
                    r = by_short.get((row.get("NHTSA ID") or "").strip())
                    if r is None:
                        continue
                    doc = f"{row.get('DOCUMENT NAME', '').strip()}: {row.get('SUMMARY', '').strip()}"
                    if doc not in r.documents:
                        r.documents.append(doc)


# ---------------------------------------------------------------------------- chunking
def _windows(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    out, step = [], max_words - overlap
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + max_words]))
        if start + max_words >= len(words):
            break
    return out


def chunk_recall(r: Recall, max_words: int = 120, overlap: int = 25) -> list[dict[str, Any]]:
    """Turn one Recall into chunks: (id, text, metadata).

    * Each chunk starts with a HEADER naming the recall, vehicles and component,
      so a chunk retrieved on its own still says what it's about. Without it,
      "THE INFLATOR MAY RUPTURE" could be any of hundreds of recalls.
    * The problem (defect + consequence) and the remedy are separate chunks:
      "what's wrong with X?" and "how is X fixed?" are different questions,
      and a focused chunk gets a sharper vector than one that mixes both.
    * MiniLM only reads 256 word-pieces, so long sections are split into
      overlapping windows (overlap keeps a sentence cut at a boundary intact in
      at least one window).
    """
    date = r.report_date
    date_s = f"{date // 10000}-{date // 100 % 100:02d}-{date % 100:02d}" if date else "unknown date"
    comp = r.components[0] if r.components else "UNSPECIFIED"
    header = (f"Recall {r.campno} ({RECALL_TYPES.get(r.recall_type, r.recall_type)}, reported {date_s}). "
              f"{r.vehicle_summary(220)}. Component: {comp}.")
    years = r.years
    meta = {
        "campno": r.campno, "short_id": r.short_id,
        "makes": r.makes, "models": sorted({f"{mk} {md}" for mk, ms in r.vehicles.items() for md in ms})[:200],
        "years": years, "year_min": years[0] if years else None, "year_max": years[-1] if years else None,
        "component": comp, "components": r.components, "manufacturer": r.manufacturer,
        "report_date": date, "report_year": date // 10000 if date else None,
        "units_affected": r.units_affected, "recall_type": r.recall_type,
        "influenced_by": r.influenced_by, "do_not_drive": r.do_not_drive, "park_outside": r.park_outside,
        "completion_rate": r.completion_rate,
    }
    sections = []
    problem = " ".join(x for x in [f"Defect: {r.defect}" if r.defect else "",
                                   f"Consequence: {r.consequence}" if r.consequence else ""] if x)
    if problem:
        sections.append(("problem", problem))
    remedy = r.remedy
    if r.notes and len(r.notes) > 20:
        remedy = f"{remedy} Notes: {r.notes}" if remedy else f"Notes: {r.notes}"
    if remedy:
        sections.append(("remedy", f"Remedy: {remedy}" if not remedy.startswith("Notes:") else remedy))
    chunks = []
    for kind, body in sections:
        parts = _windows(body, max_words, overlap)
        for i, part in enumerate(parts):
            cid = f"{r.campno}:{kind}" + (f":{i}" if len(parts) > 1 else "")
            chunks.append({"id": cid, "text": f"{header}\n{part}",
                           "metadata": {**meta, "chunk_type": kind, "part": i, "parts": len(parts)}})
    return chunks

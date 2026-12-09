"""RAG: Retrieval-Augmented Generation.

An LLM knows a lot, but not *your* data, not anything after its training
cut-off, and it will confidently make things up when it doesn't know. RAG
fixes that by doing a search first and pasting the results into the prompt:

    question
      │ 1. understand   pull hard constraints (make, year) out of the text → metadata filter
      │ 2. embed        question → query vector (same model used for the documents!)
      │ 3. retrieve     vector DB: nearest chunks (+ keyword hits, + filter)
      │ 4. de-duplicate keep the best chunk(s) per document; merge across sources
      │ 5. augment      build a prompt: instructions + numbered sources + question
      │ 6. generate     the LLM answers *from the sources*, citing them as [1], [2]
      ▼
    answer with citations

Why not just fine-tune the model on the recalls? Because recalls change daily,
because you need to *cite* where an answer came from, and because retrieval
lets the model say "I don't see that in the sources" instead of guessing.

Every step's inputs/outputs are returned so the UI can show the whole pipeline.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable

import numpy as np

from .embeddings import Embedder
from .llm import LLMConfig, LLMError, chat
from .vectordb import Collection, Trace
from .vectordb.bm25 import STOPWORDS
from .vectordb.distance import normalize

MAKE_ALIASES = {
    "CHEVY": "CHEVROLET", "VW": "VOLKSWAGEN", "MERCEDES": "MERCEDES-BENZ", "BENZ": "MERCEDES-BENZ",
    "LAND ROVER": "LAND ROVER", "RAM": "RAM", "HARLEY": "HARLEY-DAVIDSON", "BIMMER": "BMW",
    "CADDY": "CADILLAC", "ALFA": "ALFA ROMEO",
}

# Real makes in the data that are also everyday words; matching them would add bogus filters.
AMBIGUOUS_MAKES = {
    "CAR", "NEW", "BUS", "TOW", "STAR", "SUN", "ALL", "ONE", "MAX", "PRO", "SAFE", "SAFETY", "FIRE", "POWER",
    "LIGHT", "SEAT", "SEATS", "TIRE", "TIRES", "BRAKE", "BRAKES", "AIR", "BAG", "RECALL", "ENGINE", "FORWARD",
    "CHILD", "BABY", "UNIVERSAL", "GENERAL", "NATIONAL", "AMERICAN", "STANDARD", "CUSTOM", "SPORT", "CLASSIC",
    "WHEEL", "WHEELS", "TRUCK", "TRAILER", "CAMPER", "MOTOR", "MOTORS", "DRIVE", "ROAD", "BEST", "KING",
    "EAGLE", "WINTER", "SUMMER", "FIRST", "PARK", "OUTSIDE", "SEATBELT", "STEERING", "LOCK", "DOOR", "HOOD",
    "WILL", "MAY", "CAN", "COULD", "OWNER", "OWNERS", "MODEL", "YEAR",
}

SYSTEM_PROMPT = """You answer questions about U.S. vehicle safety using ONLY the numbered sources provided, which come from NHTSA's public databases.

The sources can be of different kinds; weigh them accordingly:
- RECALL: an official safety recall. Authoritative about the defect, the affected vehicles and the remedy.
- INVESTIGATION: NHTSA's own defect investigation. Say whether it is open or closed and what it found.
- BULLETIN: a manufacturer communication to dealers (service bulletin, warranty extension, software update). A known issue with a dealer fix, but NOT a recall.
- COMPLAINT: one owner's unverified report. Useful to show what people experience; never present it as a confirmed defect. Several similar complaints are a pattern, one is an anecdote.
- RATING: NHTSA 5-Star crash-test results and safety equipment for a vehicle.

Rules:
- Base every factual statement on the sources and cite them inline like [1] or [2][3].
- If the sources don't contain the answer, say so plainly. Don't fill gaps from memory.
- Mention recall numbers (e.g. 15V320000), investigation numbers (e.g. PE24015), affected models/years and the remedy when relevant.
- If a source says "Do not drive" or "Park outside", call that out first.
- Be concise: a short direct answer, then supporting details."""

KIND = {"recalls": "RECALL", "complaints": "COMPLAINT", "investigations": "INVESTIGATION",
        "bulletins": "BULLETIN", "ratings": "RATING"}

# Owner complaints come from un-curated free text; their make names would add junk to the
# make/model vocabulary the query analyser matches against, so it learns from the curated sources only.
VOCAB_SOURCES_SKIP = {"complaints"}


# ---------------------------------------------------------------------------- 1. query understanding
class QueryAnalyzer:
    """'Self-querying': turn the parts of a question that are *facts* into filters.

    Embeddings are fuzzy by design -- "2016 Civic" and "2008 Civic" are almost
    the same vector. But the user meant 2016 exactly. So we pull out the hard
    constraints (years, makes, models) with plain rules and apply them as
    metadata filters, and let the vector search handle the fuzzy part
    ("brakes feel soft" ≈ "loss of braking ability").

    Production systems often ask an LLM to do this extraction; rules are
    enough here and are easy to read.
    """

    def __init__(self, collections: Collection | list[Collection]):
        cols = [collections] if isinstance(collections, Collection) else list(collections)
        cols = [c for c in cols if c.name not in VOCAB_SOURCES_SKIP] or cols
        self.makes = sorted({m for c in cols for m, _ in c.facet("makes", limit=100_000)}, key=len, reverse=True)
        self.models_by_make: dict[str, set[str]] = {}
        models = {full for c in cols for full, _ in c.facet("models", limit=1_000_000)}
        for full in models:
            for mk in self.makes:
                if full.startswith(mk + " "):
                    md = full[len(mk) + 1:]
                    if md not in mk.split() and md != mk:   # some files list "TOYOTA" as a Toyota model
                        self.models_by_make.setdefault(mk, set()).add(md)
                    break

    def analyze(self, question: str) -> dict[str, Any]:
        q = question.upper()
        years = sorted({int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-4]\d)\b", q)})
        found_makes: list[str] = []
        for alias, make in MAKE_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", q) and make in self.makes and make not in found_makes:
                found_makes.append(make)
        masked = q
        for mk in self.makes:                     # longest first, so "LAND ROVER" beats "ROVER"
            if len(mk) < 3 or mk.lower() in STOPWORDS or mk in AMBIGUOUS_MAKES:
                continue                          # some makes are ordinary words ("ARE" makes truck caps!)
            if re.search(rf"(?<![A-Z0-9]){re.escape(mk)}(?![A-Z0-9])", masked):
                if mk not in found_makes:
                    found_makes.append(mk)
                masked = masked.replace(mk, " ")
        models = []
        for mk in found_makes:
            for md in sorted(self.models_by_make.get(mk, ()), key=len, reverse=True):
                if len(md) >= 2 and re.search(rf"(?<![A-Z0-9]){re.escape(md)}(?![A-Z0-9])", q):
                    models.append(f"{mk} {md}")
                    break                       # longest matching model name per make
        return {"years": years, "makes": found_makes, "models": models}

    @staticmethod
    def to_filter(a: dict[str, Any], use_models: bool = True, use_years: bool = True) -> dict | None:
        clauses = []
        if a["makes"]:
            clauses.append({"$or": [{"makes": {"$contains": m}} for m in a["makes"]]}
                           if len(a["makes"]) > 1 else {"makes": {"$contains": a["makes"][0]}})
        if use_models and a["models"]:
            clauses.append({"$or": [{"models": {"$contains": m}} for m in a["models"]]}
                           if len(a["models"]) > 1 else {"models": {"$contains": a["models"][0]}})
        if use_years and a["years"]:
            clauses.append({"$or": [{"years": {"$contains": y}} for y in a["years"]]}
                           if len(a["years"]) > 1 else {"years": {"$contains": a["years"][0]}})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}


# ---------------------------------------------------------------------------- 2-4. retrieval
def _doc_key(h: dict[str, Any]) -> str:
    """Which real-world document a chunk belongs to (for de-duplication)."""
    m = h["metadata"]
    return f"{m.get('source', 'recalls')}:{m.get('doc_id') or m.get('campno') or h['id']}"


class Retriever:
    """Federated retrieval: one question, several collections, one merged list.

    Each source is searched on its own (with its own filter relaxation), then the
    candidates are merged. Merging needs a common scale, and BM25 scores or RRF
    ranks from different collections aren't comparable. Cosine similarity to the
    question IS comparable, because every collection was embedded by the same
    model. So every candidate gets its cosine, and then:

      mix="similarity"  global top-k by cosine. Simple, but owner complaints are
                        written like questions ("my brakes feel soft…"), so they
                        tend to win every slot.
      mix="balanced"    sources take turns (best source first), skipping anything
                        much less similar than the best hit overall. Diverse
                        evidence: the recall, plus what owners say, plus the bulletin.
    """

    BALANCE_FLOOR = 0.2      # "balanced" skips candidates more than this far below the best cosine

    def __init__(self, collections: Collection | dict[str, Collection], embedder: Embedder):
        if isinstance(collections, Collection):
            collections = {collections.name: collections}
        self.cols = dict(collections)
        self.col = self.cols.get("recalls") or next(iter(self.cols.values()))
        self.emb = embedder
        self.analyzer = QueryAnalyzer(list(self.cols.values()))

    def _search_one(self, col: Collection, question: str, qvec, analysis, k, mode, index, auto_filter,
                    where, per_recall, search_params) -> dict[str, Any]:
        # Try the strictest filter first; if it matches nothing (typo'd model, a year with no
        # documents), relax it step by step rather than answering from zero sources.
        attempts = []
        if where is not None:
            attempts.append(("explicit filter", where))
        elif auto_filter:
            for use_models, use_years in [(True, True), (False, True), (False, False)]:
                flt = QueryAnalyzer.to_filter(analysis, use_models=use_models, use_years=use_years)
                label = "+".join(p for p, on in [("make", bool(analysis["makes"])),
                                                 ("model", use_models and bool(analysis["models"])),
                                                 ("year", use_years and bool(analysis["years"]))] if on)
                if flt is not None and all(flt != a[1] for a in attempts):
                    attempts.append((label, flt))
        attempts.append(("no filter", None))
        if index and index not in col.indexes and (index == "hnsw" and col.store.count > 50_000):
            index = None   # building a pure-Python HNSW over 200k vectors on demand would take many minutes
        used, hits, trace, relaxed = None, [], None, []
        fetch = k * 4 if per_recall else k
        for label, flt in attempts:
            trace = Trace("retrieve")
            hits = col.query(vector=qvec, text=question, k=fetch, where=flt, mode=mode,
                             index=index, trace=trace, **search_params)
            if hits or label == "no filter":       # only loosen a filter that matched nothing at all
                used = (label, flt)
                break
            relaxed.append({"filter": label, "results": len(hits), "source": col.name})
        # de-duplicate: several chunks of the same document would waste prompt space
        seen: dict[str, int] = {}
        deduped = []
        for h in hits:
            key = _doc_key(h)
            if per_recall and seen.get(key, 0) >= per_recall:
                continue
            seen[key] = seen.get(key, 0) + 1
            h["source"] = col.name
            deduped.append(h)
            if len(deduped) >= k:
                break
        return {"label": used[0], "filter": used[1], "relaxed": relaxed, "hits": deduped,
                "before": len(hits), "trace": trace}

    def retrieve(self, question: str, k: int = 6, mode: str = "hybrid", index: str | None = None,
                 auto_filter: bool = True, where: dict | None = None, per_recall: int = 1,
                 sources: list[str] | None = None, mix: str = "balanced",
                 **search_params: Any) -> dict[str, Any]:
        timings: dict[str, float] = {}
        names = [n for n in (sources or list(self.cols)) if n in self.cols] or [self.col.name]
        t0 = time.perf_counter()
        analysis = self.analyzer.analyze(question) if auto_filter else {"years": [], "makes": [], "models": []}
        timings["understand_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        qvec = self.emb.embed_one(question)
        qn = normalize(np.asarray(qvec, dtype=np.float32))
        timings["embed_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        merged_trace = Trace("retrieve")       # started now so its clock covers every source's search
        per = {}
        for n in names:
            col = self.cols[n]
            r = self._search_one(col, question, qvec, analysis, k, mode, index, auto_filter, where,
                                 per_recall, search_params)
            for h in r["hits"]:             # the common scale for merging: cosine to the question
                h["similarity"] = round(float(col.store.vectors[h["slot"]] @ qn), 5)
            per[n] = r
        hits = self._merge(per, k, mix) if len(names) > 1 else per[names[0]]["hits"]
        timings["search_ms"] = (time.perf_counter() - t0) * 1000

        # one trace: each source's steps, then the merge
        trace = merged_trace if len(names) > 1 else per[names[0]]["trace"]
        if len(names) > 1:
            for n in names:
                r = per[n]
                trace.add("source", f"── {n}: filter '{r['label']}' → {len(r['hits'])} documents "
                          f"(best cosine {max((h['similarity'] for h in r['hits']), default=0):.3f})", source=n)
                trace.steps.extend(r["trace"].steps)
            picked = {}
            for h in hits:
                picked[h["source"]] = picked.get(h["source"], 0) + 1
            trace.add("merge", f"mix='{mix}': {sum(len(r['hits']) for r in per.values())} candidates from "
                      f"{len(names)} sources → top {len(hits)} ("
                      + ", ".join(f"{n} {c}" for n, c in picked.items()) + ")")
        first = next((per[n] for n in names if per[n]["filter"] is not None), per[names[0]])
        return {"analysis": analysis, "filter_label": first["label"], "filter": first["filter"],
                "relaxed": [x for n in names for x in per[n]["relaxed"]],
                "sources": names, "mix": mix if len(names) > 1 else None,
                "per_source": [{"source": n, "filter_label": per[n]["label"], "hits": len(per[n]["hits"]),
                                "best": max((h["similarity"] for h in per[n]["hits"]), default=None)}
                               for n in names],
                "query_vector_preview": [round(float(x), 4) for x in qvec[:16]], "query_vector": qvec,
                "hits_before_dedupe": sum(per[n]["before"] for n in names), "hits": hits, "trace": trace,
                "timings": timings}

    def _merge(self, per: dict[str, dict], k: int, mix: str) -> list[dict[str, Any]]:
        allh = [h for r in per.values() for h in r["hits"]]
        if not allh:
            return []
        if mix == "similarity":
            return sorted(allh, key=lambda h: -h["similarity"])[:k]
        best = max(h["similarity"] for h in allh)
        queues = sorted(([h for h in r["hits"] if h["similarity"] >= best - self.BALANCE_FLOOR]
                         for r in per.values()), key=lambda q: -(q[0]["similarity"] if q else -1))
        out = []
        while len(out) < k and any(queues):
            for q in queues:
                if q and len(out) < k:
                    out.append(q.pop(0))
        return out


# ---------------------------------------------------------------------------- 5. prompt
def source_label(h: dict[str, Any]) -> str:
    """'recall 15V320000, problem section' / 'owner complaint 11589234, received 2024-03-02' …"""
    m = h["metadata"]
    src = m.get("source", "recalls")
    d = m.get("report_date")
    ds = f"{d // 10000}-{d // 100 % 100:02d}-{d % 100:02d}" if d else None
    if src == "recalls":
        return f"recall {m.get('campno')}, {m.get('chunk_type')} section"
    if src == "complaints":
        return f"owner complaint {m.get('doc_id')}, received {ds}"
    if src == "investigations":
        state = "open" if m.get("open") else "closed"
        return f"NHTSA investigation {m.get('doc_id')}, {m.get('investigation_type')}, opened {ds}, {state}"
    if src == "bulletins":
        return f"manufacturer {(m.get('comm_type') or 'communication').lower()} {m.get('bulletin_no') or m.get('doc_id')}, issued {ds}"
    if src == "ratings":
        return "NCAP crash-test rating"
    return src


def build_prompt(question: str, hits: list[dict[str, Any]]) -> tuple[str, str]:
    blocks = []
    for i, h in enumerate(hits, 1):
        m = h["metadata"]
        flags = []
        if m.get("do_not_drive"):
            flags.append("DO NOT DRIVE advisory")
        if m.get("park_outside"):
            flags.append("PARK OUTSIDE advisory")
        if m.get("completion_rate") is not None:
            flags.append(f"{m['completion_rate']:.0%} of affected units remedied (latest quarterly report)")
        if m.get("units_affected"):
            flags.append(f"{m['units_affected']:,} units potentially affected")
        if m.get("recall_campno"):
            flags.append(f"led to recall {m['recall_campno']}")
        extra = f"\n({'; '.join(flags)})" if flags else ""
        kind = KIND.get(m.get("source", "recalls"), "SOURCE")
        blocks.append(f"[{i}] {kind} ({source_label(h)}){extra}\n{h['document']}")
    user = ("<sources>\n" + "\n\n".join(blocks) + "\n</sources>\n\n"
            f"Question: {question}")
    return SYSTEM_PROMPT, user


# ---------------------------------------------------------------------------- 6. generation
# The LLM call itself lives in llm.py: any OpenAI-style /chat/completions or Anthropic-style
# /messages endpoint, local or hosted, over plain HTTP.

def generate_offline(question: str, hits: list[dict[str, Any]]) -> dict[str, Any]:
    """No LLM: an *extractive* answer stitched from the top sources.

    This shows exactly what the LLM would have been given. It can't reason,
    summarise across sources, or answer the question directly -- which is
    precisely the value the "G" in RAG adds.
    """
    if not hits:
        return {"answer": "No matching sources were found.", "model": "offline (extractive)"}
    lines = ["(Offline mode — no LLM configured. These are the passages an LLM would answer from.)", ""]
    for i, h in enumerate(hits[:4], 1):
        m = h["metadata"]
        body = h["document"].split("\n", 1)[-1]
        sentence = re.split(r"(?<=[.!?])\s", body, maxsplit=2)
        snippet = " ".join(sentence[:2])[:400]
        flag = " ⚠ DO NOT DRIVE." if m.get("do_not_drive") else ""
        label = source_label(h)
        label = label[0].upper() + label[1:]
        lines.append(f"• {label} ({', '.join(m.get('makes', [])[:3])}, "
                     f"{m.get('year_min') or '?'}–{m.get('year_max') or '?'}, {m.get('component')}):{flag} "
                     f"{snippet} [{i}]")
    return {"answer": "\n".join(lines), "model": "offline (extractive)"}


class RAGPipeline:
    """Retrieval + prompt (needs the database) and generation (needs only the LLM) are separate
    steps, so a server can release the database while a slow model is still writing."""

    def __init__(self, collections: Collection | dict[str, Collection], embedder: Embedder,
                 llm: LLMConfig | None = None):
        self.retriever = Retriever(collections, embedder)
        self.llm = llm or LLMConfig()

    def prepare(self, question: str, k: int = 6, mode: str = "hybrid", **kw: Any) -> dict[str, Any]:
        """Steps 1-5: understand, embed, retrieve, de-duplicate, build the prompt."""
        r = self.retriever.retrieve(question, k=k, mode=mode, **kw)
        system, user = build_prompt(question, r["hits"])
        return {
            "question": question, "analysis": r["analysis"], "filter_label": r["filter_label"],
            "filter": r["filter"], "relaxed": r["relaxed"], "query_vector_preview": r["query_vector_preview"],
            "hits_before_dedupe": r["hits_before_dedupe"], "hits": r["hits"],
            "sources": r.get("sources"), "mix": r.get("mix"), "per_source": r.get("per_source"),
            "prompt": {"system": system, "user": user, "approx_tokens": (len(system) + len(user)) // 4},
            "trace": r["trace"].to_dict() if r["trace"] else None, "timings": r["timings"],
        }

    def generate(self, prep: dict[str, Any], llm: str = "auto",
                 on_token: Callable[[str], None] | None = None) -> dict[str, Any]:
        """Step 6: the configured model writes the answer; offline mode (or any failure) falls back to extractive."""
        t0 = time.perf_counter()
        if llm != "offline" and self.llm.enabled:
            try:
                gen = chat(self.llm, prep["prompt"]["system"], prep["prompt"]["user"], on_token=on_token)
            except LLMError as e:          # server down, bad key, unknown model → still show the pipeline
                gen = generate_offline(prep["question"], prep["hits"])
                gen["error"] = f"{self.llm.describe()} failed: {e}. Fell back to offline mode."
        else:
            gen = generate_offline(prep["question"], prep["hits"])
        prep["timings"]["generate_ms"] = (time.perf_counter() - t0) * 1000
        return gen

    def ask(self, question: str, k: int = 6, mode: str = "hybrid", llm: str = "auto",
            on_token: Callable[[str], None] | None = None, **kw: Any) -> dict[str, Any]:
        prep = self.prepare(question, k=k, mode=mode, **kw)
        return {**prep, **self.generate(prep, llm=llm, on_token=on_token)}

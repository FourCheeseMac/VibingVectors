"""RAG: Retrieval-Augmented Generation.

An LLM knows a lot, but not *your* data, not anything after its training
cut-off, and it will confidently make things up when it doesn't know. RAG
fixes that by doing a search first and pasting the results into the prompt:

    question
      │ 1. understand   pull hard constraints (make, year) out of the text → metadata filter
      │ 2. embed        question → query vector (same model used for the documents!)
      │ 3. retrieve     vector DB: nearest chunks (+ keyword hits, + filter)
      │ 4. de-duplicate keep the best chunk(s) per recall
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

from .embeddings import Embedder
from .llm import LLMConfig, LLMError, chat
from .vectordb import Collection, Trace
from .vectordb.bm25 import STOPWORDS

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

SYSTEM_PROMPT = """You answer questions about U.S. vehicle safety recalls using ONLY the numbered sources provided, which come from NHTSA's recall database.

Rules:
- Base every factual statement on the sources and cite them inline like [1] or [2][3].
- If the sources don't contain the answer, say so plainly. Don't fill gaps from memory.
- Mention recall numbers (e.g. 15V320000), affected models/years and the remedy when relevant.
- If a source says "Do not drive" or "Park outside", call that out first.
- Be concise: a short direct answer, then supporting details."""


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

    def __init__(self, collection: Collection):
        self.makes = sorted({m for m, _ in collection.facet("makes", limit=100_000)}, key=len, reverse=True)
        self.models_by_make: dict[str, set[str]] = {}
        for full, _ in collection.facet("models", limit=1_000_000):
            for mk in self.makes:
                if full.startswith(mk + " "):
                    self.models_by_make.setdefault(mk, set()).add(full[len(mk) + 1:])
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
class Retriever:
    def __init__(self, collection: Collection, embedder: Embedder):
        self.col = collection
        self.emb = embedder
        self.analyzer = QueryAnalyzer(collection)

    def retrieve(self, question: str, k: int = 6, mode: str = "hybrid", index: str | None = None,
                 auto_filter: bool = True, where: dict | None = None, per_recall: int = 1,
                 **search_params: Any) -> dict[str, Any]:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        analysis = self.analyzer.analyze(question) if auto_filter else {"years": [], "makes": [], "models": []}
        timings["understand_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        qvec = self.emb.embed_one(question)
        timings["embed_ms"] = (time.perf_counter() - t0) * 1000

        # Try the strictest filter first; if it matches nothing (typo'd model, a year with no
        # recalls), relax it step by step rather than answering from zero sources.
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

        t0 = time.perf_counter()
        used, hits, trace, relaxed = None, [], None, []
        fetch = k * 4 if per_recall else k
        for label, flt in attempts:
            trace = Trace("retrieve")
            hits = self.col.query(vector=qvec, text=question, k=fetch, where=flt, mode=mode,
                                  index=index, trace=trace, **search_params)
            if hits or label == "no filter":       # only loosen a filter that matched nothing at all
                used = (label, flt)
                break
            relaxed.append({"filter": label, "results": len(hits)})
        timings["search_ms"] = (time.perf_counter() - t0) * 1000

        # de-duplicate: several chunks of the same recall would waste prompt space
        seen: dict[str, int] = {}
        deduped = []
        for h in hits:
            c = h["metadata"].get("campno", h["id"])
            if seen.get(c, 0) >= per_recall:
                continue
            seen[c] = seen.get(c, 0) + 1
            deduped.append(h)
            if len(deduped) >= k:
                break
        return {"analysis": analysis, "filter_label": used[0], "filter": used[1], "relaxed": relaxed,
                "query_vector_preview": [round(float(x), 4) for x in qvec[:16]], "query_vector": qvec,
                "hits_before_dedupe": len(hits), "hits": deduped, "trace": trace, "timings": timings}


# ---------------------------------------------------------------------------- 5. prompt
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
        extra = f"\n({'; '.join(flags)})" if flags else ""
        blocks.append(f"[{i}] (recall {m.get('campno')}, {m.get('chunk_type')} section){extra}\n{h['document']}")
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
        return {"answer": "No matching recalls were found.", "model": "offline (extractive)"}
    lines = ["(Offline mode — no LLM configured. These are the passages an LLM would answer from.)", ""]
    for i, h in enumerate(hits[:4], 1):
        m = h["metadata"]
        body = h["document"].split("\n", 1)[-1]
        sentence = re.split(r"(?<=[.!?])\s", body, maxsplit=2)
        snippet = " ".join(sentence[:2])[:400]
        flag = " ⚠ DO NOT DRIVE." if m.get("do_not_drive") else ""
        lines.append(f"• Recall {m.get('campno')} ({', '.join(m.get('makes', [])[:3])}, "
                     f"{m.get('year_min') or '?'}–{m.get('year_max') or '?'}, {m.get('component')}):{flag} "
                     f"{snippet} [{i}]")
    return {"answer": "\n".join(lines), "model": "offline (extractive)"}


class RAGPipeline:
    """Retrieval + prompt (needs the database) and generation (needs only the LLM) are separate
    steps, so a server can release the database while a slow model is still writing."""

    def __init__(self, collection: Collection, embedder: Embedder, llm: LLMConfig | None = None):
        self.retriever = Retriever(collection, embedder)
        self.llm = llm or LLMConfig()

    def prepare(self, question: str, k: int = 6, mode: str = "hybrid", **kw: Any) -> dict[str, Any]:
        """Steps 1-5: understand, embed, retrieve, de-duplicate, build the prompt."""
        r = self.retriever.retrieve(question, k=k, mode=mode, **kw)
        system, user = build_prompt(question, r["hits"])
        return {
            "question": question, "analysis": r["analysis"], "filter_label": r["filter_label"],
            "filter": r["filter"], "relaxed": r["relaxed"], "query_vector_preview": r["query_vector_preview"],
            "hits_before_dedupe": r["hits_before_dedupe"], "hits": r["hits"],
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

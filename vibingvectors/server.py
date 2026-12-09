"""Web API + static UI. `python -m vibingvectors serve` → http://127.0.0.1:8000

The API is a thin layer: every endpoint calls the same library functions the
CLI uses and returns their traces as JSON for the browser to draw.
"""

from __future__ import annotations

import json
import os
import queue
import random
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .clusters import ANALYSIS_DIR, ClusterMap
from .embeddings import get_embedder
from .ingest import COLLECTION, DEFAULT_DB
from .nhtsa import RECALL_TYPES
from .sources import ALL_SOURCES, SOURCE_LABELS, SOURCES
from . import llm as llmlib
from .rag import RAGPipeline
from .vectordb import Collection, Trace, VectorDB
from .vectordb.distance import normalize

STATIC = Path(__file__).parent / "static"

SAMPLE_QUESTIONS = [
    "Are there recalls for the 2017 Honda CR-V airbags?",
    "My brakes feel soft and the car takes longer to stop",
    "Which recalls say do not drive the vehicle?",
    "Takata inflator rupture metal fragments",
    "2021 Tesla Model 3 seat belt",
    "child car seat buckle won't unlatch",
    "engine fire risk park outside",
    "15V320000",
    "What do owners say about the 2020 Kia Telluride windshield?",
    "Is NHTSA investigating Tesla Autopilot?",
    "How did the 2023 Toyota RAV4 do in crash tests?",
    "Is there a service bulletin for a Ford 10-speed transmission harsh shift?",
]


class State:
    """Process-wide state. The collection is not thread-safe, so every request takes the lock."""

    def __init__(self, db_path: Path):
        self.lock = threading.RLock()
        self.db_path = Path(db_path)
        self.llm = llmlib.LLMConfig()
        self.db = VectorDB(db_path)
        self.col: Collection | None = None          # recalls: the collection the "inside the DB" tabs use
        self.cols: dict[str, Collection] = {}        # every source collection, for search + RAG
        self.rag: RAGPipeline | None = None
        self.open_trace: dict | None = None
        self._recalls: dict[str, dict] | None = None
        self._proj: np.ndarray | None = None
        self._cmap: ClusterMap | None = None

    def cmap(self) -> ClusterMap:
        col = self.need()
        folder = col.folder / ANALYSIS_DIR
        if self._cmap is None or self._cmap.folder != folder:
            if not ClusterMap.exists(folder):
                raise HTTPException(404, "No cluster map yet. Run: python -m vibingvectors analyze "
                                         "(or press 'Build the map' in the Clusters tab)")
            self._cmap = ClusterMap(folder)
        return self._cmap

    def load(self) -> None:
        present = [n for n in ALL_SOURCES if n in self.db.list_collections()]
        if not present:
            return
        self.cols = {}
        for n in present:
            t = time.perf_counter()
            tr = Trace("open collection")
            self.cols[n] = self.db.get_collection(n, tr)
            if n == COLLECTION:
                self.open_trace = tr.to_dict()
            print(f"   opened {n}: {self.cols[n].store.live_count:,} vectors in {time.perf_counter() - t:.1f}s")
        self.col = self.cols.get(COLLECTION) or next(iter(self.cols.values()))
        if self.open_trace is None:
            self.open_trace = {"operation": "open collection", "steps": [], "elapsed_ms": 0, "extra": {}}
        self.embedder = get_embedder("hashing" if str(self.col.config.get("embedder", "")).startswith("hash")
                                     else "minilm")
        self.llm = llmlib.resolve(self.db_path)
        self.rag = RAGPipeline(self.cols, self.embedder, self.llm)

    def source(self, name: str) -> Collection:
        if name not in self.cols:
            raise HTTPException(404, f"no '{name}' collection. Run: python -m vibingvectors ingest --source {name}")
        return self.cols[name]

    def set_llm(self, cfg: "llmlib.LLMConfig") -> None:
        self.llm = cfg
        if self.rag:
            self.rag.llm = cfg

    def recalls(self) -> dict[str, dict]:
        if self._recalls is None:
            self._recalls = {}
            f = self.col.folder / "recalls.jsonl"
            if f.exists():
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        r = json.loads(line)
                        self._recalls[r["campno"]] = r
        return self._recalls

    def need(self) -> Collection:
        if self.col is None:
            raise HTTPException(503, "No collection yet. Run: python -m vibingvectors ingest")
        return self.col


def pca_2d(vecs: np.ndarray) -> np.ndarray:
    """Squash 384-d vectors to 2-d for drawing (PCA via SVD).

    Honest caveat shown in the UI: 2 dimensions out of 384 keep only a sliver
    of the information, so the picture is a rough sketch of the neighbourhood.
    """
    if len(vecs) < 3:
        return np.zeros((len(vecs), 2))
    c = vecs - vecs.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    p = c @ vt[:2].T
    span = np.abs(p).max(0)
    span[span == 0] = 1
    return p / span


def _years(ys: list[int]) -> str:
    ys = sorted(y for y in ys if y and y < 9999)
    return "" if not ys else str(ys[0]) if ys[0] == ys[-1] else f"{ys[0]}–{ys[-1]}"


def _jsonable(o: Any) -> Any:
    return o.item() if hasattr(o, "item") else o.tolist() if hasattr(o, "tolist") else str(o)


def brief(rec: dict[str, Any]) -> dict[str, Any]:
    m = rec.get("metadata") or {}
    keep = ("campno", "chunk_type", "makes", "year_min", "year_max", "component", "report_date",
            "units_affected", "do_not_drive", "park_outside", "completion_rate", "recall_type", "manufacturer",
            # the other sources
            "source", "doc_id", "crash", "fire", "injured", "deaths", "miles", "state", "investigation_type",
            "open", "closed_date", "recall_campno", "comm_type", "bulletin_no", "stars_overall", "stars_frontal",
            "stars_side", "stars_rollover", "vehicle_class")
    out = {k: v for k, v in rec.items() if k not in ("metadata", "vector")}
    out["metadata"] = {k: m.get(k) for k in keep if m.get(k) is not None}
    out["metadata"].setdefault("source", rec.get("source") or "recalls")
    return out


def collection_summary(name: str, col: Collection) -> dict[str, Any]:
    idx = next((k for k in col.indexes if k != "flat"), "flat")
    return {"name": name, "label": SOURCE_LABELS.get(name, name), "live": col.store.live_count,
            "records": col.config.get("records"), "index": idx, "since": col.config.get("since"),
            "describe": SOURCES[name].describe if name in SOURCES else
            "Official safety recalls (Part 573 defect reports) with remedies and completion rates.",
            "vector_mb": round(col.store.nbytes() / 1e6, 1)}


# Request bodies (module level so FastAPI can resolve the type hints)
class EmbedReq(BaseModel):
    text: str
    text2: str | None = None


class SearchReq(BaseModel):
    query: str
    source: str = "recalls"           # a collection name, or "all" for federated search
    mix: str = "balanced"
    k: int = 10
    mode: str = "vector"
    index: str | None = None
    where: dict | None = None
    auto_filter: bool = False
    ef_search: int | None = None
    nprobe: int | None = None


class AskReq(BaseModel):
    question: str
    k: int = 6
    mode: str = "hybrid"
    llm: str = "auto"
    auto_filter: bool = True
    sources: list[str] | None = None   # None = every loaded collection
    mix: str = "balanced"


class LLMReq(BaseModel):
    provider: str = "custom"
    protocol: str | None = None
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None          # kept in server memory only, never written to disk
    temperature: float | None = None
    max_tokens: int | None = None
    offline: bool = False
    save: bool = True


class InsertReq(BaseModel):
    id: str | None = None
    make: str = "VIBEMOTORS"
    model: str = "HOVERCAT"
    year: int = 2027
    component: str = "AIR BAGS:FRONTAL"
    defect: str = ""
    consequence: str = ""
    remedy: str = ""


class DeleteReq(BaseModel):
    id: str


class GraphReq(BaseModel):
    query: str | None = None
    layer: int | None = None


class LocateReq(BaseModel):
    query: str


class AnalyzeReq(BaseModel):
    k: int = 30
    min_cluster_size: int = 40
    min_samples: int = 10
    resolution: float = 1.0


class BenchReq(BaseModel):
    queries: int = 50
    k: int = 10


def create_app(db_path: Path | None = None) -> FastAPI:
    db_path = Path(db_path or os.environ.get("VV_DB", DEFAULT_DB))
    st = State(db_path)
    st.load()
    app = FastAPI(title="VibingVectors")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        # stamp asset URLs with their modification time so browsers never run a stale app.js
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        for name in ("app.js", "style.css"):
            html = html.replace(f"/static/{name}\"", f"/static/{name}?v={int((STATIC / name).stat().st_mtime)}\"")
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------ overview
    @app.get("/api/stats")
    def stats():
        with st.lock:
            if st.col is None:
                return {"ready": False, "db_path": str(db_path)}
            s = st.col.stats()
            return {"ready": True, "db_path": str(db_path), "stats": s, "open_trace": st.open_trace,
                    "collections": [collection_summary(n, c) for n, c in st.cols.items()],
                    "llm": st.llm.public(), "samples": SAMPLE_QUESTIONS,
                    "top_makes": st.col.facet("makes", 30), "top_components": st.col.facet("component", 15),
                    "recall_types": RECALL_TYPES}

    # ------------------------------------------------------------------ embeddings

    @app.post("/api/embed")
    def embed(req: EmbedReq):
        with st.lock:
            real = get_embedder("minilm")
            toy = get_embedder("hashing")
            out = {"minilm": real.explain(req.text), "hashing": toy.explain(req.text)}
            if req.text2:
                a, b = real.embed([req.text, req.text2])
                ha, hb = toy.embed([req.text, req.text2])
                out["similarity"] = {"minilm": round(float(a @ b), 4), "hashing": round(float(ha @ hb), 4)}
                out["minilm2"] = real.explain(req.text2)
            return out

    # ------------------------------------------------------------------ search

    @app.post("/api/search")
    def search(req: SearchReq):
        with st.lock:
            st.need()
            if req.source == "all":
                return federated_search(req)
            col = st.source(req.source)
            index = req.index
            if index and index not in col.indexes and index == "hnsw" and col.store.count > 50_000:
                index = None    # building a pure-Python HNSW over 200k vectors would take many minutes
            t0 = time.perf_counter()
            qv = st.embedder.embed_one(req.query)
            embed_ms = (time.perf_counter() - t0) * 1000
            where = req.where
            analysis = None
            if req.auto_filter and where is None:
                analysis = st.rag.retriever.analyzer.analyze(req.query)
                where = st.rag.retriever.analyzer.to_filter(analysis)
            params = {k: v for k, v in (("ef_search", req.ef_search), ("nprobe", req.nprobe)) if v}
            tr = Trace("query")
            hits = col.query(vector=qv, text=req.query, k=req.k, where=where, mode=req.mode,
                             index=index, trace=tr, **params)
            for h in hits:
                h["source"] = req.source
            # exact neighbours for comparison + a local 2-D map
            exact = col.query(vector=qv, k=max(req.k, 40), where=where, index="flat")
            exact_ids = [e["id"] for e in exact[:req.k]]
            pts = {h["slot"]: h for h in exact}
            for h in hits:
                pts.setdefault(h["slot"], h)
            slots = list(pts)
            proj = pca_2d(np.vstack([normalize(qv)[None], col.store.vectors[slots]]))
            hit_ids = {h["id"] for h in hits}
            mapping = [{"x": float(proj[0, 0]), "y": float(proj[0, 1]), "kind": "query", "label": req.query}]
            for i, s in enumerate(slots, 1):
                rid = col.store.ids[s]
                mapping.append({"x": float(proj[i, 0]), "y": float(proj[i, 1]), "id": rid,
                                "kind": "hit" if rid in hit_ids else "near",
                                "label": f"{rid} · {col.store.metadatas[s].get('component', '')}"})
            got = [h["id"] for h in hits]
            recall = (len(set(got) & set(exact_ids)) / len(exact_ids)) if (exact_ids and req.mode == "vector") else None
            return {"hits": [brief(h) for h in hits], "trace": tr.to_dict(), "embed_ms": embed_ms,
                    "where": where, "analysis": analysis, "map": mapping, "source": req.source,
                    "index_used": index or next((k for k in col.indexes if k != "flat"), "flat"),
                    "query_vector_preview": [round(float(x), 4) for x in qv[:24]],
                    "exact_ids": exact_ids, "recall_vs_exact": recall}

    def federated_search(req: SearchReq):
        """Every collection at once: the same merge the RAG retriever uses (no 2-D map: the points
        come from different collections, and 'exact' would mean a flat scan of all of them)."""
        t0 = time.perf_counter()
        params = {k: v for k, v in (("ef_search", req.ef_search), ("nprobe", req.nprobe)) if v}
        r = st.rag.retriever.retrieve(req.query, k=req.k, mode=req.mode, index=req.index,
                                      auto_filter=req.auto_filter, where=req.where, per_recall=0,
                                      mix=req.mix, **params)
        return {"hits": [brief(h) for h in r["hits"]], "trace": r["trace"].to_dict(),
                "embed_ms": r["timings"]["embed_ms"], "where": r["filter"], "analysis": r["analysis"],
                "map": None, "source": "all", "per_source": r["per_source"], "mix": req.mix,
                "query_vector_preview": r["query_vector_preview"], "exact_ids": [], "recall_vs_exact": None,
                "total_ms": (time.perf_counter() - t0) * 1000}

    # ------------------------------------------------------------------ RAG

    @app.post("/api/ask")
    def ask(req: AskReq):
        with st.lock:
            st.need()
            r = st.rag.ask(req.question, k=req.k, mode=req.mode, llm=req.llm, auto_filter=req.auto_filter,
                           sources=req.sources, mix=req.mix)
            r["hits"] = [brief(h) for h in r["hits"]]
            return r

    @app.post("/api/ask/stream")
    def ask_stream(req: AskReq):
        """Server-Sent Events: 'prepared' (steps 1-5) at once, then 'token' events as the model writes,
        then 'done'. The database lock is released before the (possibly slow) model call."""
        with st.lock:
            st.need()
            rag = st.rag
            prep = rag.prepare(req.question, k=req.k, mode=req.mode, auto_filter=req.auto_filter,
                               sources=req.sources, mix=req.mix)
        use_llm = req.llm != "offline" and rag.llm.enabled
        q: queue.Queue = queue.Queue()

        def work():
            try:
                q.put(("done", rag.generate(prep, llm=req.llm, on_token=lambda t: q.put(("token", t)))))
            except Exception as e:  # noqa: BLE001 -- report anything to the browser
                q.put(("error", f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()

        def sse(event: str, data: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(data, default=_jsonable)}\n\n"

        def events():
            yield sse("prepared", {**prep, "hits": [brief(h) for h in prep["hits"]],
                                   "llm": rag.llm.public() if use_llm else None})
            while True:
                kind, payload = q.get()
                if kind == "token":
                    yield sse("token", {"t": payload})
                elif kind == "done":
                    yield sse("done", {**payload, "timings": prep["timings"]})
                    return
                else:
                    yield sse("error", {"message": payload})
                    return

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ LLM settings
    def _cfg_from(req: LLMReq) -> llmlib.LLMConfig:
        if req.offline:
            return llmlib.LLMConfig(source="UI settings (offline)")
        fields = {k: v for k, v in req.model_dump().items()
                  if k in ("protocol", "base_url", "model", "temperature", "max_tokens") and v not in (None, "")}
        cfg = llmlib.from_preset(req.provider, **fields)
        if req.api_key:
            cfg.api_key = req.api_key
        elif not cfg.api_key and st.llm.base_url == cfg.base_url:
            cfg.api_key = st.llm.api_key          # keep a key typed earlier for the same endpoint
        if not cfg.base_url:
            raise HTTPException(400, "base_url is required for a custom endpoint")
        cfg.source = "UI settings"
        return cfg

    @app.get("/api/llm")
    def llm_get():
        presets = {k: {**v, "key_set": bool(v.get("key_env") and os.environ.get(v["key_env"]))}
                   for k, v in llmlib.PRESETS.items()}
        return {"config": st.llm.public(), "presets": presets, "detected": llmlib.detect_local()}

    @app.post("/api/llm/test")
    def llm_test(req: LLMReq):
        cfg = _cfg_from(req)
        t = time.perf_counter()
        try:
            models = llmlib.list_models(cfg)
            return {"ok": True, "models": models[:200], "ms": round((time.perf_counter() - t) * 1000, 1),
                    "endpoint": cfg.base_url + "/models"}
        except llmlib.LLMError as e:
            return {"ok": False, "error": str(e), "endpoint": cfg.base_url + "/models"}

    @app.post("/api/llm")
    def llm_set(req: LLMReq):
        cfg = _cfg_from(req)
        saved = None
        if req.save:
            st.db_path.mkdir(parents=True, exist_ok=True)
            saved = str(llmlib.save(cfg, st.db_path))
        st.set_llm(cfg)
        return {"config": cfg.public(), "saved_to": saved}

    # ------------------------------------------------------------------ writes

    @app.post("/api/insert")
    def insert(req: InsertReq):
        with st.lock:
            col = st.need()
            rid = req.id or f"DEMO{random.randint(1000, 9999)}:problem"
            campno = rid.split(":")[0]
            text = (f"Recall {campno} (vehicle, user-inserted demo). {req.make.upper()}: {req.model.upper()} "
                    f"{req.year}. Component: {req.component.upper()}.\n"
                    f"Defect: {req.defect} Consequence: {req.consequence} Remedy: {req.remedy}")
            meta = {"campno": campno, "short_id": campno[:6], "makes": [req.make.upper()],
                    "models": [f"{req.make.upper()} {req.model.upper()}"], "years": [req.year],
                    "year_min": req.year, "year_max": req.year, "component": req.component.upper(),
                    "components": [req.component.upper()], "manufacturer": req.make, "report_date": None,
                    "report_year": None, "units_affected": 0, "recall_type": "V", "do_not_drive": False,
                    "park_outside": False, "completion_rate": None, "chunk_type": "problem", "demo": True}
            existed = col.get(rid) is not None
            t0 = time.perf_counter()
            vec = st.embedder.embed_one(text)
            tr = Trace("upsert")
            tr.add("embed", f"embedded the new document with {st.embedder.name} "
                   f"({(time.perf_counter() - t0) * 1000:.0f} ms) → {len(vec)}-d vector")
            (slot,) = col.upsert([rid], vec[None], [text], [meta], trace=tr)
            links = None
            hn = col.indexes.get("hnsw")
            if hn is not None:
                links = [{"layer": l, "neighbors": [{"slot": n, "id": col.store.ids[n],
                                                     "component": col.store.metadatas[n].get("component")}
                                                    for n in ns]}
                         for l, ns in enumerate(hn.links.get(slot, []))]
            nearest = col.query(vector=vec, k=6, index="flat")
            return {"id": rid, "slot": slot, "updated": existed, "document": text, "trace": tr.to_dict(),
                    "links": links, "nearest": [brief(n) for n in nearest], "stats": col.stats()}


    @app.post("/api/delete")
    def delete(req: DeleteReq):
        with st.lock:
            col = st.need()
            before = col.get(req.id)
            tr = Trace("delete")
            n = col.delete([req.id], trace=tr)
            return {"deleted": n, "was": brief(before) if before else None, "trace": tr.to_dict(),
                    "stats": col.stats()}

    @app.get("/api/record/{rid:path}")
    def record(rid: str):
        with st.lock:
            st.need()
            r, col = None, None
            for col in [st.col, *[c for c in st.cols.values() if c is not st.col]]:
                r = col.get(rid)
                if r is not None:
                    break
            if r is None:
                raise HTTPException(404, f"{rid} not found (deleted, or never existed)")
            r["source"] = col.name
            hn = col.indexes.get("hnsw")
            links = [[{"slot": n, "id": col.store.ids[n], "deleted": bool(col.store.deleted[n])}
                      for n in ns] for ns in hn.links.get(r["slot"], [])] if hn else None
            campno = r["metadata"].get("campno") if col is st.col else r["metadata"].get("recall_campno")
            linked = st.recalls().get(campno) if campno else None
            if linked is None and campno:      # investigations store the 9-char campaign number
                linked = next((v for k, v in st.recalls().items() if k.startswith(campno[:6])), None)
            return {"record": r, "source": col.name, "recall": linked, "links": links}

    # ------------------------------------------------------------------ inside HNSW

    @app.post("/api/hnsw")
    def hnsw(req: GraphReq):
        with st.lock:
            col = st.need()
            hn = col.indexes.get("hnsw")
            if hn is None:
                raise HTTPException(400, "this collection has no HNSW index")
            path = None
            if req.query:
                qv = st.embedder.embed_one(req.query)
                tr = Trace("hnsw search")
                hits = col.query(vector=qv, k=5, index="hnsw", trace=tr, ef_search=32)
                path = tr.extra.get("hnsw_path", [])
            layers = []
            for layer in range(hn.max_level, -1, -1):
                around = None
                if path:
                    p = next((x for x in path if x["layer"] == layer), None)
                    if p:
                        around = [s for s, _ in p["visited"][:60]]
                view = hn.graph_view(layer, around=around, limit=220 if layer == 0 else 260)
                slots = view["nodes"]
                vecs = col.store.vectors[slots]
                if req.query:
                    vecs = np.vstack([normalize(qv)[None], vecs])
                proj = pca_2d(vecs)
                pos = {}
                off = 1 if req.query else 0
                for i, s in enumerate(slots):
                    pos[s] = [round(float(proj[i + off, 0]), 4), round(float(proj[i + off, 1]), 4)]
                view["pos"] = pos
                view["query_pos"] = [float(proj[0, 0]), float(proj[0, 1])] if req.query else None
                view["labels"] = {s: f"{col.store.ids[s]} · {col.store.metadatas[s].get('component', '')}"
                                  for s in slots}
                view["deleted"] = [s for s in slots if col.store.deleted[s]]
                layers.append(view)
            return {"stats": hn.stats(), "layers": layers, "path": path,
                    "hits": [brief(h) for h in hits] if req.query else None}

    # ------------------------------------------------------------------ storage
    @app.get("/api/wal")
    def wal(n: int = 25):
        with st.lock:
            col = st.need()
            snap = col.folder / "snapshot"
            files = {p.name: p.stat().st_size for p in snap.iterdir()} if snap.exists() else {}
            return {"tail": col.wal.tail(n), "stats": col.stats(), "snapshot_files": files}

    @app.post("/api/checkpoint")
    def checkpoint():
        with st.lock:
            col = st.need()
            tr = Trace("checkpoint")
            col.checkpoint(tr)
            return {"trace": tr.to_dict(), "stats": col.stats()}

    @app.post("/api/compact")
    def compact():
        with st.lock:
            col = st.need()
            tr = Trace("compact")
            col.compact(tr)
            return {"trace": tr.to_dict(), "stats": col.stats()}

    @app.post("/api/reopen")
    def reopen():
        """Close and reopen the collection from disk: snapshot load + WAL replay (what a restart does)."""
        with st.lock:
            st.need()
            st.db.close()
            st.db = VectorDB(db_path)
            st.col = None
            st.cols = {}
            st.load()
            return {"trace": st.open_trace, "stats": st.col.stats()}

    # ------------------------------------------------------------------ benchmark

    @app.post("/api/bench")
    def bench(req: BenchReq):
        with st.lock:
            col = st.need()
            from .bench import run_benchmark
            return run_benchmark(col, n_queries=req.queries, k=req.k)

    # ------------------------------------------------------------------ clusters (advanced)

    @app.get("/api/clusters")
    def clusters():
        with st.lock:
            col = st.need()
            folder = col.folder / ANALYSIS_DIR
            if not ClusterMap.exists(folder):
                return {"ready": False}
            s = st.cmap().summary
            src = s.get("source", {})
            stale = src.get("live_chunks") != col.store.live_count or src.get("last_lsn") != col.wal.last_lsn
            return {"ready": True, "stale": stale, **s}

    @app.get("/api/clusters/points")
    def cluster_points():
        with st.lock:
            return FileResponse(st.cmap().folder / "points.json", media_type="application/json")

    @app.get("/api/clusters/point/{i}")
    def cluster_point(i: int):
        with st.lock:
            cm = st.cmap()
            if not 0 <= i < len(cm.campnos):
                raise HTTPException(404, "no such point")
            campno = cm.campnos[i]
            r = st.recalls().get(campno, {})
            text = " ".join(x for x in [r.get("defect") or r.get("notes"), r.get("consequence")] if x)
            vehicles = [f"{mk} {md} {_years(ys)}" for mk, models in (r.get("vehicles") or {}).items()
                        for md, ys in models.items()]
            return {"i": i, "campno": campno, "text": text[:900], "remedy": (r.get("remedy") or "")[:400],
                    "manufacturer": r.get("manufacturer"), "components": r.get("components"),
                    "report_date": r.get("report_date"), "units_affected": r.get("units_affected"),
                    "do_not_drive": r.get("do_not_drive"), "park_outside": r.get("park_outside"),
                    "vehicles": vehicles[:8], "n_vehicles": len(vehicles),
                    "hdbscan": int(cm.labels["hdbscan"][i]), "leiden": int(cm.labels["leiden"][i])}

    @app.post("/api/clusters/locate")
    def cluster_locate(req: LocateReq):
        with st.lock:
            cm = st.cmap()
            t = time.perf_counter()
            q = normalize(st.embedder.embed([req.query])[0])
            out = cm.locate(q)
            out["ms"] = round((time.perf_counter() - t) * 1000, 1)
            return out

    @app.post("/api/clusters/run")
    def cluster_run(req: AnalyzeReq):
        """Re-run the whole pipeline with new knobs (~40 s on the full data)."""
        with st.lock:
            col = st.need()
            from .clusters import analyze
            tr = Trace("analyze")
            analyze(col, tr, **req.model_dump())
            st._cmap = None
            return {"ok": True, "trace": tr.to_dict()}

    return app

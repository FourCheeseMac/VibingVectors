"""Ingest: NHTSA files → chunks → embeddings → the vector database.

This is the "indexing" half of RAG -- done once, up front. The "query" half
(rag.py) runs on every question.

Each data source becomes its own collection (vvdb/recalls, vvdb/complaints, …),
so `ingest --source complaints` rebuilds just that one. See sources.py for why.

Throughput notes (so the numbers you see make sense):
* parsing + grouping is fast: ~2.3M complaint rows or 6.4M bulletin rows take 10-15 s
* embedding is the most expensive step per item: a transformer forward pass
  per chunk (batched, sorted by length to minimise padding). On a laptop CPU
  MiniLM does roughly 200-250 chunks/s. That one number is why the big sources
  default to recent years: all 1.6M complaints would take about 2 hours.
* inserting into HNSW is the next most expensive: each insert is a graph
  search (ef_construction wide) plus edge updates -- in pure Python, a couple
  of milliseconds each. That's why the two big sources use IVF instead: an
  insert is a single parking-lot append, and k-means training runs once at the end.
* the WAL is checkpointed every `checkpoint_every` inserts so it never grows huge
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from .embeddings import get_embedder
from .nhtsa import chunk_recall, find_data_dir, load_recalls
from .sources import ALL_SOURCES, SOURCES, available
from .vectordb import VectorDB

DEFAULT_DB = Path("vvdb")
COLLECTION = "recalls"          # the original collection; every tab that is about one collection uses it


def ingest(db_path: Path = DEFAULT_DB, data_dir: Path | None = None, since: int | None = None,
           limit: int | None = None, embedder_name: str = "minilm", index: str | None = None,
           M: int = 16, ef_construction: int = 100, batch: int = 512, checkpoint_every: int = 10_000,
           sources: list[str] | None = None, everything: bool = False,
           log: Callable[[str], None] = print) -> dict:
    """Ingest one or more sources. sources=None → just recalls (the original behaviour);
    ["all"] → every source whose files are in the data folder.

    since/limit apply to every source. Without them, each source uses its default window
    (complaints 2024+, bulletins 2020+); everything=True removes those defaults.
    """
    data_dir = Path(data_dir) if data_dir else find_data_dir()
    names = sources or ["recalls"]
    if "all" in names:
        names = [n for n in ALL_SOURCES if available(data_dir, n)]
        log(f"sources found in {data_dir}: {', '.join(names)}")
    unknown = [n for n in names if n not in ALL_SOURCES]
    if unknown:
        raise ValueError(f"unknown source(s) {unknown}; choose from {ALL_SOURCES} or 'all'")
    emb = get_embedder(embedder_name)
    out = {}
    for name in names:
        if not available(data_dir, name):
            log(f"skipping {name}: its files aren't in {data_dir}")
            continue
        src_since = since if since is not None else (None if everything or name == "recalls"
                                                      else SOURCES[name].default_since)
        out[name] = _ingest_one(name, db_path, data_dir, src_since, limit, emb, index, M, ef_construction,
                                batch, checkpoint_every, log)
    if len(out) > 1:
        log("summary: " + ", ".join(f"{n} {s['chunks']:,} chunks in {s['total_s'] / 60:.1f} min" for n, s in out.items()))
    return out if len(out) != 1 else next(iter(out.values()))


def _ingest_one(name, db_path, data_dir, since, limit, emb, index, M, ef_construction, batch,
                checkpoint_every, log) -> dict:
    t_start = time.perf_counter()
    log(f"\n━━ {name} " + "━" * (60 - len(name)))
    log(f"① reading NHTSA files from {data_dir}" + (f" (only {since} and later)" if since else ""))
    if name == "recalls":
        records = load_recalls(data_dir, since=since, limit=limit, progress=log)
        log("② chunking recalls (problem + remedy chunks, each with a context header)")
        chunks = [c for r in records for c in chunk_recall(r)]
        default_index = "hnsw"
    else:
        src = SOURCES[name]
        records = src.load(data_dir, since=since, limit=limit, progress=log)
        log(f"② chunking ({src.label} → chunk with a context header)")
        chunks = [c for r in records for c in src.chunk(r)]
        default_index = src.index
    log(f"   {len(records):,} records → {len(chunks):,} chunks")
    if not chunks:
        log("   nothing to index")
        return {"records": 0, "chunks": 0, "total_s": 0.0}

    index = index or default_index
    log(f"③ embedding model '{emb.name}'; index: {index}")
    db = VectorDB(db_path)
    params = {"M": M, "ef_construction": ef_construction} if index == "hnsw" else {}
    col = db.create_collection(name, dim=emb.dim, metric="cosine", indexes={index: params},
                               embedder=emb.name, source=str(data_dir), data_source=name, since=since, limit=limit,
                               records=len(records))
    if name == "recalls":     # full recall records, for the record pop-up and the cluster map
        with open(col.folder / "recalls.jsonl", "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    del records

    # Checkpointing rewrites the whole snapshot, so on big sources do it less often.
    every = max(checkpoint_every, len(chunks) // 5)
    log(f"④ embedding + inserting in batches of {batch}")
    t_embed = t_insert = 0.0
    since_ckpt = 0
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        t0 = time.perf_counter()
        vecs = emb.embed([c["text"] for c in part])
        t1 = time.perf_counter()
        col.upsert([c["id"] for c in part], vecs, [c["text"] for c in part], [c["metadata"] for c in part])
        t2 = time.perf_counter()
        t_embed += t1 - t0
        t_insert += t2 - t1
        since_ckpt += len(part)
        done = start + len(part)
        rate = done / (time.perf_counter() - t_start)
        if done == len(chunks) or (start // batch) % max(1, 5000 // batch) == 0:
            log(f"   {done:>7,}/{len(chunks):,}  embed {t_embed:6.1f}s  insert {t_insert:6.1f}s  "
                f"ETA {(len(chunks) - done) / max(rate, 1e-9) / 60:4.1f} min")
        if since_ckpt >= every:
            col.checkpoint()
            since_ckpt = 0
    if "ivf" in col.indexes:
        from .vectordb import Trace
        tr = Trace("train ivf")
        col.indexes["ivf"].train(tr)
        for s in tr.steps:
            log(f"   ivf: {s.message}")
    log("⑤ final checkpoint (snapshot to disk, truncate WAL)")
    col.checkpoint()
    stats = {"chunks": len(chunks), "embed_s": round(t_embed, 1), "insert_s": round(t_insert, 1),
             "total_s": round(time.perf_counter() - t_start, 1)}
    log(f"done: {stats}")
    db.close()
    return stats

"""Ingest: NHTSA files → chunks → embeddings → the vector database.

This is the "indexing" half of RAG -- done once, up front. The "query" half
(rag.py) runs on every question.

Throughput notes (so the numbers you see make sense):
* parsing + grouping ~330k rows takes a few seconds
* embedding is the most expensive step per item: a transformer forward pass
  per chunk (batched, sorted by length to minimise padding)
* inserting into HNSW is the next most expensive: each insert is a graph
  search (ef_construction wide) plus edge updates -- in pure Python, a couple
  of milliseconds each. Native implementations do the same thing ~50x faster.
* the WAL is checkpointed every `checkpoint_every` inserts so it never grows huge
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from .embeddings import get_embedder
from .nhtsa import chunk_recall, find_data_dir, load_recalls
from .vectordb import VectorDB

DEFAULT_DB = Path("vvdb")
COLLECTION = "recalls"


def ingest(db_path: Path = DEFAULT_DB, data_dir: Path | None = None, since: int | None = None,
           limit: int | None = None, embedder_name: str = "minilm", index: str = "hnsw",
           M: int = 16, ef_construction: int = 100, batch: int = 512, checkpoint_every: int = 10_000,
           log: Callable[[str], None] = print) -> dict:
    t_start = time.perf_counter()
    data_dir = Path(data_dir) if data_dir else find_data_dir()
    log(f"① reading NHTSA files from {data_dir}")
    recalls = load_recalls(data_dir, since=since, limit=limit, progress=log)

    log("② chunking recalls (problem + remedy chunks, each with a context header)")
    chunks = [c for r in recalls for c in chunk_recall(r)]
    log(f"   {len(recalls):,} recalls → {len(chunks):,} chunks")

    log(f"③ loading embedding model '{embedder_name}'")
    emb = get_embedder(embedder_name)

    db = VectorDB(db_path)
    params = {"M": M, "ef_construction": ef_construction} if index == "hnsw" else {}
    col = db.create_collection(COLLECTION, dim=emb.dim, metric="cosine", indexes={index: params},
                               embedder=emb.name, source=str(data_dir), since=since, limit=limit)
    with open(col.folder / "recalls.jsonl", "w", encoding="utf-8") as fh:
        for r in recalls:
            fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    log(f"④ embedding + inserting in batches of {batch} (index: {index})")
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
        log(f"   {done:>7,}/{len(chunks):,}  embed {t_embed:6.1f}s  insert {t_insert:6.1f}s  "
            f"ETA {(len(chunks) - done) / max(rate, 1e-9) / 60:4.1f} min")
        if since_ckpt >= checkpoint_every:
            col.checkpoint()
            since_ckpt = 0
    log("⑤ final checkpoint (snapshot to disk, truncate WAL)")
    col.checkpoint()
    stats = {"recalls": len(recalls), "chunks": len(chunks), "embed_s": round(t_embed, 1),
             "insert_s": round(t_insert, 1), "total_s": round(time.perf_counter() - t_start, 1)}
    log(f"done: {stats}")
    db.close()
    return stats

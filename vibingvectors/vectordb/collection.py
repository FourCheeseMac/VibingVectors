"""Collection: the public face of the database.

A collection is one named set of vectors with the same dimension and metric
(like a table). It wires together:

    WriteAheadLog  -- durability: every change is logged first
    VectorStore    -- the vectors/documents/metadata, addressed by slot
    indexes        -- "flat" (always), plus "hnsw" and/or "ivf"
    BM25Index      -- keyword search for hybrid queries
    filters        -- metadata conditions → an `allowed` mask over slots

Folder layout:

    <collection>/
      collection.json     config + the LSN the snapshot covers
      wal.log             changes since the snapshot
      snapshot/           vectors.npy, deleted.npy, records.jsonl, hnsw.npz, ivf.npz

Every public method accepts an optional `trace` and narrates into it.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from .bm25 import BM25Index, reciprocal_rank_fusion
from .distance import METRICS, normalize, to_similarity
from .filters import build_mask
from .index.base import Index
from .index.flat import FlatIndex
from .index.hnsw import HNSWIndex
from .index.ivf import IVFIndex
from .storage import VectorStore
from .trace import Trace, tadd
from .wal import WriteAheadLog, decode_vector, encode_vector

INDEX_TYPES = {"flat": FlatIndex, "hnsw": HNSWIndex, "ivf": IVFIndex}


class Collection:
    def __init__(self, folder: Path, config: dict[str, Any]):
        self.folder = Path(folder)
        self.config = config
        self.name: str = config["name"]
        self.dim: int = config["dim"]
        self.metric: str = config["metric"]
        self.store = VectorStore(self.dim)
        self.bm25 = BM25Index()
        self.indexes: dict[str, Index] = {}
        self.wal: WriteAheadLog | None = None
        self.recovery_report: dict[str, Any] = {}

    # ================================================================== lifecycle
    @classmethod
    def create(cls, folder: Path, name: str, dim: int, metric: str = "cosine",
               indexes: dict[str, dict] | None = None, fsync: bool = False, **extra: Any) -> "Collection":
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        folder = Path(folder)
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        config = {"name": name, "dim": dim, "metric": metric,
                  "indexes": indexes if indexes is not None else {"hnsw": {}},
                  "fsync": fsync, "snapshot_lsn": 0, "created": time.time(), **extra}
        (folder / "collection.json").write_text(json.dumps(config, indent=2))
        col = cls(folder, config)
        col._init_indexes()
        col.wal = WriteAheadLog(folder / "wal.log", fsync=fsync)
        return col

    @classmethod
    def open(cls, folder: Path, trace: Trace | None = None) -> "Collection":
        """Load the last snapshot, then replay the WAL on top. This *is* crash recovery."""
        folder = Path(folder)
        config = json.loads((folder / "collection.json").read_text())
        col = cls(folder, config)
        snap = folder / "snapshot"
        tmp = folder / "snapshot.tmp"
        if not snap.exists() and tmp.exists():
            # we crashed after removing the old snapshot but before renaming the new one
            tmp.rename(snap)
            tadd(trace, "store", "found a finished snapshot.tmp with no snapshot/ → crash during "
                 "checkpoint; promoting snapshot.tmp")
        col._init_indexes()
        if snap.exists():
            col.store = VectorStore.load(snap, col.dim)
            tadd(trace, "store", f"loaded snapshot: {col.store.count:,} slots "
                 f"({col.store.live_count:,} live, {col.store.tombstones:,} tombstones), "
                 f"covers WAL up to LSN {config['snapshot_lsn']}")
            for name, idx in col.indexes.items():
                idx.attach(col.store)
                if name == "flat":
                    continue
                if idx.load(snap):
                    tadd(trace, name, f"{name} index structure loaded from snapshot")
                else:
                    tadd(trace, name, f"no saved {name} structure → rebuilding from vectors")
                    idx.rebuild(col.store.live_slots())
            for s in col.store.live_slots():
                col.bm25.add(s, col.store.documents[s] or "")
            tadd(trace, "bm25", f"rebuilt keyword index from documents ({col.bm25.n_docs:,} docs)")

        # ---- replay the WAL
        replayed = torn = corrupt = skipped = 0
        last_lsn = config["snapshot_lsn"]
        for rec, status in WriteAheadLog.read(folder / "wal.log"):
            if status == "torn":
                torn += 1
                continue
            if status == "corrupt":
                corrupt += 1
                break
            if rec["lsn"] <= config["snapshot_lsn"]:
                skipped += 1
                continue
            if rec["op"] == "upsert":
                col._apply_upsert(rec["id"], decode_vector(rec["vector"]), rec.get("document"),
                                  rec.get("metadata"), None)
            elif rec["op"] == "delete":
                col._apply_delete(rec["id"], None)
            replayed += 1
            last_lsn = rec["lsn"]
        col.recovery_report = {"replayed": replayed, "torn_tail_records": torn,
                               "corrupt_records": corrupt, "already_in_snapshot": skipped}
        tadd(trace, "wal", f"replayed {replayed} WAL records written after the snapshot"
             + (f"; ignored {torn} torn (half-written) record at the tail -- that write never completed"
                if torn else "")
             + (f"; STOPPED at {corrupt} corrupt record mid-log" if corrupt else ""),
             **col.recovery_report)
        col.wal = WriteAheadLog(folder / "wal.log", fsync=config.get("fsync", False))
        col.wal.last_lsn = last_lsn
        if torn or corrupt:
            # rewrite the log without the broken record(s) so future appends start on a clean line
            col.checkpoint(trace)
        return col

    def _init_indexes(self) -> None:
        self.indexes = {"flat": FlatIndex(self.metric)}
        for name, params in self.config["indexes"].items():
            if name != "flat":
                self.indexes[name] = INDEX_TYPES[name](self.metric, **params)
        for idx in self.indexes.values():
            idx.attach(self.store)

    def close(self) -> None:
        if self.wal:
            self.wal.close()

    def _save_config(self) -> None:
        tmp = self.folder / "collection.json.tmp"
        tmp.write_text(json.dumps(self.config, indent=2))
        tmp.replace(self.folder / "collection.json")

    # ================================================================== writes
    def upsert(self, ids: list[str], vectors: np.ndarray, documents: list[str | None] | None = None,
               metadatas: list[dict | None] | None = None, trace: Trace | None = None) -> list[int]:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None]
        if vectors.shape[1] != self.dim:
            raise ValueError(f"vector has {vectors.shape[1]} dims, collection expects {self.dim}")
        documents = documents or [None] * len(ids)
        metadatas = metadatas or [None] * len(ids)
        slots = []
        for i, id in enumerate(ids):
            v = vectors[i]
            if self.metric == "cosine":
                norm = float(np.linalg.norm(v))
                v = normalize(v)
                tadd(trace, "store", f"'{id}': normalised vector (length {norm:.4f} → 1.0) so cosine "
                     f"similarity becomes a plain dot product")
            lsn, off = self.wal.append({"op": "upsert", "id": id, "vector": encode_vector(v),
                                        "document": documents[i], "metadata": metadatas[i]})
            tadd(trace, "wal", f"'{id}': appended to WAL as LSN {lsn} at byte offset {off:,} "
                 f"(written + flushed BEFORE touching memory → survives a crash from here on)",
                 lsn=lsn, offset=off)
            slots.append(self._apply_upsert(id, v, documents[i], metadatas[i], trace))
        return slots

    def _apply_upsert(self, id: str, v: np.ndarray, document: str | None, metadata: dict | None,
                      trace: Trace | None) -> int:
        old = self.store.id_to_slot.get(id)
        if old is not None:
            tadd(trace, "store", f"'{id}' already exists in slot {old} → an update is a delete + insert: "
                 f"tombstoning slot {old}", old_slot=old)
            self._remove_slot(old, trace)
        slot, grew = self.store.append(id, v, document, metadata)
        tadd(trace, "store", f"'{id}': written to slot {slot}"
             + (f" (matrix was full → doubled capacity to {self.store.capacity:,} rows)" if grew else ""),
             slot=slot, capacity=self.store.capacity)
        self.bm25.add(slot, document or "", trace)
        for name, idx in self.indexes.items():
            if name != "flat":
                idx.add(slot, trace)
        return slot

    def delete(self, ids: list[str], trace: Trace | None = None) -> int:
        n = 0
        for id in ids:
            if id not in self.store.id_to_slot:
                tadd(trace, "store", f"'{id}': not found, nothing to delete")
                continue
            lsn, off = self.wal.append({"op": "delete", "id": id})
            tadd(trace, "wal", f"'{id}': delete logged as LSN {lsn} at byte offset {off:,}", lsn=lsn)
            self._apply_delete(id, trace)
            n += 1
        self._maybe_compact(trace)
        return n

    def _apply_delete(self, id: str, trace: Trace | None) -> None:
        slot = self.store.id_to_slot.get(id)
        if slot is not None:
            self._remove_slot(slot, trace)

    def _remove_slot(self, slot: int, trace: Trace | None) -> None:
        self.bm25.remove(slot, self.store.documents[slot], trace)
        self.store.tombstone(slot)
        for name, idx in self.indexes.items():
            if name != "flat":
                idx.remove(slot, trace)
        tadd(trace, "store", f"slot {slot} tombstoned: its row and graph node stay (other nodes route "
             f"through it) but it can never be returned. Space is reclaimed by compaction. "
             f"Tombstones now: {self.store.tombstones:,}", slot=slot, tombstones=self.store.tombstones)

    def _maybe_compact(self, trace: Trace | None, ratio: float = 0.25, minimum: int = 500) -> None:
        t = self.store.tombstones
        if t >= minimum and t / max(1, self.store.count) >= ratio:
            tadd(trace, "store", f"{t:,} tombstones ≥ {ratio:.0%} of slots → auto-compacting")
            self.compact(trace)

    # ================================================================== reads
    def get(self, id: str, include_vector: bool = False) -> dict[str, Any] | None:
        slot = self.store.id_to_slot.get(id)
        if slot is None:
            return None
        return self._record(slot, include_vector)

    def _record(self, slot: int, include_vector: bool = False) -> dict[str, Any]:
        r = {"id": self.store.ids[slot], "slot": slot, "document": self.store.documents[slot],
             "metadata": self.store.metadatas[slot]}
        if include_vector:
            r["vector"] = self.store.vectors[slot].tolist()
        return r

    def ensure_index(self, name: str, trace: Trace | None = None, persist: bool = False, **params: Any) -> Index:
        """Build an extra index on demand (e.g. IVF for the benchmark).

        persist=False keeps it in memory only (it's dropped on restart); persist=True records it in
        collection.json so it is kept up to date and saved with every checkpoint.
        """
        if name not in self.indexes:
            idx = INDEX_TYPES[name](self.metric, **params)
            idx.attach(self.store)
            t0 = time.perf_counter()
            tadd(trace, name, f"building {name} index over {self.store.live_count:,} vectors…")
            idx.rebuild(self.store.live_slots(), trace)
            tadd(trace, name, f"built in {time.perf_counter() - t0:.1f}s")
            self.indexes[name] = idx
            if persist:
                self.config["indexes"][name] = params
                self._save_config()
        return self.indexes[name]

    def query(self, vector: np.ndarray | None = None, text: str | None = None, k: int = 10,
              where: dict | None = None, mode: str = "vector", index: str | None = None,
              trace: Trace | None = None, **search_params: Any) -> list[dict[str, Any]]:
        """Find the k best matches.

        mode: "vector"  -- nearest neighbours of `vector`
              "keyword" -- BM25 over `text`
              "hybrid"  -- both, merged with Reciprocal Rank Fusion
        index: which ANN index to use for the vector part (default: the first non-flat one)
        where: metadata filter (see filters.py)
        """
        n = self.store.count
        allowed = build_mask(self.store.metadatas, self.store.deleted, n, where)
        if trace is not None:
            tadd(trace, "filter", f"eligible slots: {int(allowed.sum()):,} of {n:,} "
                 f"({self.store.tombstones:,} tombstoned" + (f", filter {json.dumps(where)}" if where else "")
                 + ")", eligible=int(allowed.sum()), total=n)
        use_mask = allowed if (where or self.store.tombstones) else None
        index_name = index or next((k for k in self.indexes if k != "flat"), "flat")
        if index_name not in self.indexes:
            self.ensure_index(index_name, trace)

        vec_hits: list[tuple[float, int]] = []
        kw_hits: list[tuple[float, int]] = []
        fetch = k if mode == "vector" else max(k * 4, 20)
        if mode in ("vector", "hybrid"):
            if vector is None:
                raise ValueError("vector search needs a query vector")
            q = np.asarray(vector, dtype=np.float32)
            if self.metric == "cosine":
                q = normalize(q)
            tadd(trace, "query", f"vector search via '{index_name}' index for top {fetch}")
            vec_hits = self.indexes[index_name].search(q, fetch, use_mask, trace, **search_params)
        if mode in ("keyword", "hybrid"):
            if not text:
                raise ValueError("keyword search needs query text")
            tadd(trace, "query", f"keyword (BM25) search for top {fetch}")
            kw_hits = self.bm25.search(text, fetch, allowed, trace)

        vec_rank = {s: r for r, (_, s) in enumerate(vec_hits, 1)}
        kw_rank = {s: r for r, (_, s) in enumerate(kw_hits, 1)}
        vec_score = {s: to_similarity(d, self.metric) for d, s in vec_hits}
        kw_score = {s: sc for sc, s in kw_hits}

        if mode == "vector":
            ranked = [(vec_score[s], s) for _, s in vec_hits]
        elif mode == "keyword":
            ranked = kw_hits
        else:
            ranked = reciprocal_rank_fusion([[s for _, s in vec_hits], [s for _, s in kw_hits]])
            both = len(set(vec_rank) & set(kw_rank))
            tadd(trace, "fusion", f"Reciprocal Rank Fusion of {len(vec_hits)} vector + {len(kw_hits)} keyword "
                 f"results ({both} appear in both lists): score = Σ 1/(60 + rank)")
        out = []
        for score, s in ranked[:k]:
            r = self._record(s)
            r.update(score=round(float(score), 5), vector_rank=vec_rank.get(s), keyword_rank=kw_rank.get(s),
                     vector_score=round(float(vec_score[s]), 5) if s in vec_score else None,
                     keyword_score=round(float(kw_score[s]), 4) if s in kw_score else None)
            out.append(r)
        tadd(trace, "query", f"returning {len(out)} results")
        return out

    # ================================================================== maintenance
    def checkpoint(self, trace: Trace | None = None) -> None:
        """Write a full snapshot, then truncate the WAL (its contents are now in the snapshot).

        Order matters for crash safety:
          1. write everything into snapshot.tmp/
          2. swap it in for snapshot/
          3. record the covered LSN in collection.json
          4. only then empty the WAL
        A crash at any point leaves either the old snapshot + full WAL, or the
        new snapshot + a WAL whose records it already covers (skipped on replay).
        """
        t0 = time.perf_counter()
        tmp = self.folder / "snapshot.tmp"
        snap = self.folder / "snapshot"
        if tmp.exists():
            shutil.rmtree(tmp)
        self.store.save(tmp)
        for name, idx in self.indexes.items():
            if name != "flat":
                idx.save(tmp)
        if snap.exists():
            shutil.rmtree(snap)
        tmp.rename(snap)
        wal_bytes = self.wal.size_bytes()
        self.config["snapshot_lsn"] = self.wal.last_lsn
        self._save_config()
        self.wal.truncate()
        tadd(trace, "store", f"checkpoint: snapshot written ({self.store.count:,} slots, "
             f"{self.store.nbytes() / 1e6:.1f} MB of vectors) covering LSN ≤ {self.wal.last_lsn}; "
             f"WAL truncated from {wal_bytes:,} bytes to 0 ({(time.perf_counter() - t0) * 1000:.0f} ms)")

    def compact(self, trace: Trace | None = None) -> dict[str, int]:
        """Physically drop tombstoned rows, renumber slots, rebuild indexes.

        This is the vector-DB equivalent of Postgres VACUUM FULL or a Lucene
        segment merge. It's expensive (a full index rebuild), which is why
        databases batch it instead of doing it on every delete.
        """
        t0 = time.perf_counter()
        old = self.store
        live = old.live_slots()
        new = VectorStore(self.dim, capacity=max(1024, 1 << (max(len(live), 1) - 1).bit_length()))
        for s in live:
            new.append(old.ids[s], old.vectors[s], old.documents[s], old.metadatas[s])
        removed = old.count - len(live)
        self.store = new
        self.bm25 = BM25Index()
        for s in range(new.count):
            self.bm25.add(s, new.documents[s] or "")
        for name, idx in self.indexes.items():
            idx.attach(new)
            if name != "flat":
                idx.rebuild(list(range(new.count)))
        tadd(trace, "store", f"compaction: dropped {removed:,} tombstoned rows, renumbered {len(live):,} live "
             f"rows into slots 0..{len(live) - 1}, rebuilt all indexes "
             f"({time.perf_counter() - t0:.1f}s)", removed=removed, live=len(live))
        self.checkpoint(trace)
        return {"removed": removed, "live": len(live)}

    # ================================================================== introspection
    def facet(self, field: str, limit: int = 50) -> list[tuple[Any, int]]:
        from collections import Counter
        c: Counter = Counter()
        for s in self.store.id_to_slot.values():
            v = self.store.metadatas[s].get(field)
            if isinstance(v, list):
                c.update(v)
            elif v is not None:
                c[v] += 1
        return c.most_common(limit)

    def stats(self) -> dict[str, Any]:
        return {
            "name": self.name, "dim": self.dim, "metric": self.metric,
            "slots": self.store.count, "live": self.store.live_count, "tombstones": self.store.tombstones,
            "capacity": self.store.capacity, "vector_mb": round(self.store.nbytes() / 1e6, 2),
            "wal_bytes": self.wal.size_bytes() if self.wal else 0,
            "wal_last_lsn": self.wal.last_lsn if self.wal else 0,
            "snapshot_lsn": self.config.get("snapshot_lsn", 0),
            "indexes": {name: idx.stats() for name, idx in self.indexes.items()},
            "bm25": self.bm25.stats(),
            "recovery": self.recovery_report,
            "embedder": self.config.get("embedder"),
        }

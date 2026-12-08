# VibingVectors — the plan

> Goal: a vector database and a RAG pipeline **built from scratch, in plain readable
> Python**, loaded with NHTSA's vehicle recall data, that *shows its work* on every
> operation — so you can watch what an insert, a search, a delete or a crash
> recovery actually does inside the database.

This document is the design. [`LEARN.md`](LEARN.md) is the guided tour (read that
one first if you just want to learn). The [`README`](../README.md) has the commands.

---

## 1. What we are building, in one picture

```
                         ┌────────────────────────── INGEST (once) ──────────────────────────┐
 data/*.zip  ──parse──▶  Recall records ──chunk──▶ text chunks ──embed──▶ 384-d vectors ──upsert──▶ VectorDB
 (NHTSA flat files)      (1 per campaign)          (+ metadata)          (MiniLM ONNX)                  │
                         └───────────────────────────────────────────────────────────────────┘       │
                                                                                                      ▼
                         ┌────────────────────────── ASK (every question) ───────────────────────────────┐
 "Do 2017 Honda CR-Vs ──▶ query understanding ──▶ embed ──▶ search (HNSW / IVF / flat, + filters,   ──▶ prompt ──▶ LLM ──▶ answer
  have airbag recalls?"   (pull out make/year      query     + optional BM25 hybrid)                     builder   (any chat  with
                           as metadata filters)                                                                    model or offline) [1][2] cites
                         └────────────────────────────────────────────────────────────────────────────────┘
```

Every arrow above is a function you can read, and every box emits a **trace** — a
list of human-readable steps with numbers attached — that the web UI renders.

## 2. Why build the database ourselves instead of using Chroma/Qdrant/pgvector?

Because the point is to *see inside*. Real vector DBs are excellent, but their
interesting parts (the graph index, the write-ahead log, tombstones, compaction)
are in Rust/C++ and invisible. Ours does the same things the same way, at a
smaller scale, in ~2k lines of Python + numpy. When you understand ours, the docs
for the real ones will read like a description of things you already know.

| Concept | Where it lives here | The real-world equivalent |
|---|---|---|
| Embedding model | `embeddings/minilm.py` | OpenAI/Voyage/Cohere embeddings, sentence-transformers |
| Exact (brute force) search | `vectordb/index/flat.py` | FAISS `IndexFlat`, pgvector without an index |
| Clustered search (IVF) | `vectordb/index/ivf.py` | FAISS `IndexIVFFlat`, pgvector `ivfflat` |
| Graph search (HNSW) | `vectordb/index/hnsw.py` | hnswlib, Qdrant, Weaviate, pgvector `hnsw`, Chroma |
| Keyword search (BM25) | `vectordb/bm25.py` | Elasticsearch/OpenSearch, Postgres FTS |
| Hybrid fusion (RRF) | `vectordb/collection.py` | Weaviate/Qdrant/OpenSearch hybrid queries |
| Metadata filtering | `vectordb/filters.py` | Chroma `where=`, Qdrant payload filters |
| Write-ahead log | `vectordb/wal.py` | Postgres WAL, Qdrant WAL, Milvus log broker |
| Snapshots/checkpoints | `vectordb/storage.py` | Qdrant snapshots, LanceDB fragments |
| Tombstones + compaction | `collection.delete` / `collection.compact` | Lucene/Elastic segment merges, Qdrant optimizers |

## 3. The data: NHTSA recalls

`data/` holds NHTSA's recall exports. What we use:

| File | What it is | How we use it |
|---|---|---|
| `FLAT_RCL_PRE_2010.zip`, `FLAT_RCL_POST_2010.zip` | One row **per (campaign × make × model × year)**, 29 tab-separated fields (see `RCL.txt`). ~330k rows, ~30.5k unique campaigns. | The core corpus. Rows are **grouped by `CAMPNO`** into one *Recall* record carrying every affected make/model/year. |
| `FLAT_RCL_Qrtly_Rpts.zip` | Quarterly remedy-progress reports (involved / remedied). | Joined in as metadata: latest **completion rate** per recall. |
| `RCL_FROM_*.zip` (CSV) | List of owner-letter/notice documents per recall with a 1-line summary. | Joined in as metadata: names of the communication documents. |
| `FLAT_RCL_Annual_Rpts.zip` | Annual remedy reports. | Not needed (quarterly is a superset for our purposes). |
| `Recall_Communications.pdf` (187 MB) | Scanned owner letters. | **Skipped on purpose** — PDF OCR is its own project; the flat files already hold the defect/consequence/remedy text. Mentioned in LEARN.md as "how you'd extend this". |

### Why group rows by campaign?

The flat file repeats the same defect text for every model-year (a Takata airbag
recall has hundreds of rows with identical text). Embedding each row would put
hundreds of identical vectors in the DB, and a search would return the same recall
10 times. Grouping first is the single most important data-prep decision — a
lesson that generalises: **clean and de-duplicate before you embed**.

### Chunking

A Recall becomes **chunks** — the unit that gets a vector:

* `problem` chunk = header + defect summary + consequence summary
* `remedy` chunk = header + corrective action

The **header** ("Recall 15V320000 · TAKATA airbag · HONDA ACCORD 2001–2007, CIVIC
2001–2005 …") is prepended to every chunk so each chunk is meaningful on its own
— otherwise "the inflator may rupture" has no idea which car it's about. Texts
longer than the model's window (MiniLM truncates at 256 tokens) are split into
overlapping windows. Both are standard techniques ("contextual chunk headers",
"sliding-window chunking").

Every chunk carries **metadata**: campaign number, makes, models, years
(min/max + list), component, manufacturer, report date, units affected, recall
type (vehicle/equipment/tire/child seat), do-not-drive / park-outside advisories,
completion rate. Metadata powers filtered search ("only FORD, only 2015+").

## 4. The vector database (`vibingvectors/vectordb/`)

### 4.1 Data model

```
VectorDB (a folder on disk)
 └── Collection "recalls"          dim=384, metric=cosine
      ├── VectorStore              one big float32 matrix, row = "slot"; id↔slot maps; documents + metadata
      ├── Index (one of)           Flat | IVF | HNSW   — finds nearest slots fast
      ├── BM25 index               word → postings, for keyword + hybrid search
      ├── tombstones               slots that are deleted but not yet physically removed
      └── WAL                      append-only log of every upsert/delete since the last snapshot
```

### 4.2 Operations and what happens inside (each is traced)

**Upsert (insert or update)**
1. Validate & L2-normalise the vector (so cosine similarity = dot product).
2. **Append to the WAL first** (and flush) — durability before anything else.
3. If the id already exists → tombstone the old slot (an update is delete+insert).
4. Write vector/document/metadata into the next free slot (matrix grows by doubling).
5. Add the slot to the BM25 inverted index.
6. Add the slot to the ANN index — for HNSW: draw a random level, greedy-descend
   from the entry point, run a beam search per layer, choose neighbours with the
   diversity heuristic, add bidirectional edges, prune over-full neighbour lists.

**Query**
1. Normalise the query vector.
2. Pick a search strategy: vector, keyword (BM25), or hybrid (both, fused with
   Reciprocal Rank Fusion).
3. Apply the metadata filter — *pre-filter* (flat: mask before scoring),
   *in-graph filter* (HNSW: traverse everything, only admit matching nodes to
   results), or *post-filter with oversampling* (IVF). The trade-offs are the
   lesson.
4. Skip tombstoned slots.
5. Return top-k with scores, documents, metadata, and the trace (nodes visited,
   distances computed, per-layer path for HNSW, clusters probed for IVF).

**Delete**
1. Append a delete record to the WAL.
2. Tombstone the slot: it stays in the HNSW graph (still useful as a stepping stone
   for navigation!) but is never returned. Removed from BM25 immediately.
3. When tombstones exceed a threshold → **compaction**: rebuild matrix + index
   without the dead slots. This is exactly why real DBs have "optimizers" /
   "segment merges" / `VACUUM`.

**Snapshot + recovery**
* `checkpoint()` writes the matrix (`.npy`), metadata, and the serialised index,
  then truncates the WAL.
* On open: load the latest snapshot, then **replay the WAL** to re-apply anything
  written after it. The CLI has a `crash-test` that kills a write mid-stream and
  shows recovery.

### 4.3 The three indexes (and why there are three)

| | Flat | IVF | HNSW |
|---|---|---|---|
| Idea | Compare with every vector | k-means into `nlist` clusters; only search the `nprobe` closest clusters | Multi-layer "small world" graph; greedy walk toward the query |
| Recall | 100% (it's the ground truth) | tunable by `nprobe` | tunable by `ef_search` |
| Query cost | O(N) | ~O(N·nprobe/nlist) | ~O(log N) |
| Insert cost | O(1) | O(nlist) (needs training first) | O(log N)·ef_construction |
| Delete | trivial | trivial | tombstone + compaction |
| Lesson | "the baseline everyone measures against" | "partition the space" | "navigate a graph" — what almost every production vector DB uses |

`vv bench` measures recall@10 and latency for all three on the real data so the
trade-off is concrete, not theoretical.

## 5. Embeddings (`vibingvectors/embeddings/`)

* **MiniLM-L6-v2 (default)** — a real 384-dimensional sentence-embedding model,
  run through ONNX Runtime. The code does the steps a library would hide:
  tokenise → transformer → **mean-pool** token vectors (masking padding) →
  **L2-normalise**. The UI's "Embed" tab shows the tokens and the vector.
  Downloaded once from Hugging Face (~90 MB) into the HF cache.
* **Hashing embedder (fallback / tests)** — the "hashing trick": hash each word
  and bigram into one of 384 buckets. No model, no download, deterministic. It
  captures *word overlap*, not *meaning* — which makes it a perfect foil for
  showing what a real model adds ("brakes" vs "stopping distance").

## 6. RAG (`vibingvectors/rag/`)

1. **Query understanding** ("self-querying"): pull years and makes out of the
   question with rules + the collection's known makes, and turn them into a
   metadata filter. *"2017 honda cr-v airbag"* → `{"makes": {"$contains": "HONDA"},
   "year_min": {"$lte": 2017}, "year_max": {"$gte": 2017}}` + query text.
2. **Retrieve** top-k chunks (hybrid by default), **de-duplicate by campaign**,
   keep the best chunk(s) per recall.
3. **Build the prompt**: system instructions (answer only from sources, cite as
   [n], say when the sources don't answer) + numbered source blocks.
4. **Generate**:
   * **Any chat model** over plain HTTP (`llm.py`), streaming: OpenAI-style
     `/chat/completions` (Ollama, LM Studio, llama.cpp, vLLM, OpenAI, OpenRouter…) or
     Anthropic-style `/messages`. Chosen by CLI flags / UI settings, `VV_LLM_*` env vars,
     `vvdb/llm.json`, or auto-detection of a local server or a provider key.
   * **Offline mode** otherwise: no LLM; returns an extractive answer from the top
     sources *and* the exact prompt that would have been sent, so the pipeline is
     fully inspectable without an account.
5. Return every intermediate artefact (filter, query vector preview, hits with
   scores, prompt, answer, timings) — the UI shows them as a pipeline.

## 7. Interfaces

* **CLI** — `python -m vibingvectors <cmd>`: `ingest`, `stats`, `search`, `ask`,
  `insert`, `delete`, `get`, `compact`, `checkpoint`, `bench`, `tour`,
  `crash-test`, `serve`.
* **Web UI** — `python -m vibingvectors serve` → http://127.0.0.1:8000. Tabs:
  1. *Embed* — text → tokens → vector (+ similarity between two texts)
  2. *Search* — vector / keyword / hybrid, filters, index choice; results + trace
     + a 2-D map (PCA) of the neighbourhood
  3. *Ask (RAG)* — the full pipeline, stage by stage
  4. *Write* — insert a made-up recall, update it, delete it; watch WAL / slots /
     graph edges change
  5. *Inside HNSW* — the layered graph, with the search path for your query
     animated layer by layer
  6. *Storage* — WAL tail, snapshot info, tombstones, compaction button
  7. *Benchmark* — flat vs IVF vs HNSW: recall vs latency

## 8. Scale & performance expectations

~30.5k recalls → ~65k chunks × 384 floats × 4 bytes ≈ **100 MB** of vectors.
Embedding on CPU: a few minutes. HNSW build in Python: a few minutes (it's the
slow part; that's fine and honest — real DBs do it in native code). `--since` and
`--limit` flags make a quick demo DB in under a minute.

## 9. Testing

`pytest` covers: distance math, HNSW recall vs exact search (≥ 0.95 on random
data), IVF correctness, deletes never returned, update semantics, WAL replay after
a simulated crash, snapshot round-trip, filters, BM25, RRF, the NHTSA parser
(grouping, quarterly join), chunking, and the RAG pipeline in offline mode.

## 10. Deliberately out of scope

* PDF/OCR of `Recall_Communications.pdf`.
* Product quantisation / disk-resident indexes (described in LEARN.md as next steps).
* Multi-user concurrency / distributed sharding (also described, not built).

# VibingVectors

A **vector database and RAG pipeline built from scratch** in readable Python + numpy,
loaded with every NHTSA vehicle recall since 1966, with a web UI that shows what
happens *inside* the database on every insert, search, delete and crash recovery.

Built to learn from: every operation returns a step-by-step trace, and the code is
written to be read top to bottom.

* 📘 **[docs/LEARN.md](docs/LEARN.md)**: the guided tour of the concepts. Start here.
* 🗺️ **[docs/PLAN.md](docs/PLAN.md)**: the design and the reasoning behind it.

## What's inside

| | |
|---|---|
| **Vector DB** (`vibingvectors/vectordb/`) | HNSW, IVF and flat indexes · write-ahead log with checksums + crash recovery · snapshots · tombstones + compaction · Mongo-style metadata filters · BM25 keyword search · hybrid search with Reciprocal Rank Fusion |
| **Embeddings** (`embeddings.py`) | all-MiniLM-L6-v2 run through ONNX Runtime with tokenise/pool/normalise done by hand · a toy "hashing" embedder for comparison |
| **Data** (`nhtsa.py`) | 330k flat-file rows → 30.5k recalls (grouped by campaign) → 60k chunks with context headers and metadata; joins quarterly remedy-completion reports and owner-letter documents |
| **RAG** (`rag.py`) | self-querying filters (make/model/year from the question) with relaxation · hybrid retrieval · de-dup · cited prompt · Claude (`claude-opus-5-5`) or offline extractive mode |
| **UI** (`server.py`, `static/`) | 8 tabs: Overview · Embed · Search · Ask (RAG) · Insert/Delete · Inside HNSW (animated search path) · Storage (WAL) · Benchmark |
| **CLI** (`__main__.py`) | `ingest serve stats search ask get insert delete checkpoint compact bench tour crash-test` |

Measured on the full dataset: HNSW finds **99.8%** of the true top-10 neighbours while
computing distances to **~900** of 60,126 vectors (≈1.5%).

## Quick start (Windows / PowerShell)

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\pip install -r requirements.txt
```
```powershell
.venv\Scripts\python -m vibingvectors ingest
```
```powershell
.venv\Scripts\python -m vibingvectors serve
```

Then open http://127.0.0.1:8000.

* `ingest` reads `data/` (it searches the current folder and its parents, or set
  `VV_DATA_DIR`), downloads the ~90 MB embedding model once, and builds `vvdb/`.
  Full data takes ~7–8 minutes on a laptop CPU. For a quick one use
  `ingest --since 2020`.
* `data/` and `vvdb/` are git-ignored (too big for git).

Other things to try:

```powershell
.venv\Scripts\python -m vibingvectors tour
```
```powershell
.venv\Scripts\python -m vibingvectors crash-test
```
```powershell
.venv\Scripts\python -m vibingvectors ask "Are there recalls for the 2017 Honda CR-V airbags?" --show-prompt
```
```powershell
.venv\Scripts\python -m vibingvectors search 15V320000 --mode keyword
```
```powershell
.venv\Scripts\python -m vibingvectors bench
```
```powershell
.venv\Scripts\python -m pytest
```

### Turning on Claude for the "G" in RAG

Without credentials, the Ask tab runs in **offline mode**: it shows the retrieved
passages and the exact prompt an LLM would get. To have Claude write the answers,
sign in with the `ant` CLI (`ant auth login`) or set `ANTHROPIC_API_KEY`, then
restart `serve`. Requests use `claude-opus-5-5` at low effort, streaming, with the
server-side refusal fallback enabled (`fallbacks="default"`).

## Layout

```
vibingvectors/
  vectordb/            the database: read db.py → collection.py → storage.py, wal.py → index/*
    index/flat.py      exact search (the ground truth)
    index/ivf.py       k-means clusters
    index/hnsw.py      the layered graph (read the docstring!)
    bm25.py            keyword search + Reciprocal Rank Fusion
    filters.py         metadata filters
    trace.py           how operations "show their work"
  embeddings.py        text → vectors
  nhtsa.py             NHTSA files → recalls → chunks
  ingest.py            the indexing pipeline
  rag.py               the question-answering pipeline
  bench.py             recall vs speed
  server.py, static/   web UI
tests/                 pytest suite (no data or model download needed)
docs/                  LEARN.md, PLAN.md
```

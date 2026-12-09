# VibingVectors

A **vector database and RAG pipeline built from scratch** in readable Python + numpy,
loaded with NHTSA's public vehicle-safety data (every recall since 1966, plus owner
complaints, NHTSA's defect investigations, manufacturer service bulletins and crash-test
ratings), with a web UI that shows what happens *inside* the database on every insert,
search, delete and crash recovery.

Built to learn from: every operation returns a step-by-step trace, and the code is
written to be read top to bottom.

* 📘 **[docs/LEARN.md](docs/LEARN.md)**: the guided tour of the concepts. Start here.
* 🔭 **[docs/ADVANCED.md](docs/ADVANCED.md)**: the advanced dive: UMAP, HDBSCAN and Leiden clustering, and centroids, on a vibrant interactive map.
* 🗺️ **[docs/PLAN.md](docs/PLAN.md)**: the design and the reasoning behind it.

## Quickstart

You need Python 3.11+ and about 1 GB of free disk space for recalls alone, or about 6 GB with every dataset. The commands are for
Windows / PowerShell; on macOS/Linux use `.venv/bin/python` instead of `.venv\Scripts\python`.

### 1. Get the code and install

```powershell
git clone https://github.com/FourCheeseMac/VibingVectors.git
cd VibingVectors
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### 2. Download the NHTSA data into `data/`

The data is public and comes from the **Recalls** section of NHTSA's
[Datasets and APIs page](https://www.nhtsa.gov/nhtsa-datasets-and-apis) (the "flat files").
It is too big for git, so download it yourself into a folder named `data/` at the
root of the repo. Leave the files zipped: the loader reads the zips directly.

| File | Needed? | What it is |
|---|---|---|
| [`FLAT_RCL_POST_2010.zip`](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip) | **required** | recalls from 2010 onward (one row per make/model/year) |
| [`FLAT_RCL_PRE_2010.zip`](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_PRE_2010.zip) | **required** | recalls from 1966 to 2009 |
| [`RCL.txt`](https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt) | recommended | field definitions for the flat files (worth reading) |
| [`FLAT_RCL_Qrtly_Rpts.zip`](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_Qrtly_Rpts.zip) | optional | quarterly remedy reports, used for the "% of vehicles fixed" numbers |
| `RCL_FROM_<years>.zip` (e.g. [`RCL_FROM_2020_2024.zip`](https://static.nhtsa.gov/odi/ffdd/rcl/RCL_FROM_2020_2024.zip)) | optional | lists of owner letters and notices filed for each recall |

**More datasets (optional).** Each one becomes its own searchable collection. Get any you like
from the same page; `ingest` picks up whatever is in `data/`.

| File(s) | Section of the NHTSA page | What it is | Rows → documents |
|---|---|---|---|
| [`FLAT_CMPL.zip`](https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip) (380 MB) | Complaints | every owner complaint since 1995 | 2.3M → 1.6M complaints |
| [`FLAT_INV.zip`](https://static.nhtsa.gov/odi/ffdd/inv/FLAT_INV.zip) | Investigations | NHTSA's defect investigations since 1972 | 155k → 5.4k investigations |
| `TSBS_RECEIVED_<years>.zip` (e.g. [`TSBS_RECEIVED_2020-2024.zip`](https://static.nhtsa.gov/odi/ffdd/tsbs/TSBS_RECEIVED_2020-2024.zip)) | Manufacturer Communications | service bulletins, warranty extensions, over-the-air updates | 6.4M → 262k bulletins |
| `MFR_COMMS_RECEIVED_<years>.zip` | Manufacturer Communications | a 5-column "lite" copy of the same bulletins; only used if the TSBS files are missing | |
| [`Safercar_data.csv`](https://static.nhtsa.gov/nhtsa/downloads/Safercar/Safercar_data.csv) | Ratings | NCAP 5-Star crash-test ratings and safety equipment | 17k rated vehicles |

The field definitions are in [`CMPL.txt`](https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt),
[`INV.txt`](https://static.nhtsa.gov/odi/ffdd/inv/INV.txt) and [`TSBS.txt`](https://static.nhtsa.gov/odi/ffdd/tsbs/TSBS.txt).

Or download them all with one PowerShell command, run from the repo root:

```powershell
$files = "FLAT_RCL_POST_2010.zip","FLAT_RCL_PRE_2010.zip","RCL.txt","FLAT_RCL_Qrtly_Rpts.zip","RCL_FROM_2000_2004.zip","RCL_FROM_2005_2009.zip","RCL_FROM_2010_2014.zip","RCL_FROM_2015_2019.zip","RCL_FROM_2020_2024.zip","RCL_FROM_2025_2026.zip"
New-Item -ItemType Directory -Force data | Out-Null
foreach ($f in $files) { Invoke-WebRequest "https://static.nhtsa.gov/odi/ffdd/rcl/$f" -OutFile "data\$f" }
```

And the optional datasets (about 550 MB):

```powershell
Invoke-WebRequest https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip -OutFile data\FLAT_CMPL.zip
Invoke-WebRequest https://static.nhtsa.gov/odi/ffdd/inv/FLAT_INV.zip -OutFile data\FLAT_INV.zip
foreach ($y in "1995-1999","2000-2004","2005-2009","2010-2014","2015-2019","2020-2024","2025-2026") { Invoke-WebRequest "https://static.nhtsa.gov/odi/ffdd/tsbs/TSBS_RECEIVED_$y.zip" -OutFile "data\TSBS_RECEIVED_$y.zip" }
Invoke-WebRequest https://static.nhtsa.gov/nhtsa/downloads/Safercar/Safercar_data.csv -OutFile data\Safercar_data.csv
```

You should end up with:

```
VibingVectors/
  data/
    FLAT_RCL_POST_2010.zip
    FLAT_RCL_PRE_2010.zip
    FLAT_RCL_Qrtly_Rpts.zip
    RCL.txt
    RCL_FROM_*.zip
    FLAT_CMPL.zip            (optional)
    FLAT_INV.zip             (optional)
    TSBS_RECEIVED_*.zip      (optional)
    Safercar_data.csv        (optional)
  vibingvectors/
  ...
```

The tool looks for `data/` in the current folder and its parents. To keep the data
somewhere else, set `VV_DATA_DIR` to that folder (`$env:VV_DATA_DIR = "D:\nhtsa"`).

### 3. Build the database

```powershell
.venv\Scripts\python -m vibingvectors ingest
```

This loads every dataset it finds in `data/`, one collection per dataset: it groups the
rows into documents (recalls, complaints, …), splits them into chunks, turns each chunk
into a vector, and writes the database to `vvdb/`. The first run downloads the ~90 MB
embedding model. You only do this once.

Embedding runs at roughly 230 chunks a second on a laptop CPU, and that sets the time:

| Source | Default | Chunks | Time |
|---|---|---|---|
| recalls | all | 60k | ~7–8 min |
| investigations | all | 9k | ~1 min |
| ratings | all | 17k | ~1 min |
| bulletins | issued 2020 or later | 100k | ~9 min |
| complaints | received 2024 or later | 217k | ~20 min |

Some variations:

```powershell
.venv\Scripts\python -m vibingvectors ingest --source recalls          # just the recalls (the original demo)
.venv\Scripts\python -m vibingvectors ingest --source complaints --since 2022
.venv\Scripts\python -m vibingvectors ingest --source complaints --all  # all 1.6M complaints: ~2 hours
```

Re-running `ingest --source X` rebuilds only collection X.

### 4. Use it

```powershell
.venv\Scripts\python -m vibingvectors serve
```

Open **http://127.0.0.1:8000** and work through the tabs from left to right:

| Tab | Try this |
|---|---|
| **Overview** | the size of the database and how it got built |
| **Embed** | type a sentence and see the tokens and the 384 numbers it becomes |
| **Search** | `my brakes feel soft`, then switch between *vector*, *keyword* and *hybrid*, and between collections (or *all sources*) |
| **Ask (RAG)** | `Are there recalls for the 2017 Honda CR-V airbags?` and watch the filters, retrieval from every source, and the prompt |
| **Insert/Delete** | add a made-up recall, find it, delete it, and watch the write-ahead log |
| **Inside HNSW** | replay a search hopping down the graph's layers |
| **Storage** | the WAL, snapshots, compaction and a simulated crash + restart |
| **Benchmark** | speed vs accuracy for the flat, IVF and HNSW indexes |
| **Clusters** *(advanced)* | every recall on one map: zoom, filter, and drop a question on it (needs step 5) |

### 5. Advanced: build the cluster map (optional)

```powershell
.venv\Scripts\python -m vibingvectors analyze
```

About 40 seconds. This builds a kNN graph, runs UMAP, HDBSCAN and Leiden, and computes cluster centroids and names, for the
**Clusters** tab (you can also press *Build the map* inside the tab). Read [docs/ADVANCED.md](docs/ADVANCED.md) alongside it.

Prefer the terminal? `.venv\Scripts\python -m vibingvectors tour` gives a narrated
walk-through of the same ideas. Then read [docs/LEARN.md](docs/LEARN.md) alongside the UI.

With no model set up, the Ask tab runs in **offline mode** (it shows what it found and the
exact prompt an LLM would get). To have a model write the answers, local or hosted, see
[Choosing a model](#choosing-a-model-for-the-g-in-rag).

## What's inside

| | |
|---|---|
| **Vector DB** (`vibingvectors/vectordb/`) | HNSW, IVF and flat indexes · write-ahead log with checksums + crash recovery · snapshots · tombstones + compaction · Mongo-style metadata filters · BM25 keyword search · hybrid search with Reciprocal Rank Fusion |
| **Embeddings** (`embeddings.py`) | all-MiniLM-L6-v2 run through ONNX Runtime with tokenise/pool/normalise done by hand · a toy "hashing" embedder for comparison |
| **Data** (`nhtsa.py`, `sources.py`) | recalls: 330k flat-file rows → 30.5k recalls (grouped by campaign) → 60k chunks with context headers and metadata, joined with remedy-completion reports and owner letters · complaints, investigations, bulletins and crash-test ratings, one collection each, with shared metadata so one filter works everywhere |
| **RAG** (`rag.py`) | self-querying filters (make/model/year from the question) with relaxation · hybrid retrieval · federated search across collections, merged on cosine similarity (balanced or pure similarity) · de-dup · cited prompt · any chat model, local or hosted (`llm.py`: OpenAI-style `/chat/completions` or Anthropic-style `/messages`, streamed) or offline extractive mode |
| **UI** (`server.py`, `static/`) | 9 tabs: Overview · Embed · Search · Ask (RAG) · Insert/Delete · Inside HNSW (animated search path) · Storage (WAL) · Benchmark · Clusters (advanced) |
| **Clusters** (`clusters.py`) | *advanced:* exact kNN graph → UMAP (2-D map + 10-D) → HDBSCAN and Leiden → centroids, c-TF-IDF names, agreement scores; drop a query onto the map |
| **CLI** (`__main__.py`) | `ingest serve stats search ask llm get insert delete checkpoint compact bench analyze tour crash-test` |

Measured on the full dataset: HNSW finds **99.8%** of the true top-10 neighbours while
computing distances to **~900** of 60,126 vectors (≈1.5%).

## More commands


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

### Choosing a model for the "G" in RAG

Any chat model works, local or hosted. Nearly every LLM server speaks one of two HTTP
protocols, and [`llm.py`](vibingvectors/llm.py) speaks both with plain HTTP (no SDKs):

| protocol | endpoint | who speaks it |
|---|---|---|
| `openai` | `POST {base_url}/chat/completions` | Ollama, LM Studio, llama.cpp, vLLM, OpenAI, OpenRouter, Groq, … |
| `anthropic` | `POST {base_url}/messages` | Anthropic (Claude) |

**Easiest: a local model with [Ollama](https://ollama.com).** Install it, pull a model, and
start `serve`. It's detected automatically:

```powershell
ollama pull llama3.2
```
```powershell
.venv\Scripts\python -m vibingvectors serve
```

LM Studio (port 1234), a llama.cpp server (8080) and vLLM (start it with `--port 8001`)
are also auto-detected. Check what's found with:

```powershell
.venv\Scripts\python -m vibingvectors llm
```

**Or pick in the UI:** *Ask* tab → **⚙ Model settings**. Choose a preset or type any base URL,
press *Test connection* to list its models, then *Use these settings*. The panel also shows
the exact HTTP request your choice will send. Settings are saved to `vvdb/llm.json`;
API keys are never written to disk.

**Or from the command line / environment:**

```powershell
.venv\Scripts\python -m vibingvectors ask "2017 Honda CR-V airbag recalls?" --provider ollama --model llama3.2
```
```powershell
$env:VV_LLM_BASE_URL = "http://127.0.0.1:1234/v1"; $env:VV_LLM_MODEL = "qwen3-8b"
```

Hosted providers read their key from the environment: `OPENAI_API_KEY` (`--provider openai`),
`OPENROUTER_API_KEY` (`--provider openrouter`) or `ANTHROPIC_API_KEY` (`--provider anthropic`).
Any other endpoint takes `VV_LLM_API_KEY`. Which one wins: explicit flags or UI settings, then
`VV_LLM_*` environment variables, then `vvdb/llm.json`, then a detected local server,
then a provider key in the environment. With none of these set, it runs in offline mode.

No model handy? `python tests/fake_llm.py` runs a tiny fake server that speaks both
protocols, on `http://127.0.0.1:9999/v1`.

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
  nhtsa.py             NHTSA recall files → recalls → chunks
  sources.py           complaints, investigations, bulletins, crash ratings → chunks
  ingest.py            the indexing pipeline
  rag.py               the question-answering pipeline
  llm.py               talk to any chat model over plain HTTP (two protocols)
  bench.py             recall vs speed
  clusters.py          advanced: kNN graph → UMAP → HDBSCAN + Leiden → centroids
  server.py, static/   web UI
tests/                 pytest suite (no data or model download needed)
docs/                  LEARN.md, ADVANCED.md, PLAN.md
```

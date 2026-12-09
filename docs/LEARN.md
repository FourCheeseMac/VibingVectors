# Learning vector databases & RAG with VibingVectors

A guided tour. Each chapter explains one idea, points at the ~100 lines of code
that implement it, and gives you something to **try** in the web UI
(`python -m vibingvectors serve`) or the CLI. Numbers quoted here are real
measurements from this repo on the full NHTSA dataset (30,525 recalls →
60,126 chunks).

> Fastest way in: run `python -m vibingvectors tour`. It builds a tiny database
> step by step and prints what happens inside at every step. Then come back here.

---

## Chapter 1 — The problem: searching by meaning

You search for *"my brakes feel soft"*. The best answer in the data is a 1969
recall that says *"DURING VERY COLD WEATHER AN AIR INGESTION CONDITION CAN
DEVELOP IN MASTER BRAKE CYLINDER"*. Those share almost **no words**. A keyword
search (SQL `LIKE`, Elasticsearch, Ctrl-F) can't connect them; you'd have to
guess every way of saying it. (The vector search in this repo ranks that recall
#2, right behind one that literally says "spongy or soft".)

The fix: turn every piece of text into a list of numbers that represents
*what it means*, so you can compare meanings with arithmetic. That list is an
**embedding**, and a database built to store and search them is a **vector
database**.

**Try:** *Embed* tab → click the "brakes ≈ stopping power" pair. MiniLM
(a neural model) scores the pair ~0.4 similar. The hashing embedder (which only
sees spelling) scores **0.000**.

---

## Chapter 2 — Embeddings

📄 `vibingvectors/embeddings.py`

An embedding model is a neural network trained on hundreds of millions of
sentence pairs to put related texts close together and unrelated texts far
apart. Ours is **all-MiniLM-L6-v2**: 6 transformer layers, outputs **384
numbers**. What happens to one piece of text:

1. **Tokenise** — split into word-pieces: `airbag` → `air`, `##bag`. Plus
   special `[CLS]` / `[SEP]` markers.
2. **Transformer** — each token gets a 384-d vector that depends on its
   neighbours ("bank" near "river" ≠ "bank" near "loan").
3. **Mean-pool** — average the token vectors → one vector for the whole text.
4. **Normalise** — scale to length 1.

**Similarity** is measured with **cosine similarity**: the cosine of the angle
between two vectors. 1 = same direction, 0 = unrelated. Because every vector is
normalised to length 1, cosine similarity is just the **dot product** (multiply
pairwise, add up) — which is very fast to compute for thousands of vectors at once.

Three things that bite people in real projects, all visible here:

* **Same model for documents and queries.** Vectors from two different models
  live in unrelated spaces; comparing them is meaningless. (That's why
  `collection.json` records which embedder built the collection.)
* **Truncation.** MiniLM reads at most 256 word-pieces. Anything after is
  silently ignored. The Embed tab warns when that happens; the chunker
  (Chapter 9) exists partly to avoid it.
* **Dimensions are not features.** Dimension 17 doesn't mean "brakes". Meaning
  is spread across all 384; only *distances* are meaningful.

**Try:** paste a long recall into the Embed tab and look for the TRUNCATED
warning. Compare `"tire"` vs `"tyre"`, then `"air bag"` vs `"airbag"` in both
embedders.

---

## Chapter 3 — Storing vectors

📄 `vibingvectors/vectordb/storage.py`

Underneath, the vectors are one big `float32` matrix: row = **slot**, 384
columns. 60,126 × 384 × 4 bytes = **92 MB**. Next to it: the ids, the original
text, and **metadata** (make, years, component…) per slot.

Why slot numbers instead of ids? Every index (graph, clusters, keyword
postings) refers to vectors by row number — integers are small and fast. A map
`id → slot` translates.

The matrix **doubles** when full (like a Python list), so appends are cheap on
average. Watch for "matrix was full → doubled capacity" in insert traces.

---

## Chapter 4 — Finding the nearest neighbours, the slow way

📄 `vibingvectors/vectordb/index/flat.py`

"Which stored vectors are closest to the query?" The obvious answer: compute
the distance to **every** vector and keep the k smallest. That's the **flat**
index. It's exact — it's the ground truth everything else is measured against.

Cost: one dot product per stored vector. Here that's 60,126 × 384 ≈ 23 million
multiply-adds per query: **~13 ms** with numpy. Fine for us! But at 100 million
vectors it's 38 billion multiply-adds and 150 GB of RAM *per query's scan*.
That's why approximate indexes exist.

**Try:** *Search* tab, index = **Flat**. The trace says "computed 60,126
distances".

---

## Chapter 5 — Approximate nearest neighbours (ANN)

Give up a sliver of accuracy, skip most of the work. Two classic strategies:

### 5a. IVF — partition the space into clusters
📄 `vibingvectors/vectordb/index/ivf.py`

Run **k-means** to find `nlist` cluster centres (we use ~4·√N ≈ 980). File
every vector under its nearest centre. To search: compare the query with the
980 centres, open only the `nprobe` closest clusters, scan just those.

The catch: a true neighbour can sit just across a cluster border, in a cluster
you didn't open. More `nprobe` = better recall, more work. IVF also needs a
**training** step (k-means) before it can file anything — which is why
pgvector tells you to create `ivfflat` indexes *after* loading data.

### 5b. HNSW — navigate a graph
📄 `vibingvectors/vectordb/index/hnsw.py` (read the docstring at the top)

Every vector is a node connected to ~16–32 of its neighbours. Search = start
somewhere, repeatedly hop to whichever neighbour is closer to the query, stop
when no neighbour is closer. Because the graph is a "small world", you get there
in few hops.

The **hierarchy** is a skip list: each node draws a random top layer (most
only layer 0; ~1/16 reach layer 1; ~1/256 layer 2…). Our graph has
**60,126 → 3,816 → 224 → 12 → 2** nodes per layer. Upper layers are sparse
"express lanes": greedy hops there cross the whole space in a couple of jumps,
then each lower layer refines.

Inserting = searching for the new node's neighbours, then linking to them.
Two subtleties worth reading in the code:

* **The neighbour-selection heuristic** (`_select_neighbors`): don't just link
  to the 16 closest — skip a candidate if it's closer to an already-chosen
  neighbour than to the new node. This keeps links pointing in *diverse
  directions*, so the graph doesn't fragment into cliques.
* **Pruning:** linking is two-way, so a popular node can exceed its link
  budget; it then re-runs the heuristic on its own list and drops the worst.

Knobs: `M` (links per node), `ef_construction` (search width while building),
`ef_search` (search width while querying — the one you tune live).

### 5c. The trade-off, measured (`python -m vibingvectors bench`)

| index | setting | recall@10 | distance computations |
|---|---|---|---|
| flat | exact | 100% | 60,126 |
| HNSW | ef_search=8 | 98.4% | 290 |
| HNSW | ef_search=64 | 99.8% | 896 |
| HNSW | ef_search=128 | 100% | 1,543 |
| IVF | nprobe=1 | 66.8% | 1,065 |
| IVF | nprobe=8 | 93.4% | 1,610 |
| IVF | nprobe=32 | 97.4% | 3,352 |

HNSW finds 99.8% of the true top-10 while looking at **1.5%** of the data.
That's why nearly every production vector DB defaults to HNSW. (IVF wins on
memory and build time, and pairs well with compression — Chapter 11.)

*Honest note:* in **milliseconds**, our pure-Python HNSW (~0.8 ms) vs numpy flat
(~13 ms) understates the gap, because every graph hop pays Python interpreter
overhead while flat is one optimised matrix multiply. The *distance
computations* column is the algorithmic truth, and it's what dominates at
millions of vectors.

**Try:**
* *Inside HNSW* tab → "Trace the search". Watch the greedy walk on each layer
  and the beam search on layer 0 light up.
* *Search* tab, HNSW, drag `ef_search` down to 4 and search again. The "recall vs exact"
  pill may drop below 100% and results get an "≈ approx" badge.
* *Benchmark* tab → Run.

---

## Chapter 6 — Writes, durability, deletes

📄 `vibingvectors/vectordb/wal.py`, `collection.py` (`upsert`, `delete`,
`checkpoint`, `compact`, `open`)

### The write-ahead log (WAL)
The rule: **log the change before you make it.** Every upsert/delete is
appended (and flushed) to `wal.log` *before* the in-memory structures change.
If the process dies a microsecond later, the change is on disk and will be
re-applied on restart.

Each record gets an **LSN** (log sequence number, always increasing) and a
**CRC32 checksum**. If the power fails mid-write, the last line is half-written
— a *torn write*. On replay the checksum fails, and since it's the *last* line
we know that write never completed, so we drop it. A bad checksum in the
*middle* would be real corruption, so we stop.

`fsync`: `flush()` hands bytes to the OS; only `fsync()` forces them onto the
physical disk. It's slow (ms), so databases make it configurable — we default
it off for fast bulk loading (`fsync=True` per collection for safety).

### Snapshots (checkpoints) and recovery
Replaying a 60k-record log on every start would be slow, so periodically we
write a **snapshot** (matrix + metadata + serialised graph) and truncate the
log. Recovery = load the latest snapshot + replay only the log records with
LSN > snapshot's LSN. The order of operations in `checkpoint()` is chosen so a
crash at *any* point is recoverable (read its docstring).

### Updates and deletes
* **Update = delete + insert.** Vector DBs almost never modify in place: the old
  slot is tombstoned, the new version gets a fresh slot (and fresh graph links).
* **Delete = tombstone.** Removing a node from an HNSW graph could cut the only
  path between two regions. So the node stays in the graph, still routing
  searches, but is flagged "never return me". Our search passes an `allowed`
  mask that excludes tombstones.
* **Compaction** eventually rebuilds everything without tombstones (renumbering
  slots). Expensive — a full graph rebuild — so it's batched: we auto-compact
  at 25% tombstones. Real systems call this *vacuum*, *optimise*, or
  *segment merge*.

**Try:**
* `python -m vibingvectors crash-test` — writes, "pulls the plug" mid-record,
  recovers.
* *Insert / Delete* tab: insert the demo recall, read the trace (WAL first!),
  insert again (update → tombstone), delete. Then *Storage* tab → see the WAL
  records → **Simulate restart** → the trace shows them replayed.

---

## Chapter 7 — Metadata filtering

📄 `vibingvectors/vectordb/filters.py` + each index's `search()`

Embeddings are fuzzy by design: *"2016 Civic"* and *"2008 Civic"* are nearly
the same vector. If you meant 2016, you need a **hard filter**:
`{"years": {"$contains": 2016}}`. *How* an index applies a filter is a real
design choice:

| strategy | how | good | bad | here |
|---|---|---|---|---|
| **pre-filter** | find matching rows first, then search only those | always k results, exact | needs a scan; can't use the ANN structure | Flat |
| **post-filter** | ANN search, then drop non-matching results | fast | strict filter → too few results | IVF (we widen `nprobe` and retry) |
| **in-graph filter** | traverse the whole graph, but only admit matching nodes to results | uses the index, full k | very strict filters → explores most of the graph | HNSW |

**Try:** *Search* tab, filter `{"makes": {"$contains": "TESLA"}}`, HNSW. The
trace's "distance computations" jumps compared with no filter — the graph walk
has to go further to collect enough Teslas.

---

## Chapter 8 — Keyword search and hybrid search

📄 `vibingvectors/vectordb/bm25.py`

Vectors are bad at **exact tokens**: recall numbers (`15V320000`), part
numbers, rare model names. Classic keyword search nails those. **BM25** scores a
document higher when the query word is frequent in *it*, rare in the
*collection* (IDF), and the document isn't just long. The data structure is an
**inverted index**: word → {slot: count}.

**Hybrid search** runs both and merges. You can't add a cosine of 0.6 to a BM25
score of 14 — different scales — so we use **Reciprocal Rank Fusion**: each list
gives a document `1/(60 + rank)`; sum, sort. Things near the top of both lists
win.

**Try:** search `15V320000` in Vector mode (meh — the model has no idea what
that string means), then Keyword (exact hit at #1), then Hybrid. Then search
"car won't stop" in Keyword vs Vector.

---

## Chapter 9 — RAG

📄 `vibingvectors/rag.py`, `vibingvectors/nhtsa.py`

**Retrieval-Augmented Generation**: search your data, paste the results into
the LLM's prompt, have it answer *from those sources*. Why not just ask the
LLM? It doesn't know recalls filed after its training, can't cite, and will
invent plausible recall numbers. Why not fine-tune it on the data? Data changes
daily, you lose citations, and you can't easily delete a fact from a model's
weights.

### Indexing time (once): where most of the quality is decided
1. **Group rows by campaign.** The flat file has one row per make/model/year
   with the same text repeated. Embedding rows would store the Takata text
   hundreds of times and every search would return it ten times.
   330,751 rows → 30,525 recalls.
2. **Chunk.** Each recall → a *problem* chunk (defect + consequence) and a
   *remedy* chunk. Focused chunks get sharper vectors, and "what's wrong" vs
   "how is it fixed" are different questions.
3. **Contextual header** on every chunk ("Recall 15V320000 … HONDA: ACCORD
   2001–2007 … Component: AIR BAGS"). A chunk retrieved on its own must still
   say what it's about.
4. **Windows** for long text (≤120 words, 25 overlap) so nothing is truncated
   past the model's 256-token limit.
5. **Metadata** for filtering: makes, models, years, component, dates,
   do-not-drive, completion rate (joined from quarterly reports).

### Query time (every question)
1. **Understand** ("self-querying"): pull makes/models/years out of the
   question with rules → metadata filter. If a filter matches nothing, *relax*
   it (drop model, then year) instead of answering from zero sources.
   (Fun bug found while building: "ARE" is a real make — truck caps — so "Are
   there recalls…" was filtering to ARE. Fixed with a stop-list.)
2. **Embed** the question with the same model.
3. **Retrieve** (hybrid by default) → **de-duplicate** by recall.
4. **Build the prompt**: rules ("only use the sources, cite as [n], say if
   they don't answer") + numbered sources + question.
5. **Generate**: send the prompt to **any chat model** and stream the answer back.
   With no model, **offline mode** returns the top passages and the exact prompt.

### More than one source: federated retrieval
📄 `vibingvectors/sources.py`, `Retriever` in `vibingvectors/rag.py`

Recalls are only one of NHTSA's datasets, and each one answers a different question:

| collection | one document is… | answers | trust |
|---|---|---|---|
| `recalls` | a recall campaign | "is there a recall, and what's the fix?" | official |
| `investigations` | an NHTSA defect probe (PE, EA, RQ, DP…) | "is the government looking into it?" | official, may still be open |
| `bulletins` | a manufacturer's note to dealers | "is it a known problem with a dealer fix, even without a recall?" | manufacturer |
| `complaints` | one owner's report | "is anyone else seeing this?" | **unverified** |
| `ratings` | one vehicle's crash-test results | "how safe is it in a crash?" | official test |

**Same recipe, different shapes.** Every file has its own layout (tab-separated with no
header, CSV with a header; 11 fields, 51 fields, 140 columns), but the indexing steps
are the ones above: *group* rows into real-world documents (6.4 million bulletin rows →
262k bulletins, because one bulletin covering 40 vehicles is 40+ rows), *header* every
chunk, *window* long text, and attach *metadata*. The metadata keys are the **same
across sources** (`makes`, `years`, `component`, `report_year`…), so one filter like
`{"makes": {"$contains": "KIA"}}` works in every collection.

Three choices worth noticing:
* **A table row becomes a sentence.** A crash rating is numbers in columns. Embedding
  models read text, so `chunk_rating` writes the row out ("overall 5 of 5 stars; frontal
  crash 4 stars…") and *also* keeps the stars as metadata, so "only 5-star cars" can be
  an exact filter rather than a fuzzy match. This is called *verbalising* structured data.
* **Index what you need, not what you have.** The complaints file includes VINs, cities,
  dealer phone numbers and, recently, the driver's name. None of it helps answer a safety
  question, so none of it is read into the database. Anything you index can come back
  out in a search result or an LLM prompt.
* **Garbage dates exist.** A few bulletins claim to be from the years 2302 and 2913.
  Real data always has typos like these; `_pdate` treats impossible dates as unknown.

**One collection per source**, not one big collection:
* **Different indexes.** Complaints (~216k chunks by default) use **IVF**: an insert just
  parks the vector, and k-means training runs once at the end. The small sources use **HNSW**,
  which in pure Python costs a couple of milliseconds *per insert*.
* **Rebuild one without touching the others.** `ingest --source complaints --since 2022`.
* **Choose at query time** which sources to search.

**Merging results is the interesting part.** Each collection returns its own top-k
(with its own filter relaxation). To merge them you need a common scale, and the scores
you already have don't provide one: BM25 scores depend on each collection's vocabulary,
and RRF scores are just ranks. **Cosine similarity to the question does work**, because
every collection was embedded by the *same model* into the *same space*. So each
candidate gets its cosine, and then:

* `mix=similarity`: the global top-k by cosine. Honest, but complaints are written the way
  people ask questions ("my brakes feel soft and…"), so they tend to win every slot, and
  the recall that actually answers the question gets pushed out.
* `mix=balanced` (default): sources take turns, best-matching source first, skipping anything
  more than 0.2 below the best cosine overall (so a junk crash-rating row doesn't get a seat
  just because it's its source's turn). The prompt gets diverse evidence: the recall, what owners say,
  and the dealer bulletin.

The system prompt then tells the model what each kind of source is worth: a recall is
authoritative, a complaint is one unverified story, and a bulletin is not a recall.
**Without that, an LLM will happily report a single angry complaint as a confirmed defect.**

**Why not ingest all 1.6M complaints by default?** Arithmetic: MiniLM embeds about
230 chunks a second on a laptop CPU, so 1.6M complaints take about 2 hours. The default
keeps the most recent ones (received 2024 or later); `ingest --source complaints --all`
does them all. Real systems handle the same tradeoff with GPUs, smaller models, or by
indexing only what's queried.

**Try:** *Ask* tab: "What do owners say about the 2020 Kia Telluride windshield?", then
switch *Balanced mix* to *By similarity* and see which sources disappear. Untick sources
to search just one. *Search* tab: pick **all sources (federated)** in the collection list.

### The "G" is just one HTTP request
There's no magic in calling an LLM. [`llm.py`](../vibingvectors/llm.py) does it with
plain HTTP, and nearly every server speaks one of two dialects:

```
POST http://127.0.0.1:11434/v1/chat/completions        ← OpenAI-style (Ollama, LM Studio, vLLM, OpenAI, OpenRouter…)
{"model": "llama3.2", "stream": true,
 "messages": [{"role": "system", "content": "<rules>"},
              {"role": "user",   "content": "<sources + question>"}]}

POST https://api.anthropic.com/v1/messages             ← Anthropic-style (Claude)
{"model": "claude-opus-5-5", "stream": true, "max_tokens": 2000,
 "system": "<rules>", "messages": [{"role": "user", "content": "<sources + question>"}]}
```

The reply streams back as Server-Sent Events, one small JSON object per few tokens,
which is why the answer appears word by word. Swapping a big hosted model for a small
local one changes *only* that request. The retrieval, and therefore the sources, stay
identical. That makes RAG a fair way to compare models: same evidence, different writer.
Small local models (1–8B parameters) are noticeably worse at citing correctly and at
saying "the sources don't say". Try the same question with two models.

Some local "reasoning" models (DeepSeek-R1, Qwen3) write their thinking inside
`<think>…</think>` tags before answering. `llm.py` moves that into a separate
"model's reasoning" box so it doesn't end up in the answer.

### How RAG fails (and where to look)
| symptom | usual cause | knob here |
|---|---|---|
| right answer exists but isn't retrieved | chunk lacks context; wrong k; vocabulary gap | headers, hybrid mode, `k` |
| retrieved, but for the wrong car | no hard filter | auto-filter / `where` |
| same recall fills every slot | duplicates | grouping, de-dup |
| answer cut off mid-thought / half the text ignored | truncation | windowing |
| fluent answer not supported by sources | prompt doesn't forbid it; weak model | system prompt, citations |

**Try:** *Ask* tab with the sample questions. Open stage 4 and read the prompt —
that's *everything* the LLM sees. To turn on real generation, install
[Ollama](https://ollama.com) and `ollama pull llama3.2` (detected automatically), or open
**⚙ Model settings** in the Ask tab and point it at any chat endpoint.

---

## Chapter 10 — Glossary

* **Embedding / vector** — list of numbers representing meaning.
* **Dimension** — length of the vector (384 here; OpenAI's are 1536–3072).
* **Cosine similarity** — angle-based closeness; = dot product for unit vectors.
* **k-NN / ANN** — (approximate) k nearest neighbours.
* **Recall@k** — share of the true top-k an approximate search found.
* **HNSW / M / ef** — graph index / links per node / search beam width.
* **IVF / nlist / nprobe** — cluster index / number of clusters / clusters searched.
* **WAL / LSN / checkpoint** — change log / its sequence number / snapshot + log truncation.
* **Tombstone / compaction** — deleted-but-present marker / physical cleanup.
* **BM25 / IDF / inverted index** — keyword scoring / rarity weight / word → documents map.
* **RRF** — merge rankings by rank, not score.
* **Chunk** — the unit of text that gets one vector.
* **Self-querying** — extracting filters from a natural-language question.

---

## Chapter 11 — How the real ones differ (next steps)

Everything here exists in production systems, plus:

* **Native code + SIMD**: the same algorithms in C++/Rust with vectorised CPU
  instructions — roughly 50–100× faster than our Python inserts.
* **Quantisation**: store vectors compressed — `int8` (4× smaller), product
  quantisation (PQ, 16–64× smaller), binary (32×) — and re-rank the top
  candidates with full precision. This is how billion-vector indexes fit in RAM.
* **Disk-based indexes** (DiskANN/Vamana): graph on SSD, compressed vectors in RAM.
* **Immutable segments**: instead of one mutable graph, write small segments and
  merge them in the background (Lucene-style), which makes deletes and
  concurrency much simpler.
* **Sharding & replication**: split collections across machines; replicate the
  WAL for high availability.
* **Re-ranking**: retrieve 50 candidates cheaply, then score them with a slower,
  more accurate *cross-encoder* model and keep the best 5.
* **Evaluation**: build a set of questions with known-good recalls; track
  retrieval recall, MRR, and answer groundedness as you change chunking/models.

### Exercises
1. Re-ingest with `--embedder hashing` into another folder
   (`--db vvdb-hash`) and compare search quality. What does the neural model buy you?
2. Rebuild with `--M 4` and with `--M 32`, run `bench`. How do recall,
   build time and memory move?
3. Add a third chunk type (e.g. the owner-letter document summaries) in
   `nhtsa.chunk_recall`. Does it help questions like "did Honda send a postcard?"
4. Implement scalar quantisation: store `int8` vectors in the store and
   re-rank the top 50 in float32. Measure recall and memory.
5. Run the same 10 questions through a small local model and a large hosted one
   (`python -m vibingvectors ask "..." --provider ollama` vs `--provider openai`). Count
   wrong citations and unsupported claims. How much of answer quality is the model,
   and how much is retrieval?

---

**Next:** [ADVANCED.md](ADVANCED.md) turns the question around. Instead of “what is near this
query?”, it asks “what groups exist in all 30k recalls?”, using UMAP, HDBSCAN, Leiden and cluster centroids,
explored in the **Clusters** tab.

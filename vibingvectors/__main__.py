"""Command line: python -m vibingvectors <command> [options]

    ingest       load the NHTSA files into the vector DB
    serve        start the web UI (http://127.0.0.1:8000)
    stats        what's in the DB
    search       vector / keyword / hybrid search, with the trace
    ask          the full RAG pipeline (any OpenAI- or Anthropic-style chat endpoint, or offline)
    llm          which model is configured, what's running locally, and its models
    get          show one record
    insert       add a made-up recall (shows the write path)
    delete       delete by id (shows the tombstone path)
    checkpoint   snapshot + truncate WAL
    compact      drop tombstones, rebuild indexes
    bench        recall vs. speed: flat vs HNSW vs IVF
    analyze      advanced: UMAP + HDBSCAN + Leiden cluster map
    tour         a narrated, step-by-step walk through a tiny database
    crash-test   simulate a crash mid-write and watch recovery
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import textwrap
from pathlib import Path

from .ingest import COLLECTION, DEFAULT_DB


def _out() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass


def _open(args, trace=None):
    from .vectordb import VectorDB
    db = VectorDB(args.db)
    if COLLECTION not in db.list_collections():
        sys.exit(f"No collection in {args.db}. Run: python -m vibingvectors ingest")
    return db, db.get_collection(COLLECTION, trace)


def _open_sources(args, names=None):
    """Every source collection present (or just `names`), for federated search and RAG."""
    from .sources import ALL_SOURCES
    from .vectordb import VectorDB
    db = VectorDB(args.db)
    have = [n for n in ALL_SOURCES if n in db.list_collections() and (not names or n in names)]
    if not have:
        sys.exit(f"No matching collections in {args.db}. Run: python -m vibingvectors ingest")
    return db, {n: db.get_collection(n) for n in have}


def _embedder(col):
    from .embeddings import get_embedder
    return get_embedder("hashing" if str(col.config.get("embedder", "")).startswith("hash") else "minilm")


def _print_hits(hits, width=110):
    for i, h in enumerate(hits, 1):
        m = h["metadata"]
        ranks = " ".join(x for x in [f"vec#{h['vector_rank']}" if h.get("vector_rank") else "",
                                     f"kw#{h['keyword_rank']}" if h.get("keyword_rank") else ""] if x)
        src = {"recalls": "RECALL", "complaints": "COMPLAINT", "investigations": "INVESTIGATION",
               "bulletins": "BULLETIN", "ratings": "RATING"}.get(m.get("source", "recalls"), "")
        sim = f"  cos={h['similarity']:.3f}" if h.get("similarity") is not None else ""
        print(f"\n[{i}] {src} {h['id']}  score={h['score']:.4f}{sim}  {ranks}")
        print(f"    {', '.join(m.get('makes', [])[:4])} {m.get('year_min') or ''}-{m.get('year_max') or ''} · "
              f"{m.get('component')}" + ("  ⚠ DO NOT DRIVE" if m.get("do_not_drive") else ""))
        body = (h["document"] or "").split("\n", 1)[-1]
        print(textwrap.indent(textwrap.fill(body[:400], width - 4), "    "))


def cmd_ingest(args):
    from .ingest import ingest
    ingest(db_path=args.db, data_dir=args.data, since=args.since, limit=args.limit,
           embedder_name=args.embedder, index=args.index, M=args.M, ef_construction=args.ef_construction,
           sources=args.source, everything=args.all)


def cmd_serve(args):
    import uvicorn
    from .server import create_app
    print(f"VibingVectors → http://{args.host}:{args.port}")
    uvicorn.run(create_app(args.db), host=args.host, port=args.port, log_level="warning")


def cmd_stats(args):
    from .vectordb import Trace
    tr = Trace("open")
    db, col = _open(args, tr)
    print(tr.pretty())
    print(json.dumps(col.stats(), indent=2, default=str))


def cmd_search(args):
    from .vectordb import Trace
    where = json.loads(args.where) if args.where else None
    params = {k: v for k, v in (("ef_search", args.ef), ("nprobe", args.nprobe)) if v}
    if args.source == "all":
        from .rag import Retriever
        db, cols = _open_sources(args)
        r = Retriever(cols, _embedder(next(iter(cols.values())))).retrieve(
            args.query, k=args.k, mode=args.mode, index=args.index, where=where, auto_filter=False,
            per_recall=0, mix=args.mix, **params)
        _print_hits(r["hits"])
        print()
        print(r["trace"].pretty())
        return
    db, cols = _open_sources(args, [args.source])
    col = cols[args.source]
    emb = _embedder(col)
    tr = Trace("query")
    hits = col.query(vector=emb.embed_one(args.query), text=args.query, k=args.k, where=where,
                     mode=args.mode, index=args.index, trace=tr, **params)
    _print_hits(hits)
    print()
    print(tr.pretty())


def cmd_ask(args):
    from .rag import RAGPipeline
    db, cols = _open_sources(args, args.sources)
    cfg = _llm_config(args)
    p = RAGPipeline(cols, _embedder(next(iter(cols.values()))), cfg)
    r = p.prepare(args.question, k=args.k, mode=args.mode, mix=args.mix)
    print(f"   searching: {', '.join(cols)}" + (f" (mix: {args.mix})" if len(cols) > 1 else ""))
    print(f"① understood: {r['analysis']}  →  filter ({r['filter_label']}): {json.dumps(r['filter'])}")
    if r["relaxed"]:
        print(f"   relaxed: {r['relaxed']}")
    print(f"② embedded question → [{', '.join(f'{x:.3f}' for x in r['query_vector_preview'][:6])}, …]")
    print(f"③ retrieved {r['hits_before_dedupe']} chunks → {len(r['hits'])} sources after de-duplication:")
    _print_hits(r["hits"])
    if args.show_prompt:
        print("\n④ prompt:\n" + r["prompt"]["system"] + "\n\n" + r["prompt"]["user"])
    else:
        print(f"\n④ prompt: ≈{r['prompt']['approx_tokens']} tokens (use --show-prompt to print it)")
    live = args.llm != "offline" and cfg.enabled
    print(f"\n⑤ answer from {cfg.describe() if live else 'offline mode'}" + (f"  [{cfg.source}]" if live else "") + ":\n")
    streamed, shown = [], [0]

    def on_token(t):
        # print as tokens arrive, hiding a reasoning model's <think>…</think> preamble
        streamed.append(t)
        visible = re.sub(r"<think>.*?(</think>\s*|$)", "", "".join(streamed), flags=re.S)
        if "<think>" in "".join(streamed) and not shown[0] and not visible:
            print("(thinking…) ", end="", flush=True)
            shown[0] = -1
        start = max(shown[0], 0)
        if len(visible) > start:
            print(visible[start:], end="", flush=True)
            shown[0] = len(visible)

    gen = p.generate(r, llm=args.llm, on_token=on_token)
    if gen.get("error"):
        print(f"\n   [{gen['error']}]\n")
    print(gen["answer"] if not streamed or gen.get("error") else "")
    meta = [f"model={gen.get('model')}"]
    if gen.get("ttft_ms"):
        meta.append(f"first token after {gen['ttft_ms']:.0f} ms")
    if gen.get("usage"):
        meta.append(f"tokens in/out={gen['usage'].get('input_tokens')}/{gen['usage'].get('output_tokens')}")
    print("   (" + ", ".join(meta) + ")")
    print("\ntimings (ms): " + ", ".join(f"{k}={v:.0f}" for k, v in r["timings"].items()))


def _llm_config(args):
    from .llm import resolve
    db_root = Path(args.db)
    return resolve(db_root if db_root.exists() else None, provider=getattr(args, "provider", None),
                   protocol=getattr(args, "protocol", None), base_url=getattr(args, "base_url", None),
                   model=getattr(args, "model", None), temperature=getattr(args, "temperature", None),
                   max_tokens=getattr(args, "max_tokens", None))


def cmd_llm(args):
    """Show which LLM `ask` and `serve` would use, what's running locally, and the models it offers."""
    from .llm import PRESETS, LLMError, detect_local, list_models
    cfg = _llm_config(args)
    print(f"configured: {cfg.describe()}")
    print(f"   source:   {cfg.source}")
    if cfg.enabled:
        path = "/messages" if cfg.protocol == "anthropic" else "/chat/completions"
        print(f"   protocol: {cfg.protocol}  ->  POST {cfg.base_url}{path}")
        print(f"   api key:  {'set' if cfg.api_key else 'none'}")
        try:
            models = list_models(cfg)
            more = " ..." if len(models) > 15 else ""
            print(f"   models:   {len(models)} available: {', '.join(models[:15])}{more}")
        except LLMError as e:
            print(f"   ✗ {e}")
    print()
    print("local servers on their usual ports:")
    found = {f["provider"]: f for f in detect_local()}
    for name, p in PRESETS.items():
        if p.get("local"):
            f = found.get(name)
            status = f"{len(f['models'])} models: {', '.join(f['models'][:5])}" if f else "not running"
            print(f"   {'✓' if f else '·'} {p['label']:<26} {p['base_url']:<28} {status}")
    print()
    print("hosted (key from the environment):")
    for name, p in PRESETS.items():
        if p.get("key_env"):
            print(f"   {'✓' if os.environ.get(p['key_env']) else '·'} {p['label']:<26} ${p['key_env']}")
    print()
    print("Pick one: --provider ollama --model llama3.2   (or set VV_LLM_PROVIDER / VV_LLM_MODEL, "
          "or use the model settings in the Ask tab)")


def _llm_args(s):
    from .llm import PRESETS
    g = s.add_argument_group("LLM (any OpenAI-style /chat/completions or Anthropic-style /messages endpoint)")
    g.add_argument("--provider", choices=[*PRESETS, "offline"], help="preset: base URL + protocol (+ key env var)")
    g.add_argument("--base-url", dest="base_url", help="e.g. http://localhost:11434/v1")
    g.add_argument("--model", help="model name; default = the first one the server lists")
    g.add_argument("--protocol", choices=["openai", "anthropic"])
    g.add_argument("--temperature", type=float)
    g.add_argument("--max-tokens", dest="max_tokens", type=int)


def cmd_get(args):
    db, col = _open(args)
    r = col.get(args.id, include_vector=args.vector)
    print(json.dumps(r, indent=2, default=str) if r else f"{args.id} not found")


def cmd_insert(args):
    from .vectordb import Trace
    db, col = _open(args)
    emb = _embedder(col)
    text = f"Recall {args.id} (user-inserted demo). {args.text}"
    tr = Trace("upsert")
    col.upsert([args.id], emb.embed_one(text)[None], [text],
               [{"campno": args.id.split(':')[0], "chunk_type": "problem", "demo": True,
                 "makes": [args.make.upper()] if args.make else []}], trace=tr)
    print(tr.pretty())
    print("\n(not checkpointed: the change lives in memory + the WAL; run `checkpoint` to snapshot it)")


def cmd_delete(args):
    from .vectordb import Trace
    db, col = _open(args)
    tr = Trace("delete")
    n = col.delete(args.ids, trace=tr)
    print(tr.pretty())
    print(f"\ndeleted {n}")


def cmd_checkpoint(args):
    from .vectordb import Trace
    db, col = _open(args)
    tr = Trace("checkpoint")
    col.checkpoint(tr)
    print(tr.pretty())


def cmd_compact(args):
    from .vectordb import Trace
    db, col = _open(args)
    tr = Trace("compact")
    col.compact(tr)
    print(tr.pretty())


def cmd_bench(args):
    from .bench import run_benchmark
    db, col = _open(args)
    r = run_benchmark(col, n_queries=args.queries, k=args.k, log=lambda s: print("  …", s))
    print(f"\n{r['n']:,} vectors, {r['queries']} queries, recall@{r['k']} vs exact search\n")
    print(f"{'index':<6} {'setting':<14} {'recall':>8} {'ms/query':>9} {'dist calcs':>11}")
    for row in r["rows"]:
        setting = f"{row['param']}={row['value']}" if row["param"] else "exact"
        print(f"{row['index']:<6} {setting:<14} {row['recall'] * 100:7.1f}% {row['latency_ms_mean']:9.2f} "
              f"{row['distance_computations']:>11,}")


def cmd_analyze(args):
    """Advanced: kNN graph -> UMAP -> HDBSCAN + Leiden -> centroids. See docs/ADVANCED.md."""
    from .clusters import DEFAULTS, analyze
    from .vectordb import Trace
    db, col = _open(args)
    params = {k: getattr(args, k) for k in DEFAULTS if getattr(args, k, None) is not None}
    tr = Trace("analyze")
    print("Running the clustering pipeline (first run compiles UMAP's numba code; ~2-4 min total)...")
    s = analyze(col, tr, **params)
    print(tr.pretty())
    m = s["metrics"]
    for method in ("hdbscan", "leiden"):
        cl = s[method]
        print()
        print(f"{method.upper()}: {len(cl)} clusters. Largest:")
        for c in cl[:12]:
            comp = c["components"][0][0] if c["components"] else "?"
            print(f"  #{c['id']:<3} {c['size']:>5} recalls  cohesion {c['cohesion']:.2f}  {c['name']:<45} [{comp}]")
    print()
    print(f"HDBSCAN vs Leiden: ARI {m['hdbscan_vs_leiden']['ari']}, NMI {m['hdbscan_vs_leiden']['nmi']}"
          f"  |  noise {m['hdbscan_noise_fraction']:.0%}  |  Leiden modularity {m['leiden_modularity']}")
    print("Open the Clusters tab in `serve` to explore the map.")


# ---------------------------------------------------------------------------- the tour
def _pause(args, msg=""):
    if msg:
        print("\n" + textwrap.fill(msg, 100))
    if not args.no_pause:
        input("\n   ⏎ press Enter to continue… ")


def cmd_tour(args):
    """A narrated walk through every operation on a tiny database you can hold in your head."""
    from .embeddings import get_embedder
    from .nhtsa import chunk_recall, find_data_dir, load_recalls
    from .vectordb import Trace, VectorDB

    tmp = Path(tempfile.mkdtemp(prefix="vv-tour-"))
    print("═" * 100)
    print(" VibingVectors tour — building a tiny vector database from scratch, one step at a time")
    print("═" * 100)
    _pause(args, "We'll take the 150 most recent recalls, chunk them, embed them, and store them in a fresh "
                 f"collection in {tmp}. Every operation prints a trace of what happened inside.")

    recalls = load_recalls(find_data_dir(), limit=150)
    chunks = [c for r in recalls for c in chunk_recall(r)]
    print(f"\n① loaded {len(recalls)} recalls → {len(chunks)} chunks. One chunk looks like this:\n")
    print(textwrap.indent(chunks[0]["text"][:600], "    "))
    print("    metadata:", json.dumps({k: chunks[0]["metadata"][k] for k in
                                       ("campno", "makes", "years", "component", "chunk_type")}))

    _pause(args, "② Embedding: the model turns each chunk into 384 numbers. Watch one go through:")
    emb = get_embedder(args.embedder)
    ex = emb.explain(chunks[0]["text"])
    for s in ex["steps"]:
        print("   ", s)
    print("    tokens:", " ".join(ex["tokens"][:30]), "…")
    print("    vector:", "[" + ", ".join(f"{x:.3f}" for x in ex["vector"][:8]) + ", …]")
    vecs = emb.embed([c["text"] for c in chunks])

    _pause(args, "③ Insert. We insert the first chunk with full tracing so you can see the write path: "
                 "WAL first, then the slot, then BM25, then the HNSW graph.")
    db = VectorDB(tmp)
    col = db.create_collection("tour", dim=emb.dim, indexes={"hnsw": {"M": 8, "ef_construction": 40}})
    tr = Trace("upsert")
    col.upsert([chunks[0]["id"]], vecs[:1], [chunks[0]["text"]], [chunks[0]["metadata"]], trace=tr)
    print(tr.pretty())
    print("\n    …and the rest, quietly.")
    col.upsert([c["id"] for c in chunks[1:]], vecs[1:], [c["text"] for c in chunks[1:]],
               [c["metadata"] for c in chunks[1:]])
    tr = Trace("one more insert, now that the graph exists")
    extra_v = emb.embed_one("demo: the windshield wipers may stop working in heavy rain")
    col.upsert(["DEMO:wipers"], extra_v[None], ["demo: the windshield wipers may stop working in heavy rain"],
               [{"campno": "DEMO", "makes": ["VIBEMOTORS"]}], trace=tr)
    print(tr.pretty())
    print(f"\n    graph now: {col.indexes['hnsw'].stats()}")

    q = "the car might lose power while driving on the highway"
    _pause(args, f"④ Vector search for: “{q}”. HNSW starts at the entry point on the top layer and hops "
                 "greedily toward the query, then does a beam search on layer 0.")
    tr = Trace("vector query")
    hits = col.query(vector=emb.embed_one(q), k=3, trace=tr)
    print(tr.pretty())
    _print_hits(hits)

    _pause(args, "⑤ The same question as a KEYWORD (BM25) search, then HYBRID (both, merged with "
                 "Reciprocal Rank Fusion). Notice which results each method finds.")
    for mode in ("keyword", "hybrid"):
        tr = Trace(f"{mode} query")
        hits = col.query(vector=emb.embed_one(q), text=q, k=3, mode=mode, trace=tr)
        print(tr.pretty())
        _print_hits(hits)

    _pause(args, "⑥ Filtered search: same question, but only recalls involving one make. The filter becomes "
                 "an 'allowed' mask; HNSW walks through every node but only admits allowed ones to the results.")
    make = recalls[-1].makes[0] if recalls[-1].makes else "FORD"
    tr = Trace("filtered query")
    hits = col.query(vector=emb.embed_one(q), k=3, where={"makes": {"$contains": make}}, trace=tr)
    print(tr.pretty())
    _print_hits(hits)

    _pause(args, "⑦ Update and delete. Updating an id = tombstone the old slot + insert a new one. "
                 "Deleting = log it, then tombstone.")
    tr = Trace("update")
    col.upsert(["DEMO:wipers"], emb.embed_one("demo: wipers fail")[None], ["demo: wipers fail"], [{}], trace=tr)
    print(tr.pretty())
    tr = Trace("delete")
    col.delete(["DEMO:wipers"], trace=tr)
    print(tr.pretty())

    _pause(args, "⑧ Durability. Checkpoint (snapshot + truncate WAL), make one more write that only lives in "
                 "the WAL, then 'crash' by throwing the in-memory database away and reopening from disk.")
    tr = Trace("checkpoint")
    col.checkpoint(tr)
    print(tr.pretty())
    col.upsert(["DEMO:after-snapshot"], extra_v[None], ["written after the snapshot"], [{}])
    print("\n    wrote DEMO:after-snapshot (WAL only). Now: kill -9 …")
    db.close()
    tr = Trace("recovery")
    col2 = VectorDB(tmp).get_collection("tour", tr)
    print(tr.pretty())
    print(f"\n    DEMO:after-snapshot survived the crash? {col2.get('DEMO:after-snapshot') is not None}")

    _pause(args, "⑨ Compaction: physically remove tombstones and rebuild the indexes.")
    tr = Trace("compact")
    col2.compact(tr)
    print(tr.pretty())
    col2.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nThat's the whole database. Next: `python -m vibingvectors serve` for the visual version, "
          "or read docs/LEARN.md.")


def cmd_crash_test(args):
    """Write records, 'crash' halfway through writing one, recover."""
    import numpy as np
    from .vectordb import Trace, VectorDB
    from .vectordb.distance import normalize

    tmp = Path(tempfile.mkdtemp(prefix="vv-crash-"))
    rng = np.random.default_rng(0)
    db = VectorDB(tmp)
    col = db.create_collection("crash", dim=16, indexes={"hnsw": {"M": 4}})
    v = normalize(rng.normal(size=(30, 16)))
    col.upsert([f"a{i}" for i in range(20)], v[:20], [f"doc {i}" for i in range(20)])
    col.checkpoint()
    print("1. inserted a0..a19 and took a snapshot (WAL now empty)")
    col.upsert([f"b{i}" for i in range(5)], v[20:25], [f"late doc {i}" for i in range(5)])
    col.delete(["a3"])
    print("2. inserted b0..b4 and deleted a3 → these exist only in the WAL")
    wal = col.folder / "wal.log"
    col.wal.close()
    with open(wal, "ab") as fh:  # simulate power loss in the middle of writing a record
        fh.write(b'1a2b3c4d {"lsn":999,"op":"upsert","id":"half-writ')
    print("3. 💥 crash while writing the next record: the WAL ends with half a line")
    print(f"   last bytes of wal.log: …{wal.read_bytes()[-70:]!r}")
    db._open.clear()
    tr = Trace("recovery")
    col2 = VectorDB(tmp).get_collection("crash", tr)
    print("\n4. reopen:\n" + tr.pretty())
    print(f"\n   b4 present: {col2.get('b4') is not None}   a3 present: {col2.get('a3') is not None}   "
          f"half-written record present: {col2.get('half-written') is not None}")
    col2.close()
    shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    _out()
    p = argparse.ArgumentParser(prog="vibingvectors", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=DEFAULT_DB, help="database folder (default: vvdb)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="load NHTSA data")
    s.add_argument("--data", type=Path, help="data folder (default: auto-detect ./data or parents)")
    s.add_argument("--source", nargs="+", default=["all"], metavar="NAME",
                   help="which dataset(s): all (default: every one whose files are present), recalls, "
                        "complaints, investigations, bulletins, ratings")
    s.add_argument("--since", type=int, help="only records from this year on (overrides each source's default)")
    s.add_argument("--all", action="store_true",
                   help="no default year windows: every complaint (1.6M, ~2 h) and every bulletin (262k)")
    s.add_argument("--limit", type=int, help="only the N most recent records per source")
    s.add_argument("--embedder", default="minilm", choices=["minilm", "hashing"])
    s.add_argument("--index", choices=["hnsw", "ivf", "flat"],
                   help="override the index (default: HNSW for small sources, IVF for complaints/bulletins)")
    s.add_argument("--M", type=int, default=16)
    s.add_argument("--ef-construction", type=int, default=100)
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("serve", help="start the web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    sub.add_parser("stats").set_defaults(fn=cmd_stats)

    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--source", default="recalls", help="collection to search, or 'all' (default: recalls)")
    s.add_argument("--mix", default="balanced", choices=["balanced", "similarity"], help="merge mode for --source all")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--mode", default="vector", choices=["vector", "keyword", "hybrid"])
    s.add_argument("--index", choices=["hnsw", "ivf", "flat"])
    s.add_argument("--where", help='JSON filter, e.g. \'{"makes": {"$contains": "FORD"}}\'')
    s.add_argument("--ef", type=int, help="HNSW ef_search")
    s.add_argument("--nprobe", type=int, help="IVF nprobe")
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("ask")
    s.add_argument("question")
    s.add_argument("--sources", nargs="+", metavar="NAME", help="limit to these collections (default: all present)")
    s.add_argument("--mix", default="balanced", choices=["balanced", "similarity"],
                   help="how results from different sources are merged")
    s.add_argument("-k", type=int, default=6)
    s.add_argument("--mode", default="hybrid", choices=["vector", "keyword", "hybrid"])
    s.add_argument("--llm", default="auto", choices=["auto", "offline"], help="offline = skip the LLM")
    s.add_argument("--show-prompt", action="store_true")
    _llm_args(s)
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("llm", help="show the configured LLM, local servers and models")
    _llm_args(s)
    s.set_defaults(fn=cmd_llm)

    s = sub.add_parser("get")
    s.add_argument("id")
    s.add_argument("--vector", action="store_true")
    s.set_defaults(fn=cmd_get)

    s = sub.add_parser("insert")
    s.add_argument("id")
    s.add_argument("text")
    s.add_argument("--make")
    s.set_defaults(fn=cmd_insert)

    s = sub.add_parser("delete")
    s.add_argument("ids", nargs="+")
    s.set_defaults(fn=cmd_delete)

    sub.add_parser("checkpoint").set_defaults(fn=cmd_checkpoint)
    sub.add_parser("compact").set_defaults(fn=cmd_compact)

    s = sub.add_parser("bench")
    s.add_argument("--queries", type=int, default=100)
    s.add_argument("-k", type=int, default=10)
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("tour")
    s.add_argument("--no-pause", action="store_true")
    s.add_argument("--embedder", default="minilm", choices=["minilm", "hashing"])
    s.set_defaults(fn=cmd_tour)

    s = sub.add_parser("analyze", help="advanced: UMAP + HDBSCAN + Leiden cluster map")
    s.add_argument("--k", type=int, help="neighbours in the kNN graph (default 30)")
    s.add_argument("--min-cluster-size", dest="min_cluster_size", type=int, help="HDBSCAN (default 40)")
    s.add_argument("--min-samples", dest="min_samples", type=int, help="HDBSCAN (default 10)")
    s.add_argument("--resolution", type=float, help="Leiden (default 1.0; higher = more communities)")
    s.add_argument("--seed", type=int)
    s.set_defaults(fn=cmd_analyze)

    sub.add_parser("crash-test").set_defaults(fn=cmd_crash_test)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()

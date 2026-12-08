"""BM25 keyword search, and why vector DBs still need it.

Embeddings are great at *meaning* ("car won't stop" ≈ "loss of braking") but
surprisingly bad at *exact tokens*: a recall number like "15V320", a part
number, a rare model name ("Kodiak"). Those are where classic keyword search
shines. So modern systems run both and merge the results: **hybrid search**.

BM25 in one paragraph: a document scores higher for a query word if
  (a) the word appears often in *this* document (term frequency, with
      diminishing returns controlled by k1),
  (b) the word is rare across *all* documents (inverse document frequency --
      "airbag" is informative, "vehicle" is not), and
  (c) the document isn't just long (length normalisation controlled by b).

    score(D, Q) = Σ_q  IDF(q) · tf(q,D)·(k1+1) / (tf(q,D) + k1·(1 - b + b·|D|/avgdl))

Data structure: an *inverted index* -- word → {slot: count}. A query only
touches the posting lists of its own words, never the whole collection.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from .trace import Trace, tadd

STOPWORDS = set("""
a an and are as at be been but by can could did do does for from had has have if in into is it its
may might more most no not of on or our out over so such than that the their them then there these
they this those to under up was were what when where which while who will with would you your
""".split())

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.doc_len: dict[int, int] = {}
        self.total_len = 0

    @property
    def n_docs(self) -> int:
        return len(self.doc_len)

    def add(self, slot: int, text: str, trace: Trace | None = None) -> None:
        toks = tokenize(text or "")
        counts = Counter(toks)
        for term, c in counts.items():
            self.postings[term][slot] = c
        self.doc_len[slot] = len(toks)
        self.total_len += len(toks)
        tadd(trace, "bm25", f"slot {slot}: {len(toks)} tokens, {len(counts)} distinct words added to the "
             f"inverted index (e.g. {', '.join(list(counts)[:6])})", tokens=len(toks), distinct=len(counts))

    def remove(self, slot: int, text: str | None, trace: Trace | None = None) -> None:
        if slot not in self.doc_len:
            return
        for term in set(tokenize(text or "")):
            p = self.postings.get(term)
            if p is not None:
                p.pop(slot, None)
                if not p:
                    del self.postings[term]
        self.total_len -= self.doc_len.pop(slot)
        tadd(trace, "bm25", f"slot {slot}: removed from posting lists")

    def idf(self, term: str) -> float:
        n = len(self.postings.get(term, ()))
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int, allowed: np.ndarray | None = None,
               trace: Trace | None = None) -> list[tuple[float, int]]:
        terms = tokenize(query)
        if not terms or not self.n_docs:
            tadd(trace, "bm25", "no searchable words in query")
            return []
        avgdl = self.total_len / self.n_docs
        scores: dict[int, float] = defaultdict(float)
        explain = []
        for t in dict.fromkeys(terms):
            plist = self.postings.get(t)
            if not plist:
                explain.append({"term": t, "docs": 0, "idf": 0})
                continue
            idf = self.idf(t)
            explain.append({"term": t, "docs": len(plist), "idf": round(idf, 3)})
            for slot, tf in plist.items():
                dl = self.doc_len[slot]
                scores[slot] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / avgdl))
        tadd(trace, "bm25", "query words → posting lists: " + ", ".join(
            f"'{e['term']}' in {e['docs']:,} docs (idf {e['idf']})" for e in explain), terms=explain)
        if allowed is not None:
            scores = {s: v for s, v in scores.items() if s < len(allowed) and allowed[s]}
        top = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        tadd(trace, "bm25", f"scored {len(scores):,} matching docs, kept top {len(top)}")
        return [(score, slot) for slot, score in top]

    def stats(self) -> dict[str, Any]:
        return {"docs": self.n_docs, "vocabulary": len(self.postings),
                "avg_doc_len": round(self.total_len / self.n_docs, 1) if self.n_docs else 0}


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[float, int]]:
    """Merge several ranked lists without comparing their (incomparable) scores.

    A cosine similarity of 0.62 and a BM25 score of 14.3 can't be added. RRF
    ignores scores and uses *rank*: each list gives a document 1/(k + rank).
    Documents near the top of several lists win. k=60 is the value from the
    original paper (Cormack et al., 2009) and nearly everyone uses it.
    """
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, slot in enumerate(ranking, start=1):
            fused[slot] += 1.0 / (k + rank)
    return sorted(((s, slot) for slot, s in fused.items()), reverse=True)

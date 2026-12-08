"""Embedding models: text → vector.

An embedding model maps text to a point in a high-dimensional space such that
texts with similar *meaning* land near each other. Everything else in a vector
database is just machinery for finding nearby points quickly.

Two embedders live here:

MiniLMEmbedder (the real one)
    sentence-transformers/all-MiniLM-L6-v2: a 6-layer transformer, 384-dim
    output, ~90 MB, runs fine on a CPU. We run it with ONNX Runtime and do by
    hand the steps a library like sentence-transformers would hide:

      1. tokenise   "airbag inflator" → [CLS] air ##bag in ##fl ##ator [SEP]  (WordPiece)
      2. transformer → one 384-d vector *per token* (each token "contextualised" by the others)
      3. mean-pool  → average the token vectors (ignoring padding) → one 384-d vector for the text
      4. normalise  → scale to length 1, so cosine similarity = dot product

HashingEmbedder (the toy one)
    The "hashing trick": every word and word-pair is hashed into one of `dim`
    buckets. Texts that share words share buckets. No model, no download,
    instant -- but it only knows *spelling*, not *meaning*: "brakes fail" and
    "loss of stopping power" share zero words, so they look unrelated. Comparing
    the two embedders side by side is the clearest way to see what a neural
    embedding actually buys you. Also used by the test-suite (deterministic).
"""

from __future__ import annotations

import hashlib
import os
import re
import time
import warnings
from typing import Any

import numpy as np

from .vectordb.distance import normalize

MINILM_REPO = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    name: str = "base"
    dim: int = 0
    max_tokens: int = 0

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        raise NotImplementedError

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def explain(self, text: str) -> dict[str, Any]:
        """Everything the UI needs to show *how* the vector was made."""
        v = self.embed_one(text)
        return {"embedder": self.name, "dim": self.dim, "vector": v.tolist(), "tokens": [], "steps": []}


class MiniLMEmbedder(Embedder):
    name = "minilm-l6-v2"
    dim = 384
    max_tokens = 256   # the model was trained on ≤256 word-pieces; longer text is cut off

    def __init__(self):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        warnings.filterwarnings("ignore", message=".*symlinks.*")
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_path = hf_hub_download(MINILM_REPO, "onnx/model.onnx")
        tok_path = hf_hub_download(MINILM_REPO, "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(self.max_tokens)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])

    def _run(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, list]:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        token_vecs = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                             "token_type_ids": np.zeros_like(ids)})[0]
        return token_vecs, mask, enc

    @staticmethod
    def _mean_pool(token_vecs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        m = mask[..., None].astype(np.float32)
        return (token_vecs * m).sum(1) / np.clip(m.sum(1), 1e-9, None)

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        # sort by length so each batch pads to similar lengths (a big speed-up on CPU)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            tv, mask, _ = self._run([texts[i] for i in idx])
            out[idx] = normalize(self._mean_pool(tv, mask))
        return out

    def explain(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        tv, mask, enc = self._run([text])
        t1 = time.perf_counter()
        pooled = self._mean_pool(tv, mask)[0]
        norm = float(np.linalg.norm(pooled))
        v = pooled / norm
        n_tok = int(mask.sum())
        truncated = len(enc[0].ids) >= self.max_tokens
        return {
            "embedder": self.name, "dim": self.dim, "vector": v.tolist(),
            "tokens": enc[0].tokens, "token_ids": enc[0].ids,
            "token_vector_norms": [round(float(np.linalg.norm(x)), 3) for x in tv[0][:n_tok]],
            "steps": [
                f"1. tokenise: {n_tok} WordPiece tokens (including [CLS] and [SEP])"
                + (f" — TRUNCATED at {self.max_tokens}: anything after that is invisible to the model!" if truncated else ""),
                f"2. transformer: {n_tok} tokens × 384 dims of contextual token vectors ({(t1 - t0) * 1000:.1f} ms)",
                f"3. mean-pool: average the {n_tok} token vectors → one 384-d vector (length {norm:.3f})",
                "4. normalise: divide by the length → unit vector, so similarity = dot product",
            ],
            "truncated": truncated,
        }


class HashingEmbedder(Embedder):
    name = "hashing-384"
    dim = 384
    max_tokens = 10_000

    _TOKEN = re.compile(r"[a-z0-9]+")

    def _features(self, text: str) -> list[str]:
        words = self._TOKEN.findall(text.lower())
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def _bucket(self, feat: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)   # sign bit reduces collision bias

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self._features(t):
                b, s = self._bucket(f)
                out[i, b] += s
        return normalize(out)

    def explain(self, text: str) -> dict[str, Any]:
        feats = self._features(text)
        v = self.embed([text])[0]
        return {"embedder": self.name, "dim": self.dim, "vector": v.tolist(), "tokens": feats[:200],
                "steps": [f"1. split into {len(feats)} features (words + adjacent word pairs)",
                          "2. hash each feature to one of 384 buckets (+1 or -1)",
                          "3. normalise to unit length",
                          "No notion of meaning: synonyms land in unrelated buckets."],
                "truncated": False}


_CACHE: dict[str, Embedder] = {}


def get_embedder(name: str = "minilm") -> Embedder:
    key = "hashing" if name.startswith("hash") else "minilm"
    if key not in _CACHE:
        _CACHE[key] = HashingEmbedder() if key == "hashing" else MiniLMEmbedder()
    return _CACHE[key]

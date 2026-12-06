"""Pluggable dense embedding engine: fastembed (ONNX), HTTP (/v1/embeddings), hash, or none.

Backends:
  - "auto":      uses http if http_url is set, else fastembed if installed, else hash fallback
  - "fastembed": local ONNX via fastembed (optional [dense] extra)
  - "http":      OpenAI-compatible /v1/embeddings endpoint (llama.cpp, Ollama, vLLM, etc.)
  - "hash":      deterministic hashed token embedding (zero ML, zero network)
  - "none":      disables dense embeddings completely (pure BM25 + temporal + PPR)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request

import numpy as np

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat.astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


def _hash_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        vec = np.zeros(dim, dtype=np.float64)
        for tok in _TOKEN_RE.findall(text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % dim] += 1.0
            vec[(h >> 16) % dim] += 0.5
        n = np.linalg.norm(vec)
        if n > 0:
            vec /= n
        mat[i] = vec.astype(np.float32)
    return mat


class EmbeddingEngine:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dim: int = 384,
        disable_dense: bool = False,
        backend: str = "auto",
        http_url: str = "",
        http_api_key: str = "",
        http_timeout: float = 30.0,
    ):
        self.model_name = model_name
        self.dim = dim
        self.http_url = http_url.strip()
        self.http_api_key = http_api_key.strip()
        self.http_timeout = http_timeout
        self.backend = "hash"
        self.enabled = True
        self._model = None

        if disable_dense or os.environ.get("OMNIMEMORY_DISABLE_DENSE", "").lower() in ("1", "true", "yes"):
            self.backend = "hash"
            return

        req = (backend or "auto").strip().lower()
        if req == "none":
            self.backend = "none"
            self.enabled = False
            return
        if req == "hash":
            self.backend = "hash"
            return
        if req == "http" or (req == "auto" and self.http_url):
            if self.http_url:
                self.backend = "http"
                return
            self.backend = "hash"
            return

        if req in ("auto", "fastembed"):
            try:
                from fastembed import TextEmbedding  # type: ignore[import]

                self._model = TextEmbedding(model_name=model_name)
                probe = list(self._model.embed(["probe"]))[0]
                self.dim = len(probe)
                self.backend = "fastembed"
            except Exception:
                self._model = None
                self.backend = "hash"

    def _embed_http(self, texts: list[str]) -> np.ndarray:
        payload = json.dumps({"model": self.model_name, "input": texts}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.http_api_key:
            headers["Authorization"] = f"Bearer {self.http_api_key}"
        req = urllib.request.Request(self.http_url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.http_timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        items = sorted(body.get("data", []), key=lambda x: x.get("index", 0))
        vecs = [item["embedding"] for item in items]
        if not vecs:
            raise ValueError("Empty embedding response from HTTP endpoint")
        mat = np.asarray(vecs, dtype=np.float32)
        self.dim = int(mat.shape[1])
        return _l2_normalize(mat)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.enabled or not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.backend == "http":
            try:
                return self._embed_http(texts)
            except (urllib.error.URLError, OSError, ValueError, KeyError):
                return _hash_embed(texts, self.dim)
        if self.backend == "fastembed" and self._model is not None:
            try:
                vecs = list(self._model.embed(texts))
                return _l2_normalize(np.asarray(vecs, dtype=np.float32))
            except Exception:
                self._model = None
                self.backend = "hash"
        return _hash_embed(texts, self.dim)

    def embed_query(self, query: str) -> np.ndarray:
        if not self.enabled:
            return np.zeros((self.dim,), dtype=np.float32)
        if self.backend in ("fastembed", "http") and "bge" in self.model_name.lower():
            query = f"Represent this sentence for searching relevant passages: {query}"
        return self.embed([query])[0]

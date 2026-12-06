"""Unified scoring engine with versioned in-memory caching.

FinalScore(q,d) = [α·BM25(d) + (1−α)·Dense(d)] · e^(−λ·age(d)) · (1 + β·PPR(d|Sq))

Fixes over prototype:
  1. BM25 normalization only scales actual lexical hits into [0.2, 1.0] while non-hits get 0.0
     (avoids -1e9 floor compression).
  2. Temporal decay uses YAML frontmatter `updated:`/`date:` before OS `mtime`, so git pulls
     on new machines preserve note age.
  3. Embeddings matrix and NetworkX link graph are cached in memory and invalidated automatically
     whenever `store.version` advances.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from omnimemory.config import OmniConfig
from omnimemory.graph.topology import build_graph, personalized_pagerank
from omnimemory.retrieval.dense import EmbeddingEngine
from omnimemory.retrieval.lexical import lexical_search
from omnimemory.storage.db import Store


def _normalize_hits(hit_scores: dict[str, float], floor: float = 0.2) -> dict[str, float]:
    """Normalize positive-better lexical hit scores into [floor, 1.0]; non-hits stay 0.0."""
    if not hit_scores:
        return {}
    vals = list(hit_scores.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return {k: 1.0 for k in hit_scores}
    span = 1.0 - floor
    return {k: floor + span * ((v - lo) / (hi - lo)) for k, v in hit_scores.items()}


def _minmax_dense(vals: list[float]) -> list[float]:
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return [1.0 if hi > 0 else 0.0] * len(vals)
    return [(v - lo) / (hi - lo) for v in vals]


class Ranker:
    def __init__(self, store: Store, embedder: EmbeddingEngine, cfg: OmniConfig):
        self.store = store
        self.embedder = embedder
        self.cfg = cfg
        self._emb_version: int = -1
        self._emb_ids: list[str] = []
        self._emb_mat: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._graph_version: int = -1
        self._graph: Any = None

    # -- versioned caches -----------------------------------------------
    def _cached_embeddings(self) -> tuple[list[str], np.ndarray]:
        if self._emb_version != self.store.version:
            self._emb_ids, self._emb_mat = self.store.all_embeddings()
            self._emb_version = self.store.version
        return self._emb_ids, self._emb_mat

    def cached_graph(self) -> Any:
        if self._graph_version != self.store.version or self._graph is None:
            self._graph = build_graph(self.store.all_files(), self.store.all_links())
            self._graph_version = self.store.version
        return self._graph

    def invalidate_cache(self) -> None:
        self._emb_version = -1
        self._graph_version = -1
        self._graph = None

    # -- candidate scoring ----------------------------------------------
    def _dense_scores_all(self, query: str) -> dict[str, float]:
        if not self.embedder.enabled:
            return {}
        ids, mat = self._cached_embeddings()
        if mat.shape[0] == 0:
            return {}
        q = self.embedder.embed_query(query).astype(np.float32)
        if q.shape[0] != mat.shape[1]:
            return {}
        sims = mat @ q
        return {cid: float(s) for cid, s in zip(ids, sims)}

    def _allowed_files(
        self,
        domain: str = "",
        doc_type: str = "",
        status: str = "",
        tag: str = "",
        folder: str = "",
    ) -> set[str] | None:
        if not any((domain, doc_type, status, tag, folder)):
            return None
        rows = self.store.query_files(
            domain=domain, doc_type=doc_type, status=status, tag=tag, folder=folder, limit=10000
        )
        return {r["filepath"] for r in rows}

    # -- main entry -----------------------------------------------------
    def search(
        self,
        query: str,
        limit: int = 5,
        recency_bias: float = 0.5,
        alpha: float | None = None,
        expand_links: bool = True,
        mode: str = "hybrid",
        domain: str = "",
        doc_type: str = "",
        status: str = "",
        tag: str = "",
        folder: str = "",
    ) -> list[dict]:
        """Search indexed chunks.

        mode:
          - "hybrid": full BM25 + Dense + Temporal Decay + PPR
          - "bm25":   pure lexical BM25
          - "dense":  pure dense cosine similarity
          - "rrf":    Reciprocal Rank Fusion (BM25 + Dense, no decay/PPR)
        """
        if mode == "rrf":
            return self.rrf_search(query, limit=limit)

        allowed = self._allowed_files(domain=domain, doc_type=doc_type, status=status, tag=tag, folder=folder)
        if allowed is not None and not allowed:
            return []

        now = time.time()
        use_dense = self.embedder.enabled and mode != "bm25"
        use_lex = mode != "dense"
        use_decay = mode == "hybrid" and recency_bias > 0.0
        use_ppr = mode == "hybrid"

        if not use_dense:
            eff_alpha = 1.0
        elif not use_lex:
            eff_alpha = 0.0
        else:
            eff_alpha = self.cfg.alpha if alpha is None else alpha

        lam = self.cfg.lambda_decay * max(recency_bias, 0.0) * 2.0

        lex_hits = lexical_search(self.store, query, limit=max(limit * 6, 30)) if use_lex else []
        if allowed is not None:
            lex_hits = [h for h in lex_hits if h["filepath"] in allowed]
        lex_rank = {h["chunk_id"]: -h["bm25_rank"] for h in lex_hits}

        cand: dict[str, dict] = {h["chunk_id"]: h for h in lex_hits}
        dense_all = self._dense_scores_all(query) if use_dense else {}

        if dense_all:
            top_dense_ids = sorted(dense_all.keys(), key=lambda cid: dense_all[cid], reverse=True)
            added = 0
            cap = max(limit * 10, 80)
            for cid in top_dense_ids:
                if cid in cand:
                    continue
                c = self.store.get_chunk(cid)
                if not c:
                    continue
                if allowed is not None and c["filepath"] not in allowed:
                    continue
                cand[cid] = c
                added += 1
                if added >= cap:
                    break

        if not cand:
            for c in self.store.all_chunks():
                if allowed is not None and c["filepath"] not in allowed:
                    continue
                cand[c["chunk_id"]] = c
                if len(cand) >= max(limit * 2, 10):
                    break

        chunks = list(cand.values())
        if not chunks:
            return []

        lex_norm = _normalize_hits(lex_rank, floor=0.2)
        den_vals = [dense_all.get(c["chunk_id"], 0.0) for c in chunks]
        den_norm = dict(zip([c["chunk_id"] for c in chunks], _minmax_dense(den_vals)))

        g = self.cached_graph() if (use_ppr or expand_links) else None
        ppr: dict[str, float] = {}
        if use_ppr and g is not None:
            pre = sorted(
                chunks,
                key=lambda c: eff_alpha * lex_norm.get(c["chunk_id"], 0.0) + (1 - eff_alpha) * den_norm.get(c["chunk_id"], 0.0),
                reverse=True,
            )[:5]
            ppr = personalized_pagerank(g, [c["filepath"] for c in pre])

        scored = []
        for c in chunks:
            cid = c["chunk_id"]
            hybrid = eff_alpha * lex_norm.get(cid, 0.0) + (1 - eff_alpha) * den_norm.get(cid, 0.0)
            if use_decay:
                eff_ts = self.store.effective_timestamp(c)
                age_days = max((now - eff_ts) / 86400.0, 0.0)
                decay = math.exp(-lam * age_days)
            else:
                decay = 1.0
            ppr_val = ppr.get(c["filepath"], 0.0) if use_ppr else 0.0
            boost = 1.0 + self.cfg.beta * ppr_val
            final = hybrid * decay * boost
            scored.append({
                **c,
                "score": round(final, 6),
                "hybrid": round(hybrid, 4),
                "decay": round(decay, 4),
                "ppr": round(ppr_val, 4),
            })

        scored.sort(key=lambda d: d["score"], reverse=True)
        top = scored[:limit]

        if expand_links and top and g is not None and mode == "hybrid":
            top = self._expand_with_parents(top, g, limit)
        return top

    def _expand_with_parents(self, top: list[dict], g: Any, limit: int) -> list[dict]:
        seen = {d["chunk_id"] for d in top}
        extras: list[dict] = []
        for d in top[:3]:
            if d["filepath"] not in g:
                continue
            for parent in sorted(g.successors(d["filepath"])):
                if len(extras) >= 2:
                    break
                pc = self.store.conn.execute(
                    "SELECT * FROM chunks WHERE filepath=? ORDER BY mtime DESC LIMIT 1", (parent,)
                ).fetchone()
                if pc and pc["chunk_id"] not in seen:
                    seen.add(pc["chunk_id"])
                    extras.append({
                        **dict(pc),
                        "score": round(d["score"] * 0.5, 6),
                        "via_link": f"{d['filepath']} -> {parent}",
                    })
        return top + extras[:2] if extras else top

    # -- RRF ablation ---------------------------------------------------
    def rrf_search(self, query: str, limit: int = 5, k: int | None = None) -> list[dict]:
        k = self.cfg.rrf_k if k is None else k
        lex_hits = lexical_search(self.store, query, limit=max(limit * 6, 30))
        chunks = {h["chunk_id"]: h for h in lex_hits}
        dense_all = self._dense_scores_all(query)
        for cid in sorted(dense_all.keys(), key=lambda x: dense_all[x], reverse=True)[: max(limit * 10, 80)]:
            if cid not in chunks:
                c = self.store.get_chunk(cid)
                if c:
                    chunks[cid] = c
        cl = list(chunks.values())
        lex_order = {h["chunk_id"]: i + 1 for i, h in enumerate(lex_hits)}
        den_order = {
            c["chunk_id"]: i + 1
            for i, c in enumerate(sorted(cl, key=lambda c: dense_all.get(c["chunk_id"], 0.0), reverse=True))
        }
        fused = []
        for c in cl:
            s = 0.0
            if c["chunk_id"] in lex_order:
                s += 1.0 / (k + lex_order[c["chunk_id"]])
            if dense_all and c["chunk_id"] in den_order:
                s += 1.0 / (k + den_order[c["chunk_id"]])
            fused.append({**c, "score": round(s, 6)})
        fused.sort(key=lambda d: d["score"], reverse=True)
        return fused[:limit]

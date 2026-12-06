---
date: 2026-09-01
tags: [architecture, decisions]
---

# OmniMemory Architecture

Decision: hybrid retrieval wins over flat vector search.
Lexical precision via **SQLite FTS5 BM25**, semantic intuition via
ONNX `bge-small-en-v1.5` embeddings, topology weight via
Personalized PageRank over [[Decisions MOC]].

## Storage

SQLite with FTS5 (`porter unicode61`) for exact keyword and
code-identifier recall (`query_memory`, `max-tokens`). Vectors stored
as float32 blobs in the same file — zero services, zero API keys.

## Scoring

FinalScore = [α·BM25 + (1−α)·Dense] · e^(−λ·age) · (1 + β·PPR).
Defaults: α=0.4, t½=30d, β=0.5. See [[Scoring Notes]].

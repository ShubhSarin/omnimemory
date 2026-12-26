# OmniMemory — Local Temporal Graph Memory & Surgical Vault MCP Server

Persistent, local, **0 GPU VRAM** memory engine and Model Context Protocol (MCP) server (**0.75 ms BM25 · ~10 ms hash-hybrid · ~183 ms CPU ONNX-hybrid**) for **Claude Code, OpenCode, Cursor**, and any MCP-compatible coding agent.
Bridges **exact lexical search** (SQLite FTS5 BM25), **pluggable local semantic retrieval** (`fastembed` ONNX, HTTP `/v1/embeddings` for `llama.cpp`/Ollama, or zero-ML fallback), **temporal link-graph ranking** (NetworkX Personalized PageRank with exponential decay over frontmatter `updated:` dates), and **config-driven surgical Markdown curation**.

```text
 ┌──────────────────────────────────┐
 │    Agent Harness / MCP Client    │  Claude Code · OpenCode · Cursor · Antigravity
 └────────────────┬─────────────────┘
                  │ MCP Tool Call (search, get_context, patch_note, move_note, ...)
                  ▼
 ┌──────────────────────────────────┐
 │      OmniMemory MCP Server       │  omnimemory/server.py (stdio | streamable-http)
 └────────────────┬─────────────────┘
                  │
       ┌──────────┼───────────────┬────────────────────┐
       ▼          ▼               ▼                    ▼
 ┌──────────┐ ┌───────────┐ ┌───────────┐     ┌─────────────────┐
 │ FTS5     │ │ Pluggable │ │ NetworkX  │     │ VaultOps        │
 │ BM25     │ │ Embedder  │ │ Link Graph│     │ outline/section │
 │ keywords │ │ ONNX/HTTP │ │ wikilinks │     │ surgical edits  │
 └────┬─────┘ └─────┬─────┘ └─────┬─────┘     │ write guardrails│
      │ Lexical     │ Cosine      │ Topology  └─────────────────┘
      └─────────────┼─────────────┘
                    ▼
 ┌──────────────────────────────────┐
 │     Unified Scoring Engine       │
 │  versioned cache · time decay    │
 │  Personalized PageRank           │
 └────────────────┬─────────────────┘
                  │ Top-K slices & context
                  ▼
           Markdown / JSON recall
```

## Why OmniMemory?

| Capability | OmniMemory | Mem0 (`mem0ai/mem0`) | Basic Memory (`basicmachines-co/basic-memory`) | Plain Markdown / SQLite RAG |
| --- | --- | --- | --- | --- |
| **Local-only** | Yes (optional Tailscale HTTP mesh; no cloud) | Optional (Cloud-first; OSS library / Docker self-host) | Yes (AGPL-3.0 local-first; optional Cloud) | Yes |
| **GPU / API requirement** | None (CPU ONNX `bge-small-en-v1.5`; optional HTTP `/v1/embeddings` or zero-ML fallback) | LLM + embedding API key by default (or local Ollama + Qdrant) | None for local install (Python/`uv`; optional Milvus / cross-encoder) | Depends on embedder (none if FTS-only) |
| **Storage format** | Plain Markdown + single SQLite DB (FTS5 + BLOB vectors) | Vector DB (e.g., Qdrant) + optional Neo4j + SQL metadata | Plain Markdown + SQLite (FTS5 + `sqlite-vec`) | Markdown chunks + SQLite/vector index |
| **Hybrid BM25 + dense** | Yes (FTS5 BM25 + cosine, linear fusion; RRF mode included) | Yes (`mem0ai[nlp]` adds BM25 + semantic + entity linking) | Yes (title-weighted FTS5 BM25 + `sqlite-vec`) | Typically dense-only or FTS5-only |
| **Temporal decay** | Yes (`exp(-λ·age_days)` over frontmatter `updated:`/`date:`/`created:`) | Partial (dated instances/plans; no frontmatter decay) | No decay (valid-time qualifiers & date filters instead) | No |
| **Graph / PageRank ranking** | Yes (NetworkX Personalized PageRank over `[[wikilinks]]`) | Entity/graph linking (optional Neo4j; no PageRank documented) | Knowledge graph (wikilinks & observations; no PageRank documented) | No |
| **Surgical Markdown editing** | Yes (`patch_note`, `upsert_section`, `update_frontmatter`, `move_note` with wikilink rewrite, `archive_note`) | No (memory/fact records via SDK/API) | Yes (`bm_edit` section/find-replace/metadata edits) | No (usually read-only) |
| **MCP server** | Built-in (`stdio`, `streamable-http`) | Official MCP targets Mem0 Cloud; self-hosted uses third-party servers | Built-in (MCP-native) | Custom |

## Scoring

```text
FinalScore(q, d) = [α·BM25(q, d) + (1 − α)·Dense(q, d)]
                 · exp(−λ · age_days(d))
                 · (1 + β · PPR(d | Sq))
```

- **Lexical normalization:** Only actual BM25 hits are scaled into `[0.2, 1.0]`; non-hits remain `0.0`.
- **Git-safe temporal decay:** `age_days(d)` reads YAML frontmatter `updated:` / `date:` / `created:` before OS `mtime`, so `git pull` on a new machine preserves note age.
- **Versioned in-memory cache:** Embeddings and the NetworkX link graph are cached in memory and auto-invalidated on every write or reindex.

| Param | Default | Meaning |
|---|---|---|
| `α` | `0.4` | Keyword precision vs. semantic similarity |
| `λ = ln 2 / t½` | `t½ = 30d` | Recent decisions supersede stale notes |
| `β` | `0.5` | Cross-referenced hub boost (PPR) |
| `recency_bias` | `0.5` | Per-query decay dial (`0` = off, `1` = 2× base) |

## Installation

```bash
# Core install (lightweight, zero ML wheels — ideal for Termux / minimal servers)
pip install -e .

# Full install with local ONNX embeddings (bge-small-en-v1.5 via fastembed)
pip install -e ".[dense]"

# Development + tests
pip install -e ".[all]"
```

## Quickstart

```bash
omnimemory init ./examples/notes          # index a vault (incremental by mtime+size)
omnimemory query "hybrid retrieval"       # hybrid BM25 + dense + decay + PPR recall
omnimemory stats                          # index counts, backend, write roots, Tailscale info
omnimemory benchmark --synthetic          # reproducible 4-mode ablation benchmark
```

## Vault Configuration (`omnimemory.toml`)

OmniMemory works **zero-config** on any folder. Drop an optional `omnimemory.toml` in a vault root to enable write guardrails, memory/journal conventions, and custom embedding backends without hardcoding personal paths into the package:

```toml
[vault]
db_path = ".omnimemory/memory.db"
write_roots = ["AI", "Memory"]       # omit or leave [] to allow writes anywhere in vault
memory_dir = "Memory"
memory_index = "Memory/MEMORY.md"
journal_file = "Memory/journal.md"
journal_newest_first = true
git_sync = false
extensions = [".md", ".markdown", ".mdx"]

[embeddings]
# auto | fastembed | http | hash | none
embed_backend = "auto"
embedding_model = "BAAI/bge-small-en-v1.5"
# For native Termux llama.cpp (`llama-server --embedding`) or Ollama:
# embed_backend = "http"
# embed_http_url = "http://127.0.0.1:8080/v1/embeddings"

[retrieval]
alpha = 0.4
half_life_days = 30.0
beta = 0.5
```

## MCP Tools

All tools use clean unprefixed names (namespaced by your MCP client under `omnimemory`):

| Category | Tools |
|---|---|
| **Retrieval & Navigation** | `search`, `get_context`, `query_notes`, `timeline`, `graph`, `get_outline`, `read_section`, `reindex` |
| **Surgical Curation** | `create_note`, `patch_note`, `upsert_section`, `update_frontmatter`, `move_note` (auto-rewrites `[[wikilinks]]`), `archive_note` |
| **Memory & Sync** | `append_journal`, `recent_journal`, `update_memory`, `sync_vault` (opt-in via `git_sync = true`) |

```bash
# stdio (local coding harness)
omnimemory serve --vault /path/to/vault --transport stdio

# streamable-HTTP over Tailscale
omnimemory serve --vault /path/to/vault --transport http --port 8766 --tailscale

# ready-to-paste MCP client JSON
omnimemory config-gen --target antigravity --vault /path/to/vault
omnimemory config-gen --target claude --vault /path/to/vault
omnimemory config-gen --target hermes --vault /path/to/vault --use-tailscale
```

## Synthetic Ablation Benchmark

Reproduce anytime via `omnimemory benchmark --synthetic`. This is a **small sanity/ablation check** (**9 synthetic docs / 10 chunks / 7 queries** across `exact_code`, `temporal`, `graph_hub`, and `conceptual`), not a generalizable retrieval leaderboard.

Measured with local CPU-only ONNX `BAAI/bge-small-en-v1.5` (`111.9 MB` RSS, **`0 MB` VRAM**, `1.38 s` warm index time):

| Mode | Recall@1 | Recall@3 | MRR | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25` (lexical only) | 0.714 | 1.000 | 0.857 | 0.75 | 1.71 |
| `dense` (`bge-small-en-v1.5` ONNX) | 0.857 | 1.000 | 0.905 | 125.64 | 177.46 |
| `rrf` (BM25 + Dense, no decay/PPR) | 0.571 | 1.000 | 0.786 | 140.58 | 248.62 |
| **`hybrid` (BM25 + Dense + Decay + PPR)** | **1.000** | **1.000** | **1.000** | **182.99** | **230.94** |

Zero-ML `hash` fallback (warm, no `fastembed`/`onnxruntime`; `65.85 ms` index time): `bm25` `0.73 ms` p50, `hash-hybrid` **`10.08 ms` p50 / `10.36 ms` p95** (first cold `hybrid` call has a one-time `networkx.pagerank` / `scipy` import cost).

## Verification

```bash
pytest -v
```

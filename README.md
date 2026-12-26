# OmniMemory — Local Temporal Graph Memory & Surgical Vault MCP Server

Persistent, local, **0 GPU VRAM** memory engine and Model Context Protocol (MCP) server (**<15 ms/query**) for **Claude Code, OpenCode, Cursor**, and any MCP-compatible coding agent.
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

Reproduce anytime via `omnimemory benchmark --synthetic` (evaluates exact error-code recall, temporal supersession via frontmatter `updated:`, graph hub authority, and conceptual queries using local ONNX `BAAI/bge-small-en-v1.5`):

| Mode | Recall@1 | Recall@3 | MRR |
|---|---:|---:|---:|
| `bm25` (lexical only) | 0.714 | 1.000 | 0.857 |
| `dense` (`bge-small-en-v1.5` ONNX) | 0.857 | 1.000 | 0.905 |
| `rrf` (BM25 + Dense, no decay/PPR) | 0.571 | 1.000 | 0.786 |
| **`hybrid` (BM25 + Dense + Decay + PPR)** | **1.000** | **1.000** | **1.000** |

## Verification

```bash
pytest -v
```

"""Reproducible synthetic ablation benchmark (zero personal data).

Evaluates 4 retrieval modes across 4 query categories:
  - exact_code: exact error codes / config identifiers (tests lexical precision)
  - temporal:   superseded vs. current architecture decisions via frontmatter `updated:`
  - graph_hub:  heavily cross-referenced hub notes vs. unlinked drafts (tests PPR)
  - conceptual: multi-concept synthesis queries
"""
from __future__ import annotations

import datetime as _dt
import os
import tempfile
import time
from typing import Any

from omnimemory.config import OmniConfig
from omnimemory.indexer.watcher import index_directory
from omnimemory.retrieval.dense import EmbeddingEngine
from omnimemory.retrieval.ranker import Ranker
from omnimemory.storage.db import Store


def _date_ago(days: int) -> str:
    return (_dt.date.today() - _dt.timedelta(days=days)).isoformat()


def _build_synthetic_vault(root: str) -> list[tuple[str, str, str]]:
    """Populate a synthetic engineering vault and return (category, query, expected_filepath)."""
    docs = {
        "architecture/storage-v1.md": f"""---
title: Storage Engine v1 (Deprecated)
type: decision
domain: systems
status: archived
updated: {_date_ago(240)}
---
# Storage Engine v1

We initially evaluated storing agent memory in flat JSON files on disk for simplicity.
""",
        "architecture/storage-v2.md": f"""---
title: Storage Engine v2 (Current)
type: decision
domain: systems
status: active
updated: {_date_ago(2)}
---
# Storage Engine v2

Current decision: store agent memory in SQLite with FTS5 WAL mode (`wal_autocheckpoint=1000`).
Supersedes [[architecture/storage-v1]]. See [[architecture/system-hub]].
""",
        "architecture/system-hub.md": f"""---
title: Distributed Agent Memory Architecture Hub
type: index
domain: systems
status: active
updated: {_date_ago(5)}
---
# Distributed Agent Memory Architecture Hub

Canonical overview of the retrieval pipeline, chunking boundaries, and transport mesh.
Links: [[architecture/storage-v2]], [[runbooks/db-incidents]], [[guides/mcp-transport]], [[guides/embedding-tuning]].
""",
        "architecture/draft-notes.md": f"""---
title: Unlinked Scratchpad
type: log
domain: systems
status: archived
updated: {_date_ago(180)}
---
# Unlinked Scratchpad

Rough thoughts on distributed agent memory architecture and chunking boundaries from early brainstorming.
""",
        "runbooks/db-incidents.md": f"""---
title: Database Incident Runbook
type: guide
domain: ops
status: active
updated: {_date_ago(10)}
---
# Database Incident Runbook

## Connection Pool Exhaustion

When `ERR_POOL_EXHAUSTED_4291` fires in worker logs, reduce `max_overflow` and check long transactions.
References [[architecture/system-hub]].
""",
        "guides/mcp-transport.md": f"""---
title: MCP Transport & Tailscale Mesh
type: guide
domain: systems
status: active
updated: {_date_ago(7)}
---
# MCP Transport & Tailscale Mesh

Use stdio for local coding harnesses and streamable-HTTP over Tailscale MagicDNS for remote devices.
See [[architecture/system-hub]].
""",
        "guides/embedding-tuning.md": f"""---
title: Embedding Model Selection
type: guide
domain: ml
status: active
updated: {_date_ago(4)}
---
# Embedding Model Selection

For CPU-only laptops, `bge-small-en-v1.5` via ONNX Runtime gives 384-d vectors under 15ms without PyTorch VRAM overhead.
Linked to [[architecture/system-hub]].
""",
        "guides/deploy-v1.md": f"""---
title: Deployment Strategy v1
type: decision
domain: ops
status: archived
updated: {_date_ago(210)}
---
# Deployment Strategy v1

Old deployment strategy: manual rsync script triggered over SSH.
""",
        "guides/deploy-v2.md": f"""---
title: Deployment Strategy v2
type: decision
domain: ops
status: active
updated: {_date_ago(1)}
---
# Deployment Strategy v2

Current deployment strategy: declarative container build with automated health checks and rollback.
See [[architecture/system-hub]].
""",
    }
    for rel, content in docs.items():
        full = os.path.join(root, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)

    return [
        ("exact_code", "ERR_POOL_EXHAUSTED_4291", "runbooks/db-incidents.md"),
        ("exact_code", "wal_autocheckpoint", "architecture/storage-v2.md"),
        ("temporal", "agent memory storage engine decision", "architecture/storage-v2.md"),
        ("temporal", "deployment strategy", "guides/deploy-v2.md"),
        ("graph_hub", "distributed agent memory architecture chunking boundaries", "architecture/system-hub.md"),
        ("conceptual", "Tailscale MagicDNS streamable HTTP remote devices", "guides/mcp-transport.md"),
        ("conceptual", "CPU laptop ONNX 384-d vectors without PyTorch VRAM", "guides/embedding-tuning.md"),
    ]


def run_synthetic_benchmark(backend: str = "auto") -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="omnimemory-bench-") as tmp:
        vault = os.path.join(tmp, "vault")
        os.makedirs(vault)
        queries = _build_synthetic_vault(vault)

        cfg = OmniConfig(
            vault_path=vault,
            db_path=os.path.join(tmp, "bench.db"),
            embed_backend=backend,
            half_life_days=30.0,
        )
        store = Store(cfg.resolved_db_path())
        emb = EmbeddingEngine(
            model_name=cfg.embedding_model,
            dim=cfg.embedding_dim,
            backend=cfg.effective_embed_backend(),
        )
        index_directory(vault, store, emb if emb.enabled else None, incremental=False)
        ranker = Ranker(store, emb, cfg)

        modes_out: dict[str, Any] = {}
        for mode in ("bm25", "dense", "rrf", "hybrid"):
            if mode in ("dense", "rrf") and not emb.enabled:
                continue
            r1 = r3 = 0
            mrr_sum = 0.0
            lat_ms: list[float] = []
            for _cat, q, want in queries:
                t0 = time.perf_counter()
                hits = ranker.search(q, limit=5, recency_bias=0.5, expand_links=False, mode=mode)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                paths = [h["filepath"] for h in hits]
                if paths and paths[0] == want:
                    r1 += 1
                if want in paths[:3]:
                    r3 += 1
                if want in paths:
                    mrr_sum += 1.0 / (paths.index(want) + 1)
            lat_ms.sort()
            n = len(queries)
            modes_out[mode] = {
                "recall@1": round(r1 / n, 3),
                "recall@3": round(r3 / n, 3),
                "mrr": round(mrr_sum / n, 3),
                "p50_ms": round(lat_ms[n // 2], 2),
                "p95_ms": round(lat_ms[min(n - 1, int(n * 0.95))], 2),
            }
        store.close()
        return {
            "queries": len(queries),
            "embed_backend": emb.backend,
            "modes": modes_out,
        }

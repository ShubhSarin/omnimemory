"""OmniMemory MCP Server — Hybrid Temporal-Graph Retrieval + Surgical Vault Curation."""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Optional

try:
    from mcp.server.fastmcp import FastMCP as _Server
except ImportError:
    from mcp.server.mcpserver import MCPServer as _Server

from omnimemory.config import OmniConfig, load_config
from omnimemory.graph.topology import neighborhood
from omnimemory.indexer.watcher import index_directory
from omnimemory.retrieval.dense import EmbeddingEngine
from omnimemory.retrieval.ranker import Ranker
from omnimemory.storage.db import Store
from omnimemory.vault.ops import VaultOps

_INSTRUCTIONS = (
    "OmniMemory: local temporal-graph memory & surgical vault MCP server. "
    "Use get_context(topic) or search(query) for hybrid BM25 + semantic + temporal + PageRank recall. "
    "Before reading long notes, call get_outline(path) then read_section(path, heading). "
    "Prefer surgical edits (patch_note, upsert_section, update_frontmatter, move_note) over full rewrites."
)

mcp: _Server = _Server("omnimemory", instructions=_INSTRUCTIONS)

_state: dict[str, Any] = {}


def _ctx() -> tuple[Store, Ranker, OmniConfig, VaultOps]:
    if "ranker" not in _state:
        cfg = load_config(os.environ.get("OMNIMEMORY_VAULT", ""))
        store = Store(cfg.resolved_db_path())
        embedder = EmbeddingEngine(
            model_name=cfg.embedding_model,
            dim=cfg.embedding_dim,
            disable_dense=cfg.disable_dense,
            backend=cfg.effective_embed_backend(),
            http_url=cfg.embed_http_url,
            http_api_key=cfg.embed_http_api_key,
        )
        ranker = Ranker(store, embedder, cfg)
        ops = VaultOps(cfg, store, ranker, embedder)
        _state.update(store=store, ranker=ranker, cfg=cfg, embedder=embedder, ops=ops)
    elif "ops" not in _state:
        _state["ops"] = VaultOps(_state["cfg"], _state["store"], _state["ranker"], _state["embedder"])
    return _state["store"], _state["ranker"], _state["cfg"], _state["ops"]


def _fmt_hits(hits: list[dict]) -> str:
    if not hits:
        return "No matching memories found."
    lines = []
    for i, h in enumerate(hits, 1):
        via = f" _(via {h['via_link']})_" if h.get("via_link") else ""
        body = h["content"][:800].strip()
        lines.append(
            f"### {i}. `{h['filepath']}` — {h.get('heading') or '(top)'} "
            f"(score {h.get('score', 0):.3f}){via}\n{body}"
        )
    return "\n\n".join(lines)


# --------------------------------------------------------------------------- #
# Retrieval & Navigation Tools
# --------------------------------------------------------------------------- #

@mcp.tool()
def search(
    query: str,
    limit: int = 5,
    recency_bias: float = 0.5,
    domain: str = "",
    doc_type: str = "",
    status: str = "",
    tag: str = "",
    folder: str = "",
) -> str:
    """Hybrid lexical + semantic + temporal + PageRank memory recall."""
    _, ranker, _, _ = _ctx()
    hits = ranker.search(
        query,
        limit=max(1, min(limit, 20)),
        recency_bias=max(0.0, min(recency_bias, 1.0)),
        domain=domain,
        doc_type=doc_type,
        status=status,
        tag=tag,
        folder=folder,
    )
    return _fmt_hits(hits)


@mcp.tool()
def get_context(
    topic: str,
    limit: int = 5,
    recency_bias: float = 0.5,
    domain: str = "",
    char_budget: int = 6000,
) -> str:
    """Bundle matching memory slices and top hybrid-ranked notes within a strict budget."""
    _, _, _, ops = _ctx()
    return ops.get_context(
        topic,
        limit=limit,
        recency_bias=recency_bias,
        domain=domain,
        char_budget=max(1000, min(char_budget, 20000)),
    )


@mcp.tool()
def query_notes(
    domain: str = "",
    doc_type: str = "",
    status: str = "",
    tag: str = "",
    folder: str = "",
    limit: int = 25,
) -> str:
    """List notes filtered by YAML frontmatter metadata (domain, type, status, tag, folder)."""
    store, _, _, _ = _ctx()
    rows = store.query_files(
        domain=domain, doc_type=doc_type, status=status, tag=tag, folder=folder, limit=max(1, min(limit, 100))
    )
    if not rows:
        return "No matching notes."
    lines = [f"{len(rows)} note(s):"]
    for i, r in enumerate(rows, 1):
        meta = f"[{r.get('domain', '')}/{r.get('doc_type', '')}/{r.get('status', '')}]"
        summary = f"\n   Summary: {r['summary']}" if r.get("summary") else ""
        lines.append(f"{i}. {meta} {r['title']} (`{r['filepath']}`, updated: {r.get('updated', '')}){summary}")
    return "\n".join(lines)


@mcp.tool()
def timeline(topic: str = "", days: int = 30, limit: int = 20) -> str:
    """Chronologically ordered memory events for a topic (or all recent notes)."""
    store, _, _, _ = _ctx()
    rows = store.timeline(topic, days=max(1, days), limit=max(1, min(limit, 50)))
    if not rows:
        return f"No memory events for '{topic}' in the last {days} days."
    lines = [f"# Timeline: {topic or 'all notes'} (last {days}d)"]
    for r in rows:
        ts = datetime.fromtimestamp(store.effective_timestamp(r)).strftime("%Y-%m-%d")
        lines.append(f"- [{ts}] `{r['filepath']}` — {r.get('heading') or '(top)'}")
    return "\n".join(lines)


@mcp.tool()
def graph(entity: str, depth: int = 1) -> str:
    """Adjacent nodes, backlinks, and hub scores for an entity/note."""
    _, ranker, _, _ = _ctx()
    g = ranker.cached_graph()
    nb = neighborhood(g, entity, depth=max(1, min(depth, 3)))
    if nb["resolved"] is None:
        return f"No graph node matches '{entity}'."
    lines = [
        f"# Graph: `{nb['resolved']}`",
        f"Backlinks ({len(nb['backlinks'])}): " + (", ".join(f"`{b}`" for b in nb["backlinks"]) or "—"),
        f"Forward ({len(nb['forward'])}): " + (", ".join(f"`{b}`" for b in nb["forward"]) or "—"),
        "",
        "## Neighborhood",
    ]
    for n in nb["nodes"]:
        lines.append(f"- `{n['file']}` (in {n['in_degree']}, out {n['out_degree']}, hub {n['hub']})")
    return "\n".join(lines)


@mcp.tool()
def get_outline(path: str) -> str:
    """Inspect a note's frontmatter and heading line ranges before reading sections."""
    _, _, _, ops = _ctx()
    return json.dumps(ops.get_outline(path), indent=2, default=str)


@mcp.tool()
def read_section(path: str, heading: str) -> str:
    """Read a specific heading section from a note without loading the full file."""
    _, _, _, ops = _ctx()
    res = ops.read_section(path, heading)
    return f"# `{res['path']}` (L{res['start_line']}-L{res['end_line']})\n\n{res['content']}"


@mcp.tool()
def reindex(path: Optional[str] = None, full: bool = False) -> str:
    """Incrementally (or fully) sync vault files into the index. Returns stats JSON."""
    store, _, cfg, _ = _ctx()
    vault = path or cfg.vault_path
    if not vault:
        return "No vault configured. Set OMNIMEMORY_VAULT or add omnimemory.toml."
    stats = index_directory(
        vault,
        store,
        _state["embedder"],
        incremental=not full,
        max_chars=cfg.chunk_max_chars,
        skip_dirs=cfg.skip_dirs,
        extensions=cfg.extensions,
    )
    return json.dumps(stats, indent=2)


# --------------------------------------------------------------------------- #
# Surgical Curation & Memory Tools
# --------------------------------------------------------------------------- #

@mcp.tool()
def create_note(
    path: str,
    title: str,
    body: str,
    doc_type: str = "reference",
    domain: str = "",
    status: str = "active",
    tags: Optional[list[str]] = None,
    summary: str = "",
    overwrite: bool = False,
) -> str:
    """Create a markdown note with canonical frontmatter and auto-reindex it."""
    _, _, _, ops = _ctx()
    return json.dumps(
        ops.create_note(
            path=path,
            title=title,
            body=body,
            doc_type=doc_type,
            domain=domain,
            status=status,
            tags=tags,
            summary=summary,
            overwrite=overwrite,
        ),
        indent=2,
    )


@mcp.tool()
def patch_note(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    """Surgically replace exact text in a note and auto-reindex it."""
    _, _, _, ops = _ctx()
    return json.dumps(ops.patch_note(path, old_text, new_text, replace_all=replace_all), indent=2)


@mcp.tool()
def upsert_section(
    path: str,
    heading: str,
    content: str,
    mode: str = "replace",
    level: int = 2,
) -> str:
    """Replace, append to, or prepend inside a heading section (creating it if missing)."""
    _, _, _, ops = _ctx()
    return json.dumps(ops.upsert_section(path, heading, content, mode=mode, level=level), indent=2)


@mcp.tool()
def update_frontmatter(
    path: str,
    updates: dict[str, Any],
    remove: Optional[list[str]] = None,
) -> str:
    """Merge YAML frontmatter fields cleanly without touching the note body."""
    _, _, _, ops = _ctx()
    return json.dumps(ops.update_frontmatter(path, updates, remove=remove), indent=2, default=str)


@mcp.tool()
def move_note(src_path: str, dst_path: str, rewrite_links: bool = True) -> str:
    """Move a note and rewrite incoming [[wikilinks]] across writable vault files."""
    _, _, _, ops = _ctx()
    return json.dumps(ops.move_note(src_path, dst_path, rewrite_links=rewrite_links), indent=2)


@mcp.tool()
def archive_note(path: str) -> str:
    """Mark a note's status as archived in frontmatter and reindex."""
    _, _, _, ops = _ctx()
    return json.dumps(ops.archive_note(path), indent=2, default=str)


@mcp.tool()
def append_journal(entry: str, agent: str = "omnimemory") -> str:
    """Log one terse timestamped entry into the configured journal file."""
    _, _, _, ops = _ctx()
    return json.dumps(ops.append_journal(entry, agent=agent), indent=2)


@mcp.tool()
def recent_journal(limit: int = 15) -> str:
    """Read the most recent entries from the configured journal file."""
    _, _, _, ops = _ctx()
    entries = ops.recent_journal(limit=max(1, min(limit, 100)))
    return "\n".join(entries) if entries else "No journal entries found."


@mcp.tool()
def update_memory(target: str, heading: str, content: str, mode: str = "replace") -> str:
    """Upsert a section inside the configured memory index or memory directory file."""
    _, _, _, ops = _ctx()
    return json.dumps(ops.update_memory(target, heading, content, mode=mode), indent=2)


@mcp.tool()
def sync_vault(message: str = "omnimemory: sync") -> str:
    """Pull, commit, and push the vault git repo (requires git_sync = true in omnimemory.toml)."""
    _, _, _, ops = _ctx()
    return ops.sync_vault(message=message)


def run_http(host: str = "127.0.0.1", port: int = 8766) -> None:
    try:
        mcp.run(transport="streamable-http", host=host, port=port)
    except TypeError:
        if hasattr(mcp, "settings"):
            if hasattr(mcp.settings, "host"):
                mcp.settings.host = host
            if hasattr(mcp.settings, "port"):
                mcp.settings.port = port
        try:
            mcp.run(transport="streamable-http")
        except TypeError:
            mcp.run(transport="sse")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="omnimemory-server")
    ap.add_argument(
        "--transport",
        default=os.environ.get("OMNIMEMORY_TRANSPORT", "stdio"),
        choices=["stdio", "http", "sse"],
    )
    ap.add_argument("--host", default=os.environ.get("OMNIMEMORY_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("OMNIMEMORY_PORT", "8766")))
    args = ap.parse_args()
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        run_http(host=args.host, port=args.port)


if __name__ == "__main__":
    main()

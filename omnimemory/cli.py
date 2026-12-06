"""OmniMemory CLI: init / query / serve / config-gen / stats / benchmark."""
from __future__ import annotations

import json
import os
import sys
import time

import click

from omnimemory.config import OmniConfig, load_config
from omnimemory.indexer.watcher import index_directory
from omnimemory.retrieval.dense import EmbeddingEngine
from omnimemory.retrieval.ranker import Ranker
from omnimemory.storage.db import Store


def _open(vault: str = "", db: str = "") -> tuple[Store, Ranker, OmniConfig, EmbeddingEngine]:
    cfg = load_config(vault, db)
    if not cfg.vault_path and vault:
        cfg.vault_path = vault
    store = Store(cfg.resolved_db_path())
    emb = EmbeddingEngine(
        model_name=cfg.embedding_model,
        dim=cfg.embedding_dim,
        disable_dense=cfg.disable_dense,
        backend=cfg.effective_embed_backend(),
        http_url=cfg.embed_http_url,
        http_api_key=cfg.embed_http_api_key,
    )
    return store, Ranker(store, emb, cfg), cfg, emb


@click.group()
@click.version_option("0.2.0", prog_name="omnimemory")
def cli() -> None:
    """Local temporal-graph memory & surgical vault MCP for autonomous agents."""


@cli.command()
@click.argument("directory")
@click.option("--db", default="", help="Override sqlite path")
@click.option("--no-embed", is_flag=True, help="Skip dense embeddings (BM25 + temporal + PPR only)")
@click.option("--backend", default="", help="Embedding backend: auto | fastembed | http | hash | none")
def init(directory: str, db: str, no_embed: bool, backend: str) -> None:
    """Index DIRECTORY of markdown/code notes into a local memory db."""
    vault = os.path.abspath(directory)
    if not os.path.isdir(vault):
        click.echo(f"error: not a directory: {vault}", err=True)
        sys.exit(1)
    cfg = load_config(vault, db)
    cfg.vault_path = vault
    if no_embed:
        cfg.embed_backend = "none"
    elif backend:
        cfg.embed_backend = backend
    if not os.path.isfile(os.path.join(vault, "omnimemory.toml")):
        cfg.save(os.path.join(vault, ".omnimemory", "config.json"))
    store = Store(cfg.resolved_db_path())
    emb = EmbeddingEngine(
        model_name=cfg.embedding_model,
        dim=cfg.embedding_dim,
        disable_dense=cfg.disable_dense,
        backend=cfg.effective_embed_backend(),
        http_url=cfg.embed_http_url,
        http_api_key=cfg.embed_http_api_key,
    )
    stats = index_directory(
        vault,
        store,
        emb if emb.enabled else None,
        incremental=False,
        max_chars=cfg.chunk_max_chars,
        skip_dirs=cfg.skip_dirs,
        extensions=cfg.extensions,
    )
    stats["db"] = store.db_path
    stats["backend"] = emb.backend
    click.echo(json.dumps(stats, indent=2))


@cli.command()
@click.argument("query")
@click.option("--vault", default="", help="Vault dir (or set OMNIMEMORY_VAULT)")
@click.option("--limit", "-k", default=5, show_default=True)
@click.option("--recency-bias", default=0.5, show_default=True, help="0=no decay … 1=strong recency")
@click.option("--mode", type=click.Choice(["hybrid", "bm25", "dense", "rrf"]), default="hybrid", show_default=True)
@click.option("--json-out", "as_json", is_flag=True, help="Emit raw JSON hits")
def query(query: str, vault: str, limit: int, recency_bias: float, mode: str, as_json: bool) -> None:
    """Ask local memory: hybrid recall over the indexed vault."""
    _, ranker, _, _ = _open(vault or os.environ.get("OMNIMEMORY_VAULT", ""))
    t0 = time.time()
    hits = ranker.search(query, limit=limit, recency_bias=recency_bias, mode=mode)
    dt_ms = (time.time() - t0) * 1000
    if as_json:
        click.echo(json.dumps(hits, indent=2))
        return
    click.echo(f"# {len(hits)} memories ({dt_ms:.1f} ms, mode={mode})\n")
    for i, h in enumerate(hits, 1):
        via = f" [via {h['via_link']}]" if h.get("via_link") else ""
        click.echo(
            f"## {i}. {h['filepath']} — {h.get('heading') or '(top)'} "
            f"(score {h.get('score', 0):.3f}){via}"
        )
        click.echo(h["content"][:600].strip() + "\n")


@cli.command()
@click.option("--vault", default="", help="Vault dir (or OMNIMEMORY_VAULT)")
@click.option("--transport", type=click.Choice(["stdio", "http"]), default="stdio", show_default=True)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8766, show_default=True)
@click.option("--tailscale", is_flag=True, help="Expose over tailnet via `tailscale serve`")
def serve(vault: str, transport: str, host: str, port: int, tailscale: bool) -> None:
    """Run the MCP server (stdio for local harnesses, http for tailnet peers)."""
    if vault:
        os.environ["OMNIMEMORY_VAULT"] = os.path.abspath(vault)
    os.environ["OMNIMEMORY_TRANSPORT"] = transport
    os.environ["OMNIMEMORY_HOST"] = host
    os.environ["OMNIMEMORY_PORT"] = str(port)
    if tailscale:
        from omnimemory.tailscale.network import mesh_info
        from omnimemory.tailscale.serve import expose

        click.echo(json.dumps({"tailscale_serve": expose(port), "mesh": mesh_info(port)}, indent=2))
    from omnimemory.server import mcp as _mcp

    if transport == "stdio":
        _mcp.run(transport="stdio")
    else:
        if hasattr(_mcp, "settings"):
            _mcp.settings.host = host
            _mcp.settings.port = port
        try:
            _mcp.run(transport="streamable-http")
        except TypeError:
            _mcp.run(transport="sse")


@cli.command("config-gen")
@click.option("--target", type=click.Choice(["claude", "antigravity", "hermes", "generic"]),
              default="generic", show_default=True)
@click.option("--vault", default="", help="Vault dir indexed by the server")
@click.option("--use-tailscale", is_flag=True, help="Use MagicDNS endpoint instead of stdio")
@click.option("--port", default=8766, show_default=True)
def config_gen(target: str, vault: str, use_tailscale: bool, port: int) -> None:
    """Print ready-to-paste MCP client JSON for Claude/Antigravity/Hermes."""
    server_cmd = [sys.executable, "-m", "omnimemory.server"]
    env = {"OMNIMEMORY_VAULT": os.path.abspath(vault) if vault else "<VAULT_PATH>"}
    if use_tailscale:
        from omnimemory.tailscale.network import mesh_info

        url = mesh_info(port)["http_endpoint"]
        client = {"mcpServers": {"omnimemory": {"type": "http", "url": url}}}
    elif target == "claude":
        client = {"mcpServers": {"omnimemory": {"command": server_cmd[0], "args": server_cmd[1:], "env": env, "type": "stdio"}}}
    elif target == "antigravity":
        client = {"mcpServers": {"omnimemory": {"type": "stdio", "command": server_cmd[0], "args": server_cmd[1:], "env": env}}}
    elif target == "hermes":
        client = {"mcp_servers": {"omnimemory": {"command": server_cmd[0], "args": server_cmd[1:], "env": env}}}
    else:
        client = {"mcpServers": {"omnimemory": {"command": server_cmd[0], "args": server_cmd[1:], "env": env}}}
    click.echo(json.dumps(client, indent=2))


@cli.command()
@click.option("--vault", default="")
def stats(vault: str) -> None:
    """Show index counts, config, and tailscale mesh status."""
    store, _, cfg, emb = _open(vault or os.environ.get("OMNIMEMORY_VAULT", ""))
    from omnimemory.tailscale.network import mesh_info

    click.echo(json.dumps({
        **store.count(),
        "db": store.db_path,
        "vault": cfg.vault_path,
        "embed_backend": emb.backend,
        "write_roots": cfg.write_roots,
        "mesh": mesh_info(cfg.http_port),
    }, indent=2))


@cli.command()
@click.option("--vault", default="", help="Vault dir (or OMNIMEMORY_VAULT)")
@click.option("--synthetic", is_flag=True, help="Run the reproducible synthetic ablation benchmark")
@click.option("--n", default=20, show_default=True, help="Queries to sample for vault latency test")
def benchmark(vault: str, synthetic: bool, n: int) -> None:
    """Run ablation benchmark (BM25 vs Dense vs RRF vs Hybrid+Temporal+PPR)."""
    if synthetic:
        from omnimemory.benchmark import run_synthetic_benchmark

        click.echo(json.dumps(run_synthetic_benchmark(), indent=2))
        return

    import random
    import re

    store, ranker, _, _ = _open(vault or os.environ.get("OMNIMEMORY_VAULT", ""))
    chunks = store.all_chunks()
    if not chunks:
        click.echo("empty index — run `omnimemory init <dir>` first", err=True)
        sys.exit(1)
    rng = random.Random(42)
    probes = []
    for c in rng.sample(chunks, min(len(chunks), max(n, 5))):
        toks = [t for t in re.findall(r"[A-Za-z]{4,}", c["content"]) if len(t) > 4]
        if toks:
            probes.append((rng.choice(toks), c["chunk_id"]))
    probes = probes[:n]
    results = {}
    for mode in ("bm25", "dense", "rrf", "hybrid"):
        lat, hits_k = [], 0
        for term, want in probes:
            t0 = time.time()
            got = ranker.search(term, limit=5, recency_bias=0.0, expand_links=False, mode=mode)
            lat.append((time.time() - t0) * 1000)
            if any(h["chunk_id"] == want for h in got):
                hits_k += 1
        lat.sort()
        p50 = lat[len(lat) // 2] if lat else 0.0
        p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else 0.0
        results[mode] = {
            "recall@5": round(hits_k / max(len(probes), 1), 3),
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
        }
    click.echo(json.dumps({
        "probes": len(probes),
        "embed_backend": ranker.embedder.backend,
        "counts": store.count(),
        "modes": results,
    }, indent=2))


def main() -> None:
    cli()


if __name__ == "__main__":
    main()

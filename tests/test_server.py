"""MCP server tool tests: call unified unprefixed tool functions against a temp vault."""
import asyncio
import json
import os

import pytest

os.environ["OMNIMEMORY_DISABLE_DENSE"] = "1"

import omnimemory.server as srv
from omnimemory.config import OmniConfig
from omnimemory.indexer.watcher import index_directory
from omnimemory.retrieval.dense import EmbeddingEngine
from omnimemory.retrieval.ranker import Ranker
from omnimemory.storage.db import Store
from omnimemory.vault.ops import VaultOps


@pytest.fixture()
def live(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / "Notes").mkdir(parents=True)
    (vault / "Memory").mkdir(parents=True)
    (vault / "ReadOnly").mkdir(parents=True)
    (vault / "Notes" / "omnimemory-spec.md").write_text(
        "---\ntitle: OmniMemory Spec\ntype: project\ndomain: systems\nstatus: active\nupdated: 2026-12-01\n---\n\n"
        "# OmniMemory Spec\n\nHybrid retrieval with BM25 and dense vectors.\nSee [[arch]].\n\n"
        "## Architecture\n\nThree-stage ranker.\n",
        encoding="utf-8",
    )
    (vault / "Notes" / "arch.md").write_text(
        "---\ntitle: Arch\ntype: concept\ndomain: systems\nstatus: active\nupdated: 2026-12-01\n---\n\n"
        "# Arch\n\nSQLite FTS5 plus PageRank hubs.\n",
        encoding="utf-8",
    )
    (vault / "Memory" / "journal.md").write_text(
        "# Journal\n\n- [2026-12-01 10:00] seed: Initial entry\n",
        encoding="utf-8",
    )
    (vault / "ReadOnly" / "locked.md").write_text("# Locked\n\nDo not edit.\n", encoding="utf-8")

    monkeypatch.setenv("OMNIMEMORY_VAULT", str(vault))
    cfg = OmniConfig(
        vault_path=str(vault),
        db_path=str(tmp_path / "m.db"),
        disable_dense=True,
        write_roots=["Notes", "Memory"],
        memory_dir="Memory",
        journal_file="Memory/journal.md",
    )
    store = Store(cfg.resolved_db_path())
    emb = EmbeddingEngine(disable_dense=True)
    index_directory(str(vault), store, emb, incremental=False)
    ranker = Ranker(store, emb, cfg)
    ops = VaultOps(cfg, store, ranker, emb)
    srv._state.clear()
    srv._state.update(store=store, ranker=ranker, cfg=cfg, embedder=emb, ops=ops)
    yield vault
    store.close()
    srv._state.clear()


def _unwrap(out) -> str:
    if isinstance(out, str):
        return out
    if isinstance(out, (list, tuple)):
        return "\n".join(getattr(b, "text", None) or str(b) for b in out if b)
    return str(out)


@pytest.mark.asyncio()
async def test_search_and_context_tools(live):
    res = srv.search("BM25 dense hybrid", domain="systems")
    text = _unwrap(await res if asyncio.iscoroutine(res) else res)
    assert "omnimemory-spec.md" in text

    ctx = srv.get_context("BM25 hybrid retrieval")
    ctx_text = _unwrap(await ctx if asyncio.iscoroutine(ctx) else ctx)
    assert "Top Ranked Notes" in ctx_text
    assert "omnimemory-spec.md" in ctx_text


@pytest.mark.asyncio()
async def test_timeline_graph_outline_section_tools(live):
    tl = _unwrap(srv.timeline("hybrid", 30))
    assert "Timeline" in tl

    gr = _unwrap(srv.graph("omnimemory-spec", 1))
    assert "arch.md" in gr or "Backlinks" in gr

    ol = json.loads(_unwrap(srv.get_outline("Notes/omnimemory-spec.md")))
    assert any(s["heading"] == "Architecture" for s in ol["sections"])

    sec = _unwrap(srv.read_section("Notes/omnimemory-spec.md", "Architecture"))
    assert "Three-stage ranker." in sec


@pytest.mark.asyncio()
async def test_surgical_write_and_guardrail_tools(live):
    created = json.loads(_unwrap(srv.create_note("Notes/new.md", "New Note", "# New Note\n\nHello.\n", domain="systems")))
    assert created["status"] == "created"

    patched = json.loads(_unwrap(srv.patch_note("Notes/new.md", "Hello.", "Updated body.")))
    assert patched["replacements"] == 1

    upserted = json.loads(_unwrap(srv.upsert_section("Notes/new.md", "Decisions", "Use TOML config.", mode="replace")))
    assert upserted["status"] == "inserted"

    j = json.loads(_unwrap(srv.append_journal("Shipped v0.2", agent="test")))
    assert j["status"] == "logged"
    recent = _unwrap(srv.recent_journal(5))
    assert recent.splitlines()[0].endswith("Shipped v0.2")

    with pytest.raises(PermissionError):
        srv.patch_note("ReadOnly/locked.md", "Do not edit.", "Hacked")


@pytest.mark.asyncio()
async def test_reindex_and_query_notes(live):
    out = _unwrap(srv.reindex(None))
    assert "files_seen" in out
    qn = _unwrap(srv.query_notes(domain="systems", status="active"))
    assert "OmniMemory Spec" in qn

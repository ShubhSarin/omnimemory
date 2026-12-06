"""Tests for TOML config, ranker bugfixes/caching, pluggable embedder, vault ops, and benchmark."""
import datetime as _dt
import os
import time

import pytest

from omnimemory.benchmark import run_synthetic_benchmark
from omnimemory.config import OmniConfig, load_config
from omnimemory.indexer.watcher import index_directory
from omnimemory.retrieval.dense import EmbeddingEngine
from omnimemory.retrieval.ranker import Ranker
from omnimemory.storage.db import Store
from omnimemory.vault.ops import VaultOps


def test_toml_config_loading(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNIMEMORY_DISABLE_DENSE", raising=False)
    (tmp_path / "omnimemory.toml").write_text(
        '[vault]\nwrite_roots = ["AI", "Memory"]\njournal_file = "Memory/journal.md"\ngit_sync = true\n\n'
        '[embeddings]\nembed_backend = "none"\n\n'
        '[retrieval]\nhalf_life_days = 45.0\n',
        encoding="utf-8",
    )
    cfg = load_config(str(tmp_path))
    assert cfg.write_roots == ["AI", "Memory"]
    assert cfg.journal_file == "Memory/journal.md"
    assert cfg.git_sync is True
    assert cfg.effective_embed_backend() == "none"
    assert cfg.half_life_days == 45.0


def test_frontmatter_updated_drives_temporal_decay_even_with_equal_mtime(tmp_path):
    v = tmp_path / "vault"
    v.mkdir()
    old_date = (_dt.date.today() - _dt.timedelta(days=180)).isoformat()
    new_date = (_dt.date.today() - _dt.timedelta(days=1)).isoformat()
    (v / "old.md").write_text(f"---\nupdated: {old_date}\n---\n# Engine\n\nVector index design.\n", encoding="utf-8")
    (v / "new.md").write_text(f"---\nupdated: {new_date}\n---\n# Engine\n\nVector index design.\n", encoding="utf-8")
    now = time.time()
    os.utime(v / "old.md", (now, now))
    os.utime(v / "new.md", (now, now))

    cfg = OmniConfig(vault_path=str(v), db_path=str(tmp_path / "m.db"), embed_backend="none", half_life_days=30.0)
    store = Store(cfg.resolved_db_path())
    emb = EmbeddingEngine(backend="none")
    index_directory(str(v), store, None, incremental=False)
    ranker = Ranker(store, emb, cfg)
    hits = ranker.search("vector index design", limit=5, recency_bias=1.0, expand_links=False)
    assert [h["filepath"] for h in hits[:2]] == ["new.md", "old.md"]
    assert hits[0]["decay"] > hits[1]["decay"]
    store.close()


def test_ranker_versioned_cache_invalidates_on_write(tmp_path):
    v = tmp_path / "vault"
    v.mkdir()
    (v / "a.md").write_text("# Alpha\n\nInitial content.\n", encoding="utf-8")
    cfg = OmniConfig(vault_path=str(v), db_path=str(tmp_path / "m.db"), disable_dense=True)
    store = Store(cfg.resolved_db_path())
    emb = EmbeddingEngine(disable_dense=True)
    index_directory(str(v), store, emb, incremental=False)
    ranker = Ranker(store, emb, cfg)
    ops = VaultOps(cfg, store, ranker, emb)

    ranker.search("Initial", limit=3)
    v1 = ranker._emb_version
    assert v1 == store.version

    ops.patch_note("a.md", "Initial content.", "Quantum telemetry payload.")
    assert store.version > v1
    hits = ranker.search("Quantum telemetry", limit=3, expand_links=False)
    assert hits and hits[0]["filepath"] == "a.md"
    assert ranker._emb_version == store.version
    store.close()


def test_move_note_rewrites_wikilinks_and_blocks_escape(tmp_path):
    v = tmp_path / "vault"
    (v / "AI").mkdir(parents=True)
    (v / "AI" / "old-name.md").write_text("# Old\n\nBody.\n", encoding="utf-8")
    (v / "AI" / "hub.md").write_text("# Hub\n\nSee [[AI/old-name|Old Note]] and [[old-name]].\n", encoding="utf-8")

    cfg = OmniConfig(vault_path=str(v), db_path=str(tmp_path / "m.db"), disable_dense=True, write_roots=["AI"])
    store = Store(cfg.resolved_db_path())
    emb = EmbeddingEngine(disable_dense=True)
    index_directory(str(v), store, emb, incremental=False)
    ops = VaultOps(cfg, store, Ranker(store, emb, cfg), emb)

    res = ops.move_note("AI/old-name.md", "AI/Sub/new-name.md", rewrite_links=True)
    assert res["status"] == "moved"
    assert "AI/hub.md" in res["rewritten_files"]
    hub_txt = (v / "AI" / "hub.md").read_text(encoding="utf-8")
    assert "[[AI/Sub/new-name|Old Note]]" in hub_txt
    assert "[[AI/Sub/new-name]]" in hub_txt

    with pytest.raises(PermissionError):
        ops.resolve_path("../outside.md")
    store.close()


def test_synthetic_benchmark_runs_cleanly():
    res = run_synthetic_benchmark(backend="hash")
    assert res["queries"] >= 5
    assert "bm25" in res["modes"]
    assert "hybrid" in res["modes"]
    assert res["modes"]["hybrid"]["recall@1"] >= res["modes"]["bm25"]["recall@1"]

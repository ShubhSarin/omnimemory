"""Ranker tests: fusion, temporal decay, PPR hub boost (offline hash backend)."""
import os
import time

import pytest

os.environ["OMNIMEMORY_DISABLE_DENSE"] = "1"

from omnimemory.config import OmniConfig
from omnimemory.indexer.watcher import index_directory
from omnimemory.retrieval.dense import EmbeddingEngine
from omnimemory.retrieval.ranker import Ranker
from omnimemory.storage.db import Store


@pytest.fixture()
def vault(tmp_path):
    v = tmp_path / "vault"
    v.mkdir()
    (v / "arch.md").write_text(
        "# Architecture\n\nDecision: use SQLite FTS5 for lexical search.\nSee [[decisions]] for rationale.\n")
    (v / "decisions.md").write_text(
        "# Decisions\n\nWe chose hybrid retrieval over flat vector search.\nLinked from [[arch]].\n")
    (v / "recipes.md").write_text("# Recipes\n\nPancake recipe with flour and eggs.\n")
    # make arch newest so decay prefers it
    now = time.time()
    os.utime(v / "arch.md", (now, now))
    os.utime(v / "decisions.md", (now - 60 * 86400, now - 60 * 86400))
    return str(v)


@pytest.fixture()
def ranker(tmp_path, vault):
    cfg = OmniConfig(vault_path=vault, db_path=str(tmp_path / "m.db"),
                     disable_dense=True, half_life_days=30.0)
    store = Store(cfg.resolved_db_path())
    emb = EmbeddingEngine(disable_dense=True)
    index_directory(vault, store, emb, incremental=False)
    return Ranker(store, emb, cfg), store


def test_keyword_query_finds_right_note(ranker):
    r, _ = ranker
    hits = r.search("pancake flour eggs", limit=3, recency_bias=0.0, expand_links=False)
    assert hits and hits[0]["filepath"] == "recipes.md"


def test_temporal_decay_prefers_newer(ranker):
    r, _ = ranker
    hits = r.search("retrieval search hybrid", limit=5, recency_bias=1.0, expand_links=False)
    paths = [h["filepath"] for h in hits]
    assert "arch.md" in paths and "decisions.md" in paths
    assert paths.index("arch.md") < paths.index("decisions.md")


def test_no_decay_keeps_old_visible(ranker):
    r, _ = ranker
    hits = r.search("hybrid retrieval", limit=5, recency_bias=0.0, expand_links=False)
    assert any(h["filepath"] == "decisions.md" for h in hits)


def test_ppr_boost_marks_scores(ranker):
    r, _ = ranker
    hits = r.search("SQLite FTS5 lexical", limit=3, expand_links=False)
    assert hits and all("ppr" in h and "decay" in h for h in hits)


def test_rrf_ablation_runs(ranker):
    r, _ = ranker
    out = r.rrf_search("hybrid retrieval", limit=3)
    assert len(out) <= 3

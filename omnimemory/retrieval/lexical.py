"""Lexical retrieval: thin wrapper over SQLite FTS5 BM25."""
from __future__ import annotations

from omnimemory.storage.db import Store


def lexical_search(store: Store, query: str, limit: int = 20) -> list[dict]:
    """BM25-ranked chunks, best first. Each hit carries `bm25_rank` (lower = better)."""
    return store.search_bm25(query, limit=limit)

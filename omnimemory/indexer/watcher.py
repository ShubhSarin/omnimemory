"""Incremental directory indexer (mtime-based) and single-file reindexer."""
from __future__ import annotations

import os
import time
from typing import Iterable

from omnimemory.indexer.parser import iter_files, parse_file
from omnimemory.retrieval.dense import EmbeddingEngine
from omnimemory.storage.db import Store


def index_file(
    abspath: str,
    vault_root: str,
    store: Store,
    embedder: EmbeddingEngine | None = None,
    max_chars: int = 1500,
) -> int:
    """Reindex a single file on disk into store (used after surgical writes)."""
    rel = os.path.relpath(abspath, vault_root).replace(os.sep, "/")
    if not os.path.isfile(abspath):
        store.delete_file(rel)
        return 0
    st = os.stat(abspath)
    chunks, fm = parse_file(abspath, vault_root, max_chars)
    store.upsert_file(rel, chunks, mtime=st.st_mtime, size=st.st_size, frontmatter=fm)
    if embedder is not None and embedder.enabled and chunks:
        ids = [c.chunk_id for c in chunks]
        vecs = embedder.embed([f"{c.heading}\n{c.content}" for c in chunks])
        store.save_embeddings(ids, vecs)
    return len(chunks)


def index_directory(
    vault_root: str,
    store: Store,
    embedder: EmbeddingEngine | None = None,
    incremental: bool = True,
    max_chars: int = 1500,
    skip_dirs: Iterable[str] | None = None,
    extensions: Iterable[str] | None = None,
) -> dict:
    """Index (or incrementally sync) vault_root into store."""
    t0 = time.time()
    files = iter_files(vault_root, skip_dirs=skip_dirs, extensions=extensions)
    seen = set()
    indexed = skipped = n_chunks = 0
    to_embed: list[tuple[str, str]] = []

    for abspath in files:
        rel = os.path.relpath(abspath, vault_root).replace(os.sep, "/")
        seen.add(rel)
        try:
            st = os.stat(abspath)
        except OSError:
            continue
        if incremental and not store.file_changed(rel, st.st_mtime, st.st_size):
            skipped += 1
            continue
        try:
            chunks, fm = parse_file(abspath, vault_root, max_chars)
        except OSError:
            continue
        store.upsert_file(rel, chunks, mtime=st.st_mtime, size=st.st_size, frontmatter=fm)
        indexed += 1
        n_chunks += len(chunks)
        if embedder is not None and embedder.enabled:
            to_embed.extend((c.chunk_id, f"{c.heading}\n{c.content}") for c in chunks)

    removed = store.prune_missing(seen)

    if embedder is not None and embedder.enabled and to_embed:
        ids = [cid for cid, _ in to_embed]
        vecs = embedder.embed([t for _, t in to_embed])
        store.save_embeddings(ids, vecs)

    return {
        "files_seen": len(files),
        "files_indexed": indexed,
        "files_skipped": skipped,
        "chunks": n_chunks,
        "removed": removed,
        "elapsed_s": round(time.time() - t0, 3),
    }

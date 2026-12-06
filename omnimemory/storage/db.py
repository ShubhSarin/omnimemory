"""SQLite + FTS5 storage layer with file metadata and versioned cache invalidation."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from typing import Any

import numpy as np

from omnimemory.indexer.parser import parse_date_to_timestamp

SCHEMA_PATH = os.path.join(os.path.dirname(__file__), "schema.sql")

_FILE_EXTRA_COLS = [
    ("title", "TEXT NOT NULL DEFAULT ''"),
    ("doc_type", "TEXT NOT NULL DEFAULT ''"),
    ("domain", "TEXT NOT NULL DEFAULT ''"),
    ("subdomain", "TEXT NOT NULL DEFAULT ''"),
    ("status", "TEXT NOT NULL DEFAULT ''"),
    ("tags", "TEXT NOT NULL DEFAULT '[]'"),
    ("summary", "TEXT NOT NULL DEFAULT ''"),
    ("updated", "TEXT NOT NULL DEFAULT ''"),
]


class Store:
    def __init__(self, db_path: str):
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        with open(SCHEMA_PATH, encoding="utf-8") as f:
            self.conn.executescript(f.read())
        self._migrate_files_table()
        self.conn.commit()
        self.version: int = 0

    def _migrate_files_table(self) -> None:
        existing = {r["name"] for r in self.conn.execute("PRAGMA table_info(files)")}
        for col, spec in _FILE_EXTRA_COLS:
            if col not in existing:
                self.conn.execute(f"ALTER TABLE files ADD COLUMN {col} {spec}")

    def _bump(self) -> None:
        self.version += 1

    # -- writes ---------------------------------------------------------
    def upsert_file(
        self,
        rel: str,
        chunks: list,
        mtime: float,
        size: int,
        frontmatter: dict[str, Any] | None = None,
    ) -> None:
        fm = frontmatter or {}
        cur = self.conn.cursor()
        cur.execute("DELETE FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE filepath=?)", (rel,))
        cur.execute("DELETE FROM embeddings WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE filepath=?)", (rel,))
        cur.execute("DELETE FROM links WHERE src_file=?", (rel,))
        cur.execute("DELETE FROM chunks WHERE filepath=?", (rel,))
        for c in chunks:
            cur.execute(
                "INSERT INTO chunks(chunk_id, filepath, heading, level, content, mtime, hash, fm_date)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (c.chunk_id, c.filepath, c.heading, c.level, c.content, c.mtime, c.hash, c.frontmatter_date),
            )
            cur.execute(
                "INSERT INTO chunks_fts(chunk_id, heading, content, filepath) VALUES (?,?,?,?)",
                (c.chunk_id, c.heading, c.content, c.filepath),
            )
            for w in c.wikilinks:
                cur.execute(
                    "INSERT INTO links(src_chunk, src_file, dst_raw, kind) VALUES (?,?,?,?)",
                    (c.chunk_id, rel, w, "wiki"),
                )
            for m in c.md_links:
                cur.execute(
                    "INSERT INTO links(src_chunk, src_file, dst_raw, kind) VALUES (?,?,?,?)",
                    (c.chunk_id, rel, m, "md"),
                )

        tags_raw = fm.get("tags") or []
        if isinstance(tags_raw, str):
            tags_list = [t.strip() for t in tags_raw.split(",") if t.strip()]
        elif isinstance(tags_raw, list):
            tags_list = [str(t).strip() for t in tags_raw if str(t).strip()]
        else:
            tags_list = []

        title = str(fm.get("title") or "").strip()
        if not title and chunks:
            title = chunks[0].heading.split(" > ")[0] if chunks[0].heading else os.path.splitext(os.path.basename(rel))[0]
        updated = str(fm.get("updated") or fm.get("date") or fm.get("created") or "").strip()

        cur.execute(
            """INSERT OR REPLACE INTO files
               (filepath, mtime, size, n_chunks, title, doc_type, domain, subdomain, status, tags, summary, updated)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                rel,
                mtime,
                size,
                len(chunks),
                title,
                str(fm.get("type") or "").strip(),
                str(fm.get("domain") or "").strip(),
                str(fm.get("subdomain") or "").strip(),
                str(fm.get("status") or "").strip(),
                json.dumps(tags_list),
                str(fm.get("summary") or "").strip(),
                updated,
            ),
        )
        self.conn.commit()
        self._bump()

    def delete_file(self, rel: str) -> None:
        self.conn.execute("DELETE FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE filepath=?)", (rel,))
        self.conn.execute("DELETE FROM links WHERE src_file=?", (rel,))
        self.conn.execute("DELETE FROM embeddings WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE filepath=?)", (rel,))
        self.conn.execute("DELETE FROM chunks WHERE filepath=?", (rel,))
        self.conn.execute("DELETE FROM files WHERE filepath=?", (rel,))
        self.conn.commit()
        self._bump()

    def save_embeddings(self, chunk_ids: list[str], vecs: "np.ndarray") -> None:
        if not chunk_ids or vecs.size == 0:
            return
        cur = self.conn.cursor()
        dim = vecs.shape[1] if len(vecs.shape) == 2 else 0
        for cid, v in zip(chunk_ids, vecs):
            cur.execute(
                "INSERT OR REPLACE INTO embeddings(chunk_id, vector, dim) VALUES (?,?,?)",
                (cid, np.ascontiguousarray(v, dtype=np.float32).tobytes(), dim),
            )
        self.conn.commit()
        self._bump()

    def prune_missing(self, seen: set[str]) -> int:
        rows = [r["filepath"] for r in self.conn.execute("SELECT filepath FROM files")]
        missing = [f for f in rows if f not in seen]
        for f in missing:
            self.conn.execute("DELETE FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE filepath=?)", (f,))
            self.conn.execute("DELETE FROM links WHERE src_file=?", (f,))
            self.conn.execute("DELETE FROM embeddings WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE filepath=?)", (f,))
            self.conn.execute("DELETE FROM chunks WHERE filepath=?", (f,))
            self.conn.execute("DELETE FROM files WHERE filepath=?", (f,))
        if missing:
            self.conn.commit()
            self._bump()
        return len(missing)

    def file_changed(self, rel: str, mtime: float, size: int) -> bool:
        row = self.conn.execute("SELECT mtime, size FROM files WHERE filepath=?", (rel,)).fetchone()
        if row is None:
            return True
        return not (abs(row["mtime"] - mtime) < 1e-3 and row["size"] == size)

    # -- reads ----------------------------------------------------------
    def count(self) -> dict:
        q = lambda s: self.conn.execute(s).fetchone()[0]  # noqa: E731
        return {
            "files": q("SELECT COUNT(*) FROM files"),
            "chunks": q("SELECT COUNT(*) FROM chunks"),
            "embeddings": q("SELECT COUNT(*) FROM embeddings"),
            "links": q("SELECT COUNT(*) FROM links"),
        }

    def get_chunk(self, chunk_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return dict(row) if row else None

    def get_file_meta(self, filepath: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM files WHERE filepath=?", (filepath,)).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["tags"] = json.loads(d.get("tags") or "[]")
        except ValueError:
            d["tags"] = []
        return d

    def query_files(
        self,
        domain: str = "",
        doc_type: str = "",
        status: str = "",
        tag: str = "",
        folder: str = "",
        limit: int = 50,
    ) -> list[dict]:
        clauses = []
        params: list[Any] = []
        if domain:
            clauses.append("LOWER(domain) = LOWER(?)")
            params.append(domain)
        if doc_type:
            clauses.append("LOWER(doc_type) = LOWER(?)")
            params.append(doc_type)
        if status:
            clauses.append("LOWER(status) = LOWER(?)")
            params.append(status)
        if folder:
            pref = folder.strip("/").replace("\\", "/") + "/"
            clauses.append("filepath LIKE ?")
            params.append(pref + "%")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM files {where} ORDER BY COALESCE(NULLIF(updated, ''), '') DESC, mtime DESC LIMIT ?",
            (*params, limit * 3 if tag else limit),
        ).fetchall()
        out = []
        tag_l = tag.lower().strip()
        for r in rows:
            d = dict(r)
            try:
                d["tags"] = json.loads(d.get("tags") or "[]")
            except ValueError:
                d["tags"] = []
            if tag_l and not any(t.lower() == tag_l for t in d["tags"]):
                continue
            out.append(d)
            if len(out) >= limit:
                break
        return out

    def all_chunks(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM chunks ORDER BY mtime DESC")]

    def all_embeddings(self) -> tuple[list[str], "np.ndarray"]:
        rows = self.conn.execute("SELECT chunk_id, vector, dim FROM embeddings").fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        dim = rows[0]["dim"]
        mat = np.zeros((len(rows), dim), dtype=np.float32)
        ids = []
        for i, r in enumerate(rows):
            if r["dim"] != dim:
                continue
            ids.append(r["chunk_id"])
            mat[len(ids) - 1] = np.frombuffer(r["vector"], dtype=np.float32, count=dim)
        return ids, mat[: len(ids)]

    def all_links(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM links")]

    def all_files(self) -> list[str]:
        return [r["filepath"] for r in self.conn.execute("SELECT filepath FROM files ORDER BY filepath")]

    def backlinks(self, filepath: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM links WHERE dst_raw=?", (filepath,))]

    # -- lexical (FTS5 BM25) --------------------------------------------
    @staticmethod
    def sanitize_fts(query: str) -> str:
        terms = re.findall(r"[A-Za-z0-9_]+", query)
        parts: list[str] = []
        for t in terms:
            subs = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", t)
            subs = [s for s in subs if len(s) > 1] or [t]
            if len(subs) > 1:
                parts.append("(" + " OR ".join(f'"{s}"' for s in subs) + ")")
            else:
                parts.append(f'"{subs[0]}"')
        seen, uniq = set(), []
        for p in parts:
            if p.lower() not in seen:
                seen.add(p.lower())
                uniq.append(p)
        return " OR ".join(uniq[:12]) or '""'

    def search_bm25(self, query: str, limit: int = 20) -> list[dict]:
        fts_q = self.sanitize_fts(query)
        if not fts_q.strip('" '):
            return []
        try:
            rows = self.conn.execute(
                """SELECT c.*, bm25(chunks_fts) AS bm25_rank
                   FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.chunk_id
                   WHERE chunks_fts MATCH ? ORDER BY bm25_rank LIMIT ?""",
                (fts_q, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            fallback = " OR ".join(f'"{t}"' for t in re.findall(r"[A-Za-z0-9_]+", query)[:12]) or '""'
            try:
                rows = self.conn.execute(
                    """SELECT c.*, bm25(chunks_fts) AS bm25_rank
                       FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.chunk_id
                       WHERE chunks_fts MATCH ? ORDER BY bm25_rank LIMIT ?""",
                    (fallback, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [dict(r) for r in rows]

    @staticmethod
    def effective_timestamp(chunk: dict) -> float:
        fm_ts = parse_date_to_timestamp(chunk.get("fm_date"))
        if fm_ts is not None:
            return fm_ts
        return float(chunk.get("mtime") or 0.0)

    def timeline(self, topic: str = "", days: int = 30, limit: int = 20) -> list[dict]:
        cutoff = time.time() - days * 86400
        if topic:
            hits = self.search_bm25(topic, limit=limit * 4)
            hits = [h for h in hits if self.effective_timestamp(h) >= cutoff]
            return sorted(hits, key=self.effective_timestamp, reverse=True)[:limit]
        rows = [dict(r) for r in self.conn.execute("SELECT * FROM chunks").fetchall()]
        rows = [r for r in rows if self.effective_timestamp(r) >= cutoff]
        rows.sort(key=self.effective_timestamp, reverse=True)
        return rows[:limit]

    def close(self) -> None:
        self.conn.close()

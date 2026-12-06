PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS chunks (
  chunk_id   TEXT PRIMARY KEY,
  filepath   TEXT NOT NULL,
  heading    TEXT NOT NULL DEFAULT '',
  level      INTEGER NOT NULL DEFAULT 0,
  content    TEXT NOT NULL DEFAULT '',
  mtime      REAL NOT NULL DEFAULT 0,
  hash       TEXT NOT NULL DEFAULT '',
  fm_date    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_chunks_filepath ON chunks(filepath);
CREATE INDEX IF NOT EXISTS idx_chunks_mtime ON chunks(mtime);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  chunk_id UNINDEXED, heading, content, filepath,
  tokenize='porter unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS embeddings (
  chunk_id TEXT PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
  vector   BLOB NOT NULL,
  dim      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS links (
  src_chunk TEXT NOT NULL,
  src_file  TEXT NOT NULL,
  dst_raw   TEXT NOT NULL,
  kind      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_links_src ON links(src_file);
CREATE INDEX IF NOT EXISTS idx_links_dst ON links(dst_raw);

CREATE TABLE IF NOT EXISTS files (
  filepath  TEXT PRIMARY KEY,
  mtime     REAL NOT NULL DEFAULT 0,
  size      INTEGER NOT NULL DEFAULT 0,
  n_chunks  INTEGER NOT NULL DEFAULT 0,
  title     TEXT NOT NULL DEFAULT '',
  doc_type  TEXT NOT NULL DEFAULT '',
  domain    TEXT NOT NULL DEFAULT '',
  subdomain TEXT NOT NULL DEFAULT '',
  status    TEXT NOT NULL DEFAULT '',
  tags      TEXT NOT NULL DEFAULT '[]',
  summary   TEXT NOT NULL DEFAULT '',
  updated   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_files_domain ON files(domain);
CREATE INDEX IF NOT EXISTS idx_files_type ON files(doc_type);
CREATE INDEX IF NOT EXISTS idx_files_status ON files(status);

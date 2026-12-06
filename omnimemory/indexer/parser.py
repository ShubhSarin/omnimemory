"""Markdown indexer: frontmatter, H1/H2 chunking, wikilink + md-link extraction."""
from __future__ import annotations

import datetime as _dt
import hashlib
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Iterable

try:
    import yaml  # type: ignore[import]
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
MDLINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+\.mdx?(?:#[^)\s]*)?)\)", re.IGNORECASE)
FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
SUPPORTED_EXTS = {".md", ".markdown", ".mdx", ".txt", ".py", ".ts", ".tsx", ".js", ".json"}
DEFAULT_SKIP = {".git", ".obsidian", ".omnimemory", "node_modules", "__pycache__", ".venv", "venv"}


@dataclass
class Chunk:
    chunk_id: str
    filepath: str
    heading: str
    level: int
    content: str
    wikilinks: list[str] = field(default_factory=list)
    md_links: list[str] = field(default_factory=list)
    mtime: float = 0.0
    hash: str = ""
    frontmatter_date: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Return (frontmatter_dict, body). Never raises on malformed YAML."""
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw, body = m.group(1), text[m.end():]
    if _HAS_YAML:
        try:
            fm = yaml.safe_load(raw) or {}
            return fm if isinstance(fm, dict) else {}, body
        except Exception:
            return {}, body
    fm: dict = {}
    for line in raw.splitlines():
        if ":" in line and not line.startswith((" ", "\t")):
            k, _, v = line.partition(":")
            fm[k.strip()] = v.strip().strip("\"'")
    return fm, body


def parse_date_to_timestamp(raw: str | _dt.date | _dt.datetime | None) -> float | None:
    """Parse YAML frontmatter date/updated string into Unix timestamp, or None."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, _dt.datetime):
        return raw.timestamp()
    if isinstance(raw, _dt.date):
        return _dt.datetime(raw.year, raw.month, raw.day).timestamp()
    s = str(raw).strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d"):
        try:
            return _dt.datetime.strptime(s[:len(fmt) + 2].strip(), fmt).timestamp()
        except ValueError:
            continue
    try:
        return _dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def extract_links(text: str) -> tuple[list[str], list[str]]:
    """(wikilinks, md_links) — targets stripped, order-preserving, de-duplicated."""
    wiki = list(dict.fromkeys(t.strip().rstrip("/") for t in WIKILINK_RE.findall(text) if t.strip()))
    md = list(dict.fromkeys(t.strip() for t in MDLINK_RE.findall(text) if t.strip()))
    return wiki, md


def slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s.strip().lower()).strip("-")
    return s[:60] or "section"


def split_chunks(body: str, max_chars: int = 1500) -> list[tuple[str, int, str]]:
    """Split body on H1/H2 boundaries. Returns (breadcrumb, level, text) tuples."""
    sections: list[tuple[str, int, str]] = []
    cur_h1, cur_h2 = "", ""
    cur_lines: list[str] = []

    def breadcrumb() -> tuple[str, int]:
        parts = [p for p in (cur_h1, cur_h2) if p]
        if not parts:
            return "", 0
        return " > ".join(parts), (2 if cur_h2 else 1)

    def flush() -> None:
        text = "\n".join(cur_lines).strip()
        if text.strip("# \n\t"):
            crumb, lvl = breadcrumb()
            sections.append((crumb, lvl, text))
        cur_lines.clear()

    for line in body.splitlines():
        hm = HEADING_RE.match(line)
        if hm and len(hm.group(1)) <= 2:
            flush()
            title = hm.group(2).strip()
            if len(hm.group(1)) == 1:
                cur_h1, cur_h2 = title, ""
            else:
                cur_h2 = title
            cur_lines.append(line)
        else:
            cur_lines.append(line)
    flush()

    out: list[tuple[str, int, str]] = []
    for crumb, lvl, text in sections:
        if len(text) <= max_chars:
            out.append((crumb, lvl, text))
            continue
        paras = re.split(r"\n\s*\n", text)
        buf = ""
        for p in paras:
            if buf and len(buf) + len(p) + 2 > max_chars:
                header = f"# {crumb}\n\n" if crumb and not buf.startswith("#") else ""
                out.append((crumb, lvl, header + buf.strip()))
                buf = ""
            buf += p + "\n\n"
        if buf.strip():
            header = f"# {crumb}\n\n" if crumb and not buf.startswith("#") else ""
            out.append((crumb, lvl, header + buf.strip()))
    return out


def parse_file(abspath: str, vault_root: str, max_chars: int = 1500) -> tuple[list[Chunk], dict]:
    """Parse one file into chunks. Returns (chunks, frontmatter)."""
    with open(abspath, encoding="utf-8", errors="replace") as f:
        raw = f.read()
    fm, body = parse_frontmatter(raw) if abspath.endswith((".md", ".markdown", ".mdx")) else ({}, raw)
    rel = os.path.relpath(abspath, vault_root).replace(os.sep, "/")
    mtime = os.path.getmtime(abspath)
    raw_date = fm.get("updated") or fm.get("date") or fm.get("created") or ""
    fm_date = str(raw_date).strip() if raw_date else ""
    chunks: list[Chunk] = []
    for i, (crumb, lvl, text) in enumerate(split_chunks(body, max_chars)):
        wiki, md = extract_links(text)
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        cid = f"{rel}#{slugify(crumb) if crumb else 'top'}-{i}"
        chunks.append(Chunk(
            chunk_id=cid, filepath=rel, heading=crumb, level=lvl,
            content=f"# {crumb}\n\n{text}" if crumb and not text.startswith("#") else text,
            wikilinks=wiki, md_links=md, mtime=mtime, hash=h,
            frontmatter_date=fm_date,
        ))
    if not chunks:
        chunks.append(Chunk(
            chunk_id=f"{rel}#empty-0", filepath=rel, heading="",
            level=0, content="", wikilinks=[], md_links=[],
            mtime=mtime, hash=hashlib.sha256(b"").hexdigest()[:16],
            frontmatter_date=fm_date,
        ))
    return chunks, fm


def iter_files(
    vault_root: str,
    skip_dirs: Iterable[str] | None = None,
    extensions: Iterable[str] | None = None,
) -> list[str]:
    """All indexable files under vault_root, skipping hidden and configured dirs."""
    skip = set(skip_dirs) if skip_dirs is not None else DEFAULT_SKIP
    exts = {e.lower() for e in extensions} if extensions is not None else SUPPORTED_EXTS
    out = []
    for dirpath, dirnames, filenames in os.walk(vault_root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in skip]
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in exts:
                out.append(os.path.join(dirpath, fn))
    return sorted(out)

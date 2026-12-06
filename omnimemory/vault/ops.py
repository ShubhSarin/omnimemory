"""Config-driven surgical vault read, navigation, and curation operations."""
from __future__ import annotations

import datetime as _dt
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

from omnimemory.config import OmniConfig
from omnimemory.indexer.parser import FRONTMATTER_RE, HEADING_RE, iter_files, parse_frontmatter
from omnimemory.indexer.watcher import index_file
from omnimemory.retrieval.dense import EmbeddingEngine
from omnimemory.retrieval.ranker import Ranker
from omnimemory.storage.db import Store


def _today() -> str:
    return _dt.date.today().isoformat()


def _now_stamp() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def _dump_frontmatter(fm: dict[str, Any]) -> str:
    if not fm:
        return ""
    dumped = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True, default_flow_style=False).strip()
    return f"---\n{dumped}\n---\n\n"


def _norm_rel(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("/")


def _find_sections(lines: list[str]) -> list[dict[str, Any]]:
    """Parse markdown headings into line-ranged sections (1-indexed inclusive)."""
    headings: list[tuple[int, int, str]] = []
    in_fence = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = HEADING_RE.match(line)
        if m:
            headings.append((idx, len(m.group(1)), m.group(2).strip()))

    sections: list[dict[str, Any]] = []
    total = len(lines)
    for i, (start_idx, level, title) in enumerate(headings):
        end_idx = total - 1
        for next_idx, next_lvl, _ in headings[i + 1:]:
            if next_lvl <= level:
                end_idx = next_idx - 1
                break
        text = "\n".join(lines[start_idx : end_idx + 1])
        sections.append({
            "heading": title,
            "level": level,
            "start_line": start_idx + 1,
            "end_line": end_idx + 1,
            "chars": len(text),
        })
    return sections


class VaultOps:
    def __init__(self, cfg: OmniConfig, store: Store, ranker: Ranker, embedder: EmbeddingEngine):
        self.cfg = cfg
        self.store = store
        self.ranker = ranker
        self.embedder = embedder

    @property
    def root(self) -> Path:
        if not self.cfg.vault_path:
            raise ValueError("No vault_path configured. Set OMNIMEMORY_VAULT or omnimemory.toml.")
        return Path(self.cfg.vault_path).resolve()

    def resolve_path(self, rel_path: str) -> tuple[Path, str]:
        rel = _norm_rel(rel_path)
        if not rel:
            raise ValueError("Path cannot be empty.")
        full = (self.root / rel).resolve()
        try:
            canon_rel = full.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise PermissionError(f"Path escapes vault root: {rel_path}") from exc
        return full, canon_rel

    def assert_writable(self, rel_path: str) -> tuple[Path, str]:
        full, canon_rel = self.resolve_path(rel_path)
        if self.cfg.write_roots:
            roots = [_norm_rel(r).rstrip("/") for r in self.cfg.write_roots if r.strip()]
            allowed = any(canon_rel == r or canon_rel.startswith(r + "/") for r in roots)
            if not allowed:
                raise PermissionError(
                    f"Write blocked for '{canon_rel}'. Allowed write_roots: {roots}"
                )
        return full, canon_rel

    def _reindex_one(self, full: Path) -> None:
        index_file(str(full), str(self.root), self.store, self.embedder, self.cfg.chunk_max_chars)

    # -- token-efficient reads ------------------------------------------
    def get_outline(self, path: str) -> dict[str, Any]:
        full, canon_rel = self.resolve_path(path)
        if not full.is_file():
            raise FileNotFoundError(f"Note not found: {canon_rel}")
        raw = full.read_text(encoding="utf-8", errors="replace")
        fm, _ = parse_frontmatter(raw)
        lines = raw.splitlines()
        sections = _find_sections(lines)
        return {
            "path": canon_rel,
            "lines": len(lines),
            "chars": len(raw),
            "frontmatter": fm,
            "sections": sections,
        }

    def read_section(self, path: str, heading: str) -> dict[str, Any]:
        full, canon_rel = self.resolve_path(path)
        if not full.is_file():
            raise FileNotFoundError(f"Note not found: {canon_rel}")
        raw = full.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        sections = _find_sections(lines)
        needle = heading.strip().lstrip("#").strip().lower()
        match = None
        for s in sections:
            if s["heading"].lower() == needle:
                match = s
                break
        if match is None:
            for s in sections:
                if needle in s["heading"].lower():
                    match = s
                    break
        if match is None:
            avail = [s["heading"] for s in sections]
            raise KeyError(f"Heading '{heading}' not found in {canon_rel}. Available: {avail}")
        content = "\n".join(lines[match["start_line"] - 1 : match["end_line"]])
        return {
            "path": canon_rel,
            "heading": match["heading"],
            "start_line": match["start_line"],
            "end_line": match["end_line"],
            "content": content,
        }

    def get_context(
        self,
        topic: str,
        limit: int = 5,
        recency_bias: float = 0.5,
        domain: str = "",
        char_budget: int = 6000,
    ) -> str:
        """Bundle matching memory slices + top hybrid-ranked notes within a strict budget."""
        parts: list[str] = [f"# Context: {topic}"]
        used = len(parts[0])

        if self.cfg.memory_dir:
            mem_hits = self.ranker.search(
                topic, limit=2, recency_bias=recency_bias, expand_links=False, folder=self.cfg.memory_dir
            )
            if mem_hits:
                parts.append("\n## Memory Slices")
                for h in mem_hits:
                    snippet = h["content"][:700].strip()
                    block = f"### `{h['filepath']}` — {h.get('heading') or '(top)'}\n{snippet}"
                    if used + len(block) > char_budget:
                        break
                    parts.append(block)
                    used += len(block)

        hits = self.ranker.search(
            topic, limit=max(1, min(limit, 15)), recency_bias=recency_bias, domain=domain
        )
        if not hits:
            parts.append("\nNo matching notes found.")
            return "\n\n".join(parts)

        parts.append("\n## Top Ranked Notes")
        seen_paths: set[str] = set()
        for i, h in enumerate(hits, 1):
            fp = h["filepath"]
            meta = self.store.get_file_meta(fp) or {}
            via = f" _(via {h['via_link']})_" if h.get("via_link") else ""
            header = (
                f"### {i}. `{fp}` — {h.get('heading') or '(top)'} "
                f"(score {h.get('score', 0):.3f}){via}"
            )
            meta_line = ""
            if meta.get("domain") or meta.get("doc_type") or meta.get("status"):
                meta_line = f"Meta: [{meta.get('domain', '')}/{meta.get('doc_type', '')}/{meta.get('status', '')}] updated: {meta.get('updated', '')}"
            summary = f"Summary: {meta['summary']}" if meta.get("summary") and fp not in seen_paths else ""
            seen_paths.add(fp)
            remaining = max(250, min(900, char_budget - used - len(header) - 120))
            body = h["content"][:remaining].strip()
            block = "\n".join(x for x in (header, meta_line, summary, body) if x)
            if used + len(block) > char_budget and i > 1:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    # -- surgical writes ------------------------------------------------
    def create_note(
        self,
        path: str,
        title: str,
        body: str,
        doc_type: str = "reference",
        domain: str = "",
        status: str = "active",
        tags: list[str] | None = None,
        summary: str = "",
        extra_fm: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        full, canon_rel = self.assert_writable(path)
        if full.exists() and not overwrite:
            raise FileExistsError(f"Note already exists: {canon_rel} (set overwrite=True to replace)")
        full.parent.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", os.path.splitext(os.path.basename(canon_rel))[0].lower()).strip("-")
        fm: dict[str, Any] = {
            "id": slug or "note",
            "title": title,
            "type": doc_type,
        }
        if domain:
            fm["domain"] = domain
        fm["status"] = status
        fm["tags"] = tags or []
        if summary:
            fm["summary"] = summary
        fm["updated"] = _today()
        if extra_fm:
            fm.update(extra_fm)
        text = _dump_frontmatter(fm) + body.lstrip("\n")
        if not text.endswith("\n"):
            text += "\n"
        full.write_text(text, encoding="utf-8")
        self._reindex_one(full)
        return {"status": "created", "path": canon_rel, "updated": fm["updated"]}

    def patch_note(
        self,
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        full, canon_rel = self.assert_writable(path)
        if not full.is_file():
            raise FileNotFoundError(f"Note not found: {canon_rel}")
        raw = full.read_text(encoding="utf-8")
        count = raw.count(old_text)
        if count == 0:
            raise ValueError(f"Target text not found in {canon_rel}")
        if count > 1 and not replace_all:
            raise ValueError(f"Target text matched {count} times in {canon_rel}; pass replace_all=True or more context.")
        updated_raw = raw.replace(old_text, new_text) if replace_all else raw.replace(old_text, new_text, 1)
        fm, body = parse_frontmatter(updated_raw)
        if fm and "updated" in fm:
            fm["updated"] = _today()
            updated_raw = _dump_frontmatter(fm) + body
        full.write_text(updated_raw, encoding="utf-8")
        self._reindex_one(full)
        return {"status": "patched", "path": canon_rel, "replacements": count if replace_all else 1}

    def upsert_section(
        self,
        path: str,
        heading: str,
        content: str,
        mode: str = "replace",
        level: int = 2,
    ) -> dict[str, Any]:
        if mode not in ("replace", "append", "prepend"):
            raise ValueError("mode must be 'replace', 'append', or 'prepend'")
        full, canon_rel = self.assert_writable(path)
        if not full.is_file():
            raise FileNotFoundError(f"Note not found: {canon_rel}")
        raw = full.read_text(encoding="utf-8")
        lines = raw.splitlines()
        sections = _find_sections(lines)
        needle = heading.strip().lstrip("#").strip()
        match = next((s for s in sections if s["heading"].lower() == needle.lower()), None)

        clean_content = content.strip("\n")
        if match is None:
            hashes = "#" * max(1, min(level, 6))
            new_block = f"\n\n{hashes} {needle}\n\n{clean_content}\n"
            new_raw = raw.rstrip("\n") + new_block
            action = "inserted"
        else:
            start_i = match["start_line"] - 1
            end_i = match["end_line"]
            heading_line = lines[start_i]
            existing_body = "\n".join(lines[start_i + 1 : end_i]).strip("\n")
            if mode == "replace":
                merged = clean_content
            elif mode == "append":
                merged = (existing_body + "\n\n" + clean_content).strip("\n") if existing_body else clean_content
            else:
                merged = (clean_content + "\n\n" + existing_body).strip("\n") if existing_body else clean_content
            replacement_lines = [heading_line, ""] + merged.splitlines() + [""]
            new_lines = lines[:start_i] + replacement_lines + lines[end_i:]
            new_raw = "\n".join(new_lines).rstrip("\n") + "\n"
            action = mode

        fm, body = parse_frontmatter(new_raw)
        if fm and "updated" in fm:
            fm["updated"] = _today()
            new_raw = _dump_frontmatter(fm) + body
        full.write_text(new_raw, encoding="utf-8")
        self._reindex_one(full)
        return {"status": action, "path": canon_rel, "heading": needle}

    def update_frontmatter(
        self,
        path: str,
        updates: dict[str, Any],
        remove: list[str] | None = None,
    ) -> dict[str, Any]:
        full, canon_rel = self.assert_writable(path)
        if not full.is_file():
            raise FileNotFoundError(f"Note not found: {canon_rel}")
        raw = full.read_text(encoding="utf-8")
        fm, body = parse_frontmatter(raw)
        fm.update(updates)
        for k in remove or []:
            fm.pop(k, None)
        if "updated" not in updates:
            fm["updated"] = _today()
        new_raw = _dump_frontmatter(fm) + body.lstrip("\n")
        if not new_raw.endswith("\n"):
            new_raw += "\n"
        full.write_text(new_raw, encoding="utf-8")
        self._reindex_one(full)
        return {"status": "updated_frontmatter", "path": canon_rel, "frontmatter": fm}

    def move_note(
        self,
        src_path: str,
        dst_path: str,
        rewrite_links: bool = True,
    ) -> dict[str, Any]:
        src_full, src_rel = self.assert_writable(src_path)
        dst_full, dst_rel = self.assert_writable(dst_path)
        if not src_full.is_file():
            raise FileNotFoundError(f"Source note not found: {src_rel}")
        if dst_full.exists():
            raise FileExistsError(f"Destination already exists: {dst_rel}")
        dst_full.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_full), str(dst_full))
        self.store.delete_file(src_rel)
        self._reindex_one(dst_full)

        rewritten: list[str] = []
        if rewrite_links:
            old_no_ext = os.path.splitext(src_rel)[0]
            new_no_ext = os.path.splitext(dst_rel)[0]
            old_stem = os.path.basename(old_no_ext)
            pattern = re.compile(
                r"\[\[(" + re.escape(old_no_ext) + r"|" + re.escape(src_rel) + r"|" + re.escape(old_stem) + r")((?:#[^\]|]*)?(?:\|[^\]]*)?)\]\]"
            )
            for abspath in iter_files(str(self.root), skip_dirs=self.cfg.skip_dirs, extensions=[".md", ".markdown", ".mdx"]):
                p = Path(abspath)
                rel = p.relative_to(self.root).as_posix()
                if self.cfg.write_roots:
                    roots = [_norm_rel(r).rstrip("/") for r in self.cfg.write_roots if r.strip()]
                    if not any(rel == r or rel.startswith(r + "/") for r in roots):
                        continue
                txt = p.read_text(encoding="utf-8", errors="replace")
                new_txt, n = pattern.subn(rf"[[{new_no_ext}\2]]", txt)
                if n > 0:
                    p.write_text(new_txt, encoding="utf-8")
                    self._reindex_one(p)
                    rewritten.append(rel)
        return {"status": "moved", "src": src_rel, "dst": dst_rel, "rewritten_files": rewritten}

    def archive_note(self, path: str) -> dict[str, Any]:
        return self.update_frontmatter(path, {"status": "archived"})

    # -- memory & journal helpers ---------------------------------------
    def append_journal(self, entry: str, agent: str = "omnimemory") -> dict[str, Any]:
        if not self.cfg.journal_file:
            raise ValueError("No journal_file configured in omnimemory.toml.")
        full, canon_rel = self.assert_writable(self.cfg.journal_file)
        line = f"- [{_now_stamp()}] {agent}: {entry.strip()}"
        if not full.exists():
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(f"# Journal\n\n{line}\n", encoding="utf-8")
            self._reindex_one(full)
            return {"status": "appended", "path": canon_rel, "line": line}

        raw = full.read_text(encoding="utf-8")
        if not self.cfg.journal_newest_first:
            new_raw = raw.rstrip("\n") + "\n" + line + "\n"
        else:
            fm_match = FRONTMATTER_RE.match(raw)
            body_start = fm_match.end() if fm_match else 0
            prefix = raw[:body_start]
            body = raw[body_start:]
            body_lines = body.splitlines()
            insert_at = 0
            for i, bl in enumerate(body_lines):
                if bl.lstrip().startswith("- ["):
                    insert_at = i
                    break
            else:
                insert_at = len(body_lines)
                for i, bl in enumerate(body_lines):
                    if bl.startswith("#"):
                        insert_at = i + 1
            if insert_at > 0 and insert_at <= len(body_lines) and body_lines[insert_at - 1].startswith("#"):
                body_lines.insert(insert_at, "")
                insert_at += 1
            body_lines.insert(insert_at, line)
            new_raw = prefix + "\n".join(body_lines).rstrip("\n") + "\n"

        full.write_text(new_raw, encoding="utf-8")
        self._reindex_one(full)
        return {"status": "logged", "path": canon_rel, "line": line}

    def recent_journal(self, limit: int = 15) -> list[str]:
        if not self.cfg.journal_file:
            raise ValueError("No journal_file configured in omnimemory.toml.")
        full, canon_rel = self.resolve_path(self.cfg.journal_file)
        if not full.is_file():
            raise FileNotFoundError(f"Journal not found: {canon_rel}")
        raw = full.read_text(encoding="utf-8", errors="replace")
        entries = [ln.strip() for ln in raw.splitlines() if ln.lstrip().startswith("- [")]
        return entries[:limit] if self.cfg.journal_newest_first else entries[-limit:][::-1]

    def update_memory(
        self,
        target: str,
        heading: str,
        content: str,
        mode: str = "replace",
    ) -> dict[str, Any]:
        t = target.strip()
        if t in ("index", "memory", "") and self.cfg.memory_index:
            rel = self.cfg.memory_index
        elif self.cfg.memory_dir and "/" not in t and "\\" not in t:
            name = t if t.endswith(".md") else f"{t}.md"
            rel = f"{self.cfg.memory_dir.rstrip('/')}/{name}"
        else:
            rel = t
        return self.upsert_section(rel, heading, content, mode=mode)

    def sync_vault(self, message: str = "omnimemory: sync") -> str:
        if not self.cfg.git_sync:
            raise PermissionError("git_sync is disabled. Set git_sync = true in omnimemory.toml to enable.")
        outputs = []
        for args in (["pull", "--rebase", "--autostash"], ["add", "-A"]):
            r = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True, timeout=120)
            outputs.append(f"$ git {' '.join(args)}\n{(r.stdout + r.stderr).strip()}")
        st = subprocess.run(["git", "-C", str(self.root), "status", "--porcelain"], capture_output=True, text=True)
        if st.stdout.strip():
            for args in (["commit", "-m", message], ["push"]):
                r = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True, timeout=120)
                outputs.append(f"$ git {' '.join(args)}\n{(r.stdout + r.stderr).strip()}")
        else:
            outputs.append("Nothing to commit; working tree clean.")
        return "\n\n".join(outputs)

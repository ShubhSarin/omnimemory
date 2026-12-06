"""Parser tests: chunking, frontmatter, wikilinks, code identifiers."""
import os

from omnimemory.indexer.parser import extract_links, parse_file, parse_frontmatter, split_chunks


def test_frontmatter_and_body():
    fm, body = parse_frontmatter("---\ndate: 2026-09-01\ntags: [a]\n---\n# Hello\ntext\n")
    assert "2026-09-01" in str(fm.get("date"))  # yaml may coerce to date obj
    assert "# Hello" in body


def test_frontmatter_malformed_never_raises():
    fm, body = parse_frontmatter("---\n: : : bad\n---\ncontent\n")
    assert isinstance(fm, dict) and "content" in body


def test_h1_h2_chunking_keeps_h3_inside():
    body = "# A\nfoo\n## A1\nbar\n### deep\nbaz\n## A2\nqux\n# B\nend\n"
    chunks = split_chunks(body, max_chars=10000)
    crumbs = [c[0] for c in chunks]
    assert crumbs[0] == "A", crumbs
    assert any("A > A1" == c for c in crumbs), crumbs
    deep = [c for c in chunks if "deep" in c[2]]
    assert deep and deep[0][0] == "A > A1"  # H3 stayed inside


def test_wikilink_and_mdlink_extraction():
    wiki, md = extract_links("See [[Path/To/Note|alias]] and [[Other#sec]] plus [t](rel/other.md).")
    assert "Path/To/Note" in wiki and "Other" in wiki
    assert "rel/other.md" in md


def test_code_identifiers_survive_chunking(tmp_path):
    f = tmp_path / "code.md"
    f.write_text("# API\n\n`query_memory` uses kebab-case keys like max-tokens.\n")
    chunks, _ = parse_file(str(f), str(tmp_path))
    assert any("query_memory" in c.content for c in chunks)


def test_empty_file_yields_traceable_chunk(tmp_path):
    f = tmp_path / "empty.md"
    f.write_text("")
    chunks, _ = parse_file(str(f), str(tmp_path))
    assert len(chunks) == 1 and chunks[0].filepath == "empty.md"

"""Link-graph topology: file-level DiGraph + Personalized PageRank + neighborhoods."""
from __future__ import annotations

import os
from collections import deque

import networkx as nx


def _normalize_target(raw: str) -> str:
    """Strip alias/fragment/query, keep the note-ish stem for fuzzy matching."""
    t = raw.split("#")[0].split("?")[0].strip().lstrip("./").replace("\\", "/")
    return t


def resolve_target(files: list[str], raw: str) -> str | None:
    """Resolve a wikilink/md-link target to a vault-relative filepath.

    Strategies in order: exact path, path+`.md`, basename stem match.
    """
    t = _normalize_target(raw)
    if not t:
        return None
    by_path = {f: f for f in files}
    if t in by_path:
        return t
    if t + ".md" in by_path:
        return t + ".md"
    stem = os.path.splitext(os.path.basename(t))[0].lower()
    cands = [f for f in files if os.path.splitext(os.path.basename(f))[0].lower() == stem]
    if len(cands) == 1:
        return cands[0]
    # prefer shortest path on ambiguity (closest to root / MOC-ish hub)
    return sorted(cands, key=len)[0] if cands else None


def build_graph(files: list[str], links: list[dict]) -> nx.DiGraph:
    """Directed multigraph collapsed to DiGraph with edge weights (= link count)."""
    g = nx.DiGraph()
    for f in files:
        g.add_node(f)
    for l in links:
        dst = resolve_target(files, l["dst_raw"])
        if dst and dst != l["src_file"]:
            if g.has_edge(l["src_file"], dst):
                g[l["src_file"]][dst]["weight"] += 1
            else:
                g.add_edge(l["src_file"], dst, weight=1, kind=l.get("kind", "wiki"))
    # hierarchy edges: file -> parent MOC/index note if present (cheap hub boost)
    lowers = {f.lower(): f for f in files}
    for f in files:
        parent_dir = os.path.dirname(f).replace(os.sep, "/")
        for cand in (f"{parent_dir}/index.md", f"{parent_dir}/moc.md", f"{parent_dir}/readme.md"):
            if cand.lower() in lowers and lowers[cand.lower()] != f:
                g.add_edge(f, lowers[cand.lower()], weight=0.5, kind="hierarchy")
    return g


def personalized_pagerank(g: nx.DiGraph, seeds: list[str], damping: float = 0.85) -> dict[str, float]:
    """PPR seeded by retrieval hits. Returns file -> score in [0,1]-ish range."""
    if g.number_of_nodes() == 0 or not seeds:
        return {}
    seeds = [s for s in seeds if s in g]
    if not seeds:
        return {}
    personalization = {n: (1.0 if n in seeds else 0.0) for n in g.nodes}
    try:
        scores = nx.pagerank(g, alpha=damping, personalization=personalization, weight="weight")
    except Exception:  # missing scipy / non-convergence -> pure-python power iteration
        scores = _pagerank_fallback(g, personalization, damping)
    mx = max(scores.values()) or 1.0
    return {k: v / mx for k, v in scores.items()}


def _pagerank_fallback(g: nx.DiGraph, personalization: dict, damping: float,
                        max_iter: int = 100, tol: float = 1e-6) -> dict:
    """Dependency-free power iteration (uniform out-link split by weight)."""
    nodes = list(g.nodes)
    n = len(nodes)
    total_p = sum(personalization.values()) or 1.0
    p = {v: personalization.get(v, 0.0) / total_p for v in nodes}
    rank = dict(p)
    out_w: dict = {}
    for v in nodes:
        succ = list(g.successors(v))
        w = sum(g[v][s].get("weight", 1.0) for s in succ)
        out_w[v] = (succ, w)
    for _ in range(max_iter):
        new = {}
        dangling = sum(rank[v] for v in nodes if out_w[v][1] == 0)
        for v in nodes:
            s = sum(rank[u] * g[u][v].get("weight", 1.0) / out_w[u][1]
                    for u in g.predecessors(v) if out_w[u][1] > 0)
            s += dangling / n
            new[v] = (1 - damping) * p[v] + damping * s
        err = sum(abs(new[v] - rank[v]) for v in nodes)
        rank = new
        if err < tol:
            break
    return rank


def neighborhood(g: nx.DiGraph, entity: str, depth: int = 1) -> dict:
    """1..n-hop subgraph around entity: forward links, backlinks, hub scores."""
    # fuzzy entity match: exact, stem, or substring
    target = entity if entity in g else resolve_target(list(g.nodes), entity)
    if target is None:
        subs = [n for n in g.nodes if entity.lower() in n.lower()]
        target = subs[0] if subs else None
    if target is None:
        return {"entity": entity, "resolved": None, "nodes": [], "edges": []}
    seen = {target}
    frontier = deque([(target, 0)])
    while frontier:
        node, d = frontier.popleft()
        if d >= depth:
            continue
        for nb in list(g.successors(node)) + list(g.predecessors(node)):
            if nb not in seen:
                seen.add(nb)
                frontier.append((nb, d + 1))
    sub = g.subgraph(seen).copy()
    try:
        hub = nx.pagerank(sub, weight="weight")
    except Exception:
        hub = {n: 0.0 for n in sub.nodes}
    return {
        "entity": entity,
        "resolved": target,
        "nodes": [{"file": n, "in_degree": sub.in_degree(n), "out_degree": sub.out_degree(n),
                   "hub": round(hub.get(n, 0.0), 4)} for n in sorted(seen)],
        "edges": [{"src": u, "dst": v, "kind": d.get("kind", "wiki")} for u, v, d in sub.edges(data=True)],
        "backlinks": sorted(sub.predecessors(target)),
        "forward": sorted(sub.successors(target)),
    }

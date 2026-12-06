---
date: 2026-07-01
tags: [tuning]
---

# Scoring Notes

Old assumption (superseded): pure dense search is enough.
New evidence: BM25 catches identifiers like `omnimemory_search`
that embeddings smear. Keep α=0.4, raise recency_bias for active sprints.

Related: [architecture](architecture.md), [[Decisions MOC]].

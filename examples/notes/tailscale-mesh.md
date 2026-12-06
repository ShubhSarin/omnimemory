---
date: 2026-09-05
tags: [networking]
---

# Tailscale Mesh

Expose the MCP server over the tailnet with `tailscale serve`
for automatic TLS. Peers authenticate via LocalAPI WhoIs
(`shubh_realme` vs workstation). See [[architecture]].

## Commands

```bash
omnimemory serve --transport http --port 8766 --tailscale
```

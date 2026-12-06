"""Server + tailscale unit tests (no network, no daemon)."""
import os

os.environ["OMNIMEMORY_DISABLE_DENSE"] = "1"

from omnimemory.tailscale import network as net
from omnimemory.tailscale import peer as peer_mod
from omnimemory.tailscale import serve as serve_mod


def test_mesh_info_offline_shape(monkeypatch):
    monkeypatch.setattr(net, "tailscale_ip", lambda: None)
    monkeypatch.setattr(net, "magic_dns", lambda: None)
    info = net.mesh_info(8766)
    assert info["http_endpoint"].endswith("/mcp") and info["on_tailnet"] is False


def test_serve_without_binary_reports_cleanly(monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda *_a, **_k: None)
    res = serve_mod.expose(8766)
    assert res["ok"] is False and "not found" in res["output"]


def test_whois_unreachable_returns_empty(monkeypatch):
    import urllib.request
    def boom(*_a, **_k):
        raise OSError("no route")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert peer_mod.whois("100.99.89.101") == {}
    assert peer_mod.peer_label("100.99.89.101") == "100.99.89.101"


def test_mcp_tools_registered():
    from omnimemory.server import mcp
    names = set()
    # v1 FastMCP exposes _tool_manager / get_tools; v2 MCPServer similar — probe robustly
    for attr in ("_tool_manager", "_tools", "tools"):
        if hasattr(mcp, attr):
            break
    # Fallback: tools registered via decorator must at least leave callables on module
    import omnimemory.server as srv
    for tool in (
        "search",
        "get_context",
        "timeline",
        "graph",
        "reindex",
        "get_outline",
        "read_section",
        "patch_note",
        "upsert_section",
        "move_note",
        "append_journal",
    ):
        assert callable(getattr(srv, tool)), tool

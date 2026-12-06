"""Peer authentication via the Tailscale LocalAPI WhoIs endpoint."""
from __future__ import annotations

import json
import urllib.request


def whois(remote_ip: str, timeout: float = 3.0) -> dict:
    """Identify the tailnet peer behind remote_ip. Returns {} when unavailable."""
    url = f"http://100.100.100.100/localapi/v0/whois?addr={remote_ip}:1"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (link-local only)
            data = json.loads(resp.read().decode("utf-8", "replace"))
        node = data.get("Node", {})
        user = data.get("UserProfile", {})
        return {
            "node_name": node.get("Name", ""),
            "node_ip": (node.get("Addresses") or [""])[0],
            "user": user.get("LoginName", ""),
            "tags": node.get("Tags") or [],
        }
    except Exception:
        return {}


def peer_label(remote_ip: str) -> str:
    """Short device label for tagging memory events (e.g. 'shubh_realme')."""
    info = whois(remote_ip)
    name = info.get("node_name", "")
    return name.split(".")[0] if name else remote_ip

"""Tailscale network helpers: node IP + MagicDNS auto-detection."""
from __future__ import annotations

import json
import shutil
import socket
import subprocess


def tailscale_ip() -> str | None:
    """Primary Tailscale IPv4 (100.x.y.z) or None if tailscale is absent."""
    ts = shutil.which("tailscale")
    if ts:
        for args in (["tailscale", "ip", "-4"], ["tailscale", "ip"]):
            try:
                out = subprocess.run(args, capture_output=True, text=True, timeout=5)
                for line in out.stdout.splitlines():
                    line = line.strip()
                    if line.startswith("100."):
                        return line
            except (subprocess.SubprocessError, OSError):
                pass
    # fallback: first 100.x address on local interfaces
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            ip = info[4][0]
            if ip.startswith("100."):
                return ip
    except socket.gaierror:
        pass
    return None


def magic_dns() -> str | None:
    """Tailnet MagicDNS name for this node, if determinable."""
    if not shutil.which("tailscale"):
        return None
    try:
        out = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=8)
        data = json.loads(out.stdout or "{}")
        self_info = data.get("Self", {})
        name = (self_info.get("DNSName") or "").rstrip(".")
        return name or None
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def mesh_info(port: int = 8766) -> dict:
    ip = tailscale_ip()
    dns = magic_dns()
    base = f"https://{dns.split('.')[0]}:{port}" if dns else (f"http://{ip}:{port}" if ip else f"http://127.0.0.1:{port}")
    return {"tailscale_ip": ip, "magic_dns": dns, "http_endpoint": f"{base}/mcp",
            "on_tailnet": bool(ip or dns)}

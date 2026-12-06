"""`tailscale serve` automation: expose the streamable-HTTP server over the tailnet."""
from __future__ import annotations

import shutil
import subprocess


def expose(port: int = 8766, path: str = "/mcp") -> dict:
    """Run `tailscale serve --bg http://127.0.0.1:<port>` for automatic TLS.

    Returns {ok, command, output} — never raises; reports stderr on failure.
    """
    ts = shutil.which("tailscale")
    if not ts:
        return {"ok": False, "command": "", "output": "tailscale binary not found on PATH"}
    cmd = ["tailscale", "serve", "--bg", f"http://127.0.0.1:{port}"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        ok = out.returncode == 0
        return {"ok": ok, "command": " ".join(cmd), "output": (out.stdout or out.stderr).strip()}
    except (subprocess.SubprocessError, OSError) as e:
        return {"ok": False, "command": " ".join(cmd), "output": str(e)}


def unexpose() -> dict:
    ts = shutil.which("tailscale")
    if not ts:
        return {"ok": False, "output": "tailscale binary not found on PATH"}
    try:
        out = subprocess.run(["tailscale", "serve", "--bg", "off"], capture_output=True, text=True, timeout=30)
        return {"ok": out.returncode == 0, "output": (out.stdout or out.stderr).strip()}
    except (subprocess.SubprocessError, OSError) as e:
        return {"ok": False, "output": str(e)}

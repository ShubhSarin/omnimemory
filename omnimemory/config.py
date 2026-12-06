"""Central configuration for OmniMemory.

Resolved in order: explicit args > env vars (OMNIMEMORY_*) > omnimemory.toml / config.json > defaults.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

DEFAULT_SKIP_DIRS = [
    ".git",
    ".obsidian",
    ".omnimemory",
    ".claude",
    ".gemini",
    ".hermes",
    ".agents",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
]

DEFAULT_EXTENSIONS = [
    ".md",
    ".markdown",
    ".mdx",
    ".txt",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".json",
]


@dataclass
class OmniConfig:
    vault_path: str = ""
    db_path: str = ""
    embed_backend: str = "auto"               # auto | fastembed | http | hash | none
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embed_http_url: str = ""                  # e.g. http://127.0.0.1:8080/v1/embeddings
    embed_http_api_key: str = ""
    alpha: float = 0.4                        # BM25 vs dense balance
    half_life_days: float = 30.0              # temporal decay half-life
    beta: float = 0.5                         # PageRank boost strength
    rrf_k: int = 60                           # RRF constant
    chunk_max_chars: int = 1500               # soft cap per chunk
    transport: str = "stdio"                  # stdio | http
    http_host: str = "127.0.0.1"
    http_port: int = 8766
    disable_dense: bool = False               # legacy alias -> forces hash backend

    # Optional vault curation & guardrail settings (generic defaults; override in omnimemory.toml)
    write_roots: list[str] = field(default_factory=list)
    memory_dir: str = ""
    memory_index: str = ""
    journal_file: str = ""
    journal_newest_first: bool = True
    skip_dirs: list[str] = field(default_factory=lambda: list(DEFAULT_SKIP_DIRS))
    extensions: list[str] = field(default_factory=lambda: list(DEFAULT_EXTENSIONS))
    git_sync: bool = False

    @property
    def lambda_decay(self) -> float:
        """Exponential decay rate per day derived from half-life: λ = ln2 / t½."""
        return math.log(2) / max(self.half_life_days, 1e-6)

    def resolved_db_path(self) -> str:
        if self.db_path:
            if not os.path.isabs(self.db_path) and self.vault_path:
                return os.path.join(self.vault_path, self.db_path)
            return self.db_path
        base = self.vault_path or os.getcwd()
        return os.path.join(base, ".omnimemory", "memory.db")

    def effective_embed_backend(self) -> str:
        b = (self.embed_backend or "auto").strip().lower()
        if b == "none":
            return "none"
        if self.disable_dense:
            return "hash"
        if b == "auto" and self.embed_http_url:
            return "http"
        return b

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OmniConfig":
        flat: dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, dict) and k in ("vault", "retrieval", "embeddings", "server", "memory", "curation"):
                flat.update(v)
            else:
                flat[k] = v
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in flat.items() if k in known})


def _load_file(path: str) -> dict[str, Any] | None:
    if not os.path.isfile(path):
        return None
    try:
        if path.endswith(".toml"):
            if tomllib is None:
                return None
            with open(path, "rb") as f:
                data = tomllib.load(f)
                return data if isinstance(data, dict) else None
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def load_config(vault_path: str = "", db_path: str = "") -> OmniConfig:
    """Build config from args/env/omnimemory.toml/config.json with documented precedence."""
    cfg = OmniConfig()
    search_roots = []
    if vault_path:
        search_roots.append(vault_path)
    if os.environ.get("OMNIMEMORY_VAULT"):
        search_roots.append(os.environ["OMNIMEMORY_VAULT"])
    search_roots.append(os.getcwd())

    for root in search_roots:
        for rel in ("omnimemory.toml", os.path.join(".omnimemory", "config.json")):
            loaded = _load_file(os.path.join(root, rel))
            if loaded is not None:
                cfg = OmniConfig.from_dict(loaded)
                if not cfg.vault_path and os.path.isdir(root) and rel == "omnimemory.toml":
                    cfg.vault_path = os.path.abspath(root)
                break
        else:
            continue
        break

    env_map = {
        "OMNIMEMORY_VAULT": "vault_path",
        "OMNIMEMORY_DB": "db_path",
        "OMNIMEMORY_EMBED_BACKEND": "embed_backend",
        "OMNIMEMORY_MODEL": "embedding_model",
        "OMNIMEMORY_EMBED_HTTP_URL": "embed_http_url",
        "OMNIMEMORY_EMBED_API_KEY": "embed_http_api_key",
        "OMNIMEMORY_ALPHA": "alpha",
        "OMNIMEMORY_HALFLIFE": "half_life_days",
        "OMNIMEMORY_BETA": "beta",
        "OMNIMEMORY_HOST": "http_host",
        "OMNIMEMORY_PORT": "http_port",
        "OMNIMEMORY_TRANSPORT": "transport",
    }
    for env, attr in env_map.items():
        if os.environ.get(env):
            val: Any = os.environ[env]
            if attr in ("alpha", "half_life_days", "beta"):
                val = float(val)
            elif attr == "http_port":
                val = int(val)
            setattr(cfg, attr, val)

    if os.environ.get("OMNIMEMORY_DISABLE_DENSE", "").lower() in ("1", "true", "yes"):
        cfg.disable_dense = True

    if vault_path:
        cfg.vault_path = vault_path
    if db_path:
        cfg.db_path = db_path
    return cfg

"""Runtime settings from environment variables (and .env, if present)."""

import os
from functools import lru_cache
from pathlib import Path

from fca_rag.config import PROJECT_ROOT


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env loader; real environment variables take precedence."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@lru_cache
def get(name: str, default: str | None = None) -> str | None:
    load_dotenv()
    return os.environ.get(name, default)


def database_url() -> str:
    return get("DATABASE_URL", "postgresql://fca:fca@localhost:5432/fca")


def embed_model() -> str:
    return get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")


def rerank_model() -> str:
    return get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")


def rerank_strategy() -> str:
    return get("RERANK_STRATEGY", "fuse")

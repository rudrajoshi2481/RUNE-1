"""Environment-driven server configuration.

Every knob is an env var so the same artifact runs in dev, CI, and
production without code changes. Defaults are safe for local development.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class ServerConfig:
    # Prior corpus: directories or .runbook files, colon-separated. These
    # transitions form the day-one prior the service ships with; user feedback
    # personalizes on top. Empty means cold start with zero prior transitions.
    corpus_paths: list[str] = field(default_factory=list)
    # Hub package dump dir (data/hub_packages) for the full node catalog.
    hub_packages: str | None = None
    # SQLite feedback store shared across users (per-user rows inside).
    store_path: str = "feedback.sqlite3"
    # Embedding cache db shared with the research tooling.
    embedding_cache: str | None = None
    default_top_k: int = 5
    max_top_k: int = 20
    host: str = "0.0.0.0"
    port: int = 8300
    # Reload per-user feedback at most every N seconds per user (feedback
    # writes invalidate immediately; this is only a cross-process refresh).
    user_cache_ttl_s: float = 60.0

    @classmethod
    def from_env(cls) -> "ServerConfig":
        corpus = os.environ.get("RUNBOOK_CORPUS", "")
        return cls(
            corpus_paths=[p for p in corpus.split(os.pathsep) if p],
            hub_packages=os.environ.get("RUNBOOK_HUB_PACKAGES") or None,
            store_path=os.environ.get("RUNBOOK_STORE", "feedback.sqlite3"),
            embedding_cache=os.environ.get("RUNBOOK_EMBEDDING_CACHE") or None,
            default_top_k=int(os.environ.get("RUNBOOK_TOP_K", "5")),
            max_top_k=int(os.environ.get("RUNBOOK_MAX_TOP_K", "20")),
            host=os.environ.get("RUNBOOK_HOST", "0.0.0.0"),
            port=int(os.environ.get("RUNBOOK_PORT", "8300")),
            user_cache_ttl_s=float(os.environ.get("RUNBOOK_USER_CACHE_TTL", "60")),
        )

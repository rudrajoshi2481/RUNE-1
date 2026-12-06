"""Environment-driven server configuration.

Every knob is an env var so the same artifact runs in dev, CI, and
production without code changes. Defaults are safe for local development.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class ServerConfig:
    # Standardized dataset dir (catalog.jsonl + transitions.jsonl + manifest).
    # The preferred production input — self-contained, versioned, verifiable.
    dataset_dir: str | None = None
    # Prior corpus: directories or .runbook files, colon-separated. Used when
    # no dataset_dir is given (research/training path).
    corpus_paths: list[str] = field(default_factory=list)
    # Hub package dump dir (data/hub_packages) for the node catalog when
    # booting from raw corpus rather than the standardized dataset.
    hub_packages: str | None = None
    # Live hub base URL (e.g. http://hub:8091). When set, the catalog is
    # fetched at boot and cached locally; cache/dump is the offline fallback.
    hub_url: str | None = None
    # Feedback store. Accepts a plain path, sqlite:///path, or a shared
    # database URL postgres://user:pass@host:5432/dbname for multi-instance
    # deployments (every model instance reads/writes the same feedback state).
    store_path: str = "feedback.sqlite3"
    # Cache directory for embeddings + hub package cache.
    cache_dir: str = "cache"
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
            dataset_dir=os.environ.get("RUNBOOK_DATASET") or None,
            corpus_paths=[p for p in corpus.split(os.pathsep) if p],
            hub_packages=os.environ.get("RUNBOOK_HUB_PACKAGES") or None,
            hub_url=os.environ.get("RUNBOOK_HUB_URL") or None,
            store_path=os.environ.get("RUNBOOK_STORE", "feedback.sqlite3"),
            cache_dir=os.environ.get("RUNBOOK_CACHE_DIR", "cache"),
            embedding_cache=os.environ.get("RUNBOOK_EMBEDDING_CACHE") or None,
            default_top_k=int(os.environ.get("RUNBOOK_TOP_K", "5")),
            max_top_k=int(os.environ.get("RUNBOOK_MAX_TOP_K", "20")),
            host=os.environ.get("RUNBOOK_HOST", "0.0.0.0"),
            port=int(os.environ.get("RUNBOOK_PORT", "8300")),
            user_cache_ttl_s=float(os.environ.get("RUNBOOK_USER_CACHE_TTL", "60")),
        )

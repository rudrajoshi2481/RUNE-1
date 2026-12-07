"""Environment-driven server configuration.

Every knob is an env var so the same artifact runs in dev, CI, and
production without code changes. Defaults are safe for local development.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class ServerConfig:
    # Precomputed model bundle dir (manifest.json + tables + embeddings).
    # THE production input: the server loads fitted state instead of
    # fitting — boot in ~1s, no torch, no embeddings computation. Built
    # offline by src/export_model_bundle.py. Takes precedence over
    # dataset_dir and corpus paths when set.
    model_bundle: str | None = None
    # Standardized dataset dir (catalog.jsonl + transitions.jsonl + manifest).
    # Fit-at-boot input — for development and bundle-building, not production.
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
    # Accept reinforcement double-count guard: if a transition for the same
    # (user, source, target) was logged within this window, an accept does
    # not reinforce again. Covers clients that fire both channels for one
    # gesture; not a license to double-report.
    accept_reinforce_window_s: float = 10.0
    # Cross-instance freshness: a cached user model is re-validated against
    # the store (one indexed max(ts) query) at most this often per user, so a
    # write landing on another instance becomes visible within ~this many
    # seconds instead of waiting for the full user_cache_ttl_s.
    freshness_probe_s: float = 1.0
    # Upper bound on cached per-user models (LRU eviction beyond it).
    max_cached_users: int = 5000
    # Canvas snapshots: maximum accepted serialized graph size. Real runbooks
    # are a few KB to a few hundred KB; 2 MB rejects abuse and pathological
    # payloads without ever clipping a real canvas.
    max_canvas_bytes: int = 2_000_000
    # Optional S3 archive for canvas snapshots (per-user prefix). Empty bucket
    # disables. Never required for serving — Postgres remains authoritative.
    s3_bucket: str | None = None
    s3_prefix: str = "users"
    s3_region: str | None = None

    @classmethod
    def from_env(cls) -> "ServerConfig":
        corpus = os.environ.get("RUNBOOK_CORPUS", "")
        return cls(
            model_bundle=os.environ.get("RUNBOOK_MODEL_BUNDLE") or None,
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
            accept_reinforce_window_s=float(os.environ.get("RUNBOOK_ACCEPT_REINFORCE_WINDOW", "10")),
            freshness_probe_s=float(os.environ.get("RUNBOOK_FRESHNESS_PROBE", "1")),
            max_cached_users=int(os.environ.get("RUNBOOK_MAX_CACHED_USERS", "5000")),
            max_canvas_bytes=int(os.environ.get("RUNBOOK_MAX_CANVAS_BYTES", "2000000")),
            s3_bucket=os.environ.get("RUNBOOK_S3_BUCKET") or None,
            s3_prefix=os.environ.get("RUNBOOK_S3_PREFIX", "users"),
            s3_region=os.environ.get("RUNBOOK_S3_REGION") or None,
        )

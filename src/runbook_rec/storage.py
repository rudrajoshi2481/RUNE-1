"""Feedback storage backends — single-instance SQLite or shared PostgreSQL.

Multi-instance deployments (several RUNE-1 replicas behind a load balancer)
must share feedback state: a transition wired against instance A must shape
recommendations served by instance B. SQLite cannot do that across machines;
PostgreSQL can.

Selection by URL scheme in RUNBOOK_STORE:
  feedback.sqlite3                  — local file (default, single instance)
  sqlite:///var/lib/rune/fb.sqlite3 — explicit local file
  postgres://user:pass@host:5432/db — shared multi-instance store

Both backends implement the same interface as FeedbackStore
(log_event, log_transition, acceptance_rate, negative_memory,
user_transitions, global_transitions, close), so callers are agnostic.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from typing import Any

from .personalization import HALF_LIFE_DAYS, FeedbackStore

PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    ts DOUBLE PRECISION NOT NULL,
    kind TEXT NOT NULL,
    source_type TEXT,
    candidate_type TEXT,
    task TEXT,
    rank_shown INTEGER,
    meta_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_user ON events(user_id, ts);
CREATE INDEX IF NOT EXISTS idx_events_pair ON events(source_type, candidate_type);

CREATE TABLE IF NOT EXISTS transitions (
    user_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    target_type TEXT NOT NULL,
    count DOUBLE PRECISION NOT NULL,
    last_ts DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (user_id, source_type, target_type)
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class PostgresFeedbackStore:
    """Shared feedback store backed by PostgreSQL.

    Interface-identical to FeedbackStore (sqlite). Uses a connection pool of
    one per instance — feedback writes are rare human events; contention is
    not a real concern at copilot scale, and the busy-wait semantics of
    postgres make lock collisions waits rather than errors.
    """

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "postgres store requires psycopg: uv pip install 'psycopg[binary]'"
            ) from exc
        self.db = psycopg.connect(dsn, autocommit=False)
        with self.db.cursor() as cur:
            cur.execute(PG_SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def log_event(self, user_id: str, kind: str, *, source_type=None, candidate_type=None,
                  task="next", rank_shown=None, meta=None, ts=None) -> None:
        with self.db.cursor() as cur:
            cur.execute(
                "INSERT INTO events(user_id, ts, kind, source_type, candidate_type, task, rank_shown, meta_json)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                (user_id, ts or time.time(), kind, source_type, candidate_type, task, rank_shown,
                 json.dumps(meta or {})),
            )
        self.db.commit()

    def log_transition(self, user_id: str, source_type: str, target_type: str, ts=None) -> None:
        ts = ts or time.time()
        with self.db.cursor() as cur:
            cur.execute(
                "INSERT INTO transitions(user_id, source_type, target_type, count, last_ts) VALUES (%s,%s,%s,1,%s)"
                " ON CONFLICT(user_id, source_type, target_type) DO UPDATE SET count=transitions.count+1, last_ts=EXCLUDED.last_ts",
                (user_id, source_type, target_type, ts),
            )
        self.db.commit()

    def acceptance_rate(self, user_id: str) -> float | None:
        with self.db.cursor() as cur:
            cur.execute(
                "SELECT sum((kind='accept')::int), sum((kind IN ('accept','reject','ignore'))::int) FROM events WHERE user_id=%s",
                (user_id,),
            )
            row = cur.fetchone()
        if not row or not row[1]:
            return None
        return (row[0] or 0) / row[1]

    def negative_memory(self, user_id: str) -> Counter:
        counts: Counter = Counter()
        with self.db.cursor() as cur:
            cur.execute(
                "SELECT source_type, candidate_type, count(*) FROM events"
                " WHERE user_id=%s AND kind IN ('reject','ignore') GROUP BY source_type, candidate_type",
                (user_id,),
            )
            for src, cand, n in cur.fetchall():
                counts[(src, cand)] = n
        return counts

    def user_transitions(self, user_id: str, *, now=None) -> list[dict[str, Any]]:
        now = now or time.time()
        rows = []
        with self.db.cursor() as cur:
            cur.execute(
                "SELECT source_type, target_type, count, last_ts FROM transitions WHERE user_id=%s", (user_id,)
            )
            for src, tgt, cnt, last in cur.fetchall():
                age_days = max(0.0, (now - last) / 86400.0)
                weight = cnt * math.pow(0.5, age_days / HALF_LIFE_DAYS)
                rows.append({"source_type": src, "target_type": tgt, "weight": weight, "count": cnt, "last_ts": last})
        return rows

    def global_transitions(self, *, now=None) -> dict[tuple[str, str], float]:
        agg: dict[tuple[str, str], float] = defaultdict(float)
        now = now or time.time()
        with self.db.cursor() as cur:
            cur.execute(
                "SELECT source_type, target_type, sum(count), max(last_ts) FROM transitions GROUP BY source_type, target_type"
            )
            for src, tgt, cnt, last in cur.fetchall():
                age_days = max(0.0, (now - last) / 86400.0)
                agg[(src, tgt)] = cnt * math.pow(0.5, age_days / HALF_LIFE_DAYS)
        return agg


def open_feedback_store(path_or_url: str):
    """Factory: pick the backend from the RUNBOOK_STORE value."""
    if path_or_url.startswith(("postgres://", "postgresql://")):
        return PostgresFeedbackStore(path_or_url)
    path = path_or_url
    if path.startswith("sqlite://"):
        # sqlite:///var/lib/x.sqlite3 -> /var/lib/x.sqlite3 ; sqlite://rel -> rel
        path = path[len("sqlite://"):]
    return FeedbackStore(path)

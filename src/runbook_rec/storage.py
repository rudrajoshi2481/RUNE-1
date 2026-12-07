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

import functools
import json
import math
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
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

CREATE TABLE IF NOT EXISTS wirings (
    user_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    target_type TEXT NOT NULL,
    source_port TEXT NOT NULL,
    target_port TEXT NOT NULL,
    count DOUBLE PRECISION NOT NULL,
    last_ts DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (user_id, source_type, target_type, source_port, target_port)
);

CREATE TABLE IF NOT EXISTS canvases (
    user_id TEXT NOT NULL,
    canvas_id TEXT NOT NULL,
    title TEXT,
    graph_json TEXT NOT NULL,
    checksum TEXT NOT NULL,
    node_count INTEGER NOT NULL,
    edge_count INTEGER NOT NULL,
    version INTEGER NOT NULL,
    created_ts DOUBLE PRECISION NOT NULL,
    updated_ts DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (user_id, canvas_id)
);

CREATE TABLE IF NOT EXISTS executions (
    id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    canvas_id TEXT,
    ts DOUBLE PRECISION NOT NULL,
    status TEXT NOT NULL,
    runtime_s DOUBLE PRECISION,
    error TEXT,
    meta_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_executions_canvas ON executions(user_id, canvas_id, ts);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class PostgresFeedbackStore:
    """Shared feedback store backed by PostgreSQL.

    Interface-identical to FeedbackStore (sqlite). Uses a connection pool of
    one per instance — feedback writes are rare human events; contention is
    not a real concern at copilot scale, and the busy-wait semantics of
    postgres make lock collisions waits rather than errors.

    Transaction discipline (hard-won): every operation runs inside _tx,
    which commits on success and ROLLS BACK on error. Without the rollback,
    one failed statement aborts the open transaction and every subsequent
    statement on the connection fails with InFailedSqlTransaction — one
    malformed write would wedge the instance's store permanently. Broken
    connections (RDS failover, network blip) are reconnected lazily at the
    next operation.
    """

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "postgres store requires psycopg: uv pip install 'psycopg[binary]'"
            ) from exc
        self._psycopg = psycopg
        self._dsn = dsn
        self.db = psycopg.connect(dsn, autocommit=False)
        # Schema init races when several replicas boot at once: postgres
        # CREATE INDEX IF NOT EXISTS is not concurrency-safe (duplicate key
        # in pg_class). An advisory lock serializes bootstrapping — correct
        # because boot is rare and brief. Key is arbitrary but fixed.
        with self._tx() as cur:
            # xact-scoped: auto-releases at commit/rollback, so a failed
            # bootstrap can never leak the lock for the session lifetime.
            cur.execute("SELECT pg_advisory_xact_lock(727001)")
            cur.execute(PG_SCHEMA)

    def _reconnect(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass
        self.db = self._psycopg.connect(self._dsn, autocommit=False)

    @contextmanager
    def _tx(self):
        if self.db.closed or self.db.broken:
            self._reconnect()
        try:
            with self.db.cursor() as cur:
                yield cur
            self.db.commit()
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass  # connection already dead — next _tx reconnects
            raise

    @staticmethod
    def _resilient(fn):
        """One transparent retry on connection-level errors only.

        Covers the RDS failover / docker-restart window where a connection
        looks usable but dies mid-query. psycopg's OperationalError does not
        cover logic errors (constraint violations are DatabaseError, not
        OperationalError), so a malformed write is never retried — it fails
        once and rolls back. Accepted risk: if the server committed but the
        ack was lost, a retried write double-counts. That is strictly better
        than silently losing feedback during every failover, and both are
        rare by construction (connection death mid-write)."""
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            try:
                return fn(self, *args, **kwargs)
            except self._psycopg.OperationalError:
                self._reconnect()
                return fn(self, *args, **kwargs)
        return wrapper

    def query_rows(self, sql: str) -> list[tuple]:
        """Analytics escape hatch: run a read-only aggregate query."""
        with self._tx() as cur:
            cur.execute(sql)
            return list(cur.fetchall())

    def describe(self) -> dict:
        import re
        safe = re.sub(r'://[^@]+@', '://***@', self._dsn)
        return {"backend": "postgres", "location": safe}

    def close(self) -> None:
        self.db.close()

    @_resilient
    def log_event(self, user_id: str, kind: str, *, source_type=None, candidate_type=None,
                  task="next", rank_shown=None, meta=None, ts=None) -> None:
        with self._tx() as cur:
            cur.execute(
                "INSERT INTO events(user_id, ts, kind, source_type, candidate_type, task, rank_shown, meta_json)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                (user_id, ts or time.time(), kind, source_type, candidate_type, task, rank_shown,
                 json.dumps(meta or {})),
            )

    @_resilient
    def log_transition(self, user_id: str, source_type: str, target_type: str, ts=None,
                       *, source_port=None, target_port=None) -> None:
        ts = ts or time.time()
        with self._tx() as cur:
            cur.execute(
                "INSERT INTO transitions(user_id, source_type, target_type, count, last_ts) VALUES (%s,%s,%s,1,%s)"
                " ON CONFLICT(user_id, source_type, target_type) DO UPDATE SET count=transitions.count+1, last_ts=EXCLUDED.last_ts",
                (user_id, source_type, target_type, ts),
            )
            if source_port and target_port:
                cur.execute(
                    "INSERT INTO wirings(user_id, source_type, target_type, source_port, target_port, count, last_ts)"
                    " VALUES (%s,%s,%s,%s,%s,1,%s)"
                    " ON CONFLICT(user_id, source_type, target_type, source_port, target_port)"
                    " DO UPDATE SET count=wirings.count+1, last_ts=EXCLUDED.last_ts",
                    (user_id, source_type, target_type, source_port, target_port, ts),
                )

    @_resilient
    def last_transition_ts(self, user_id: str, source_type: str, target_type: str) -> float | None:
        with self._tx() as cur:
            cur.execute(
                "SELECT last_ts FROM transitions WHERE user_id=%s AND source_type=%s AND target_type=%s",
                (user_id, source_type, target_type),
            )
            row = cur.fetchone()
        return row[0] if row else None

    @_resilient
    def last_event_ts(self, user_id: str) -> float | None:
        with self._tx() as cur:
            cur.execute("SELECT max(ts) FROM events WHERE user_id=%s", (user_id,))
            row = cur.fetchone()
        return row[0] if row and row[0] is not None else None

    @_resilient
    def recent_reinforced_accept(self, user_id: str, source_type: str, target_type: str, since: float) -> bool:
        with self._tx() as cur:
            cur.execute(
                "SELECT 1 FROM events WHERE user_id=%s AND kind='accept' AND source_type=%s AND candidate_type=%s"
                " AND ts>=%s AND meta_json LIKE %s LIMIT 1",
                (user_id, source_type, target_type, since, '%"reinforced": true%'),
            )
            row = cur.fetchone()
        return row is not None

    @_resilient
    def acceptance_rate(self, user_id: str) -> float | None:
        with self._tx() as cur:
            cur.execute(
                "SELECT sum((kind='accept')::int), sum((kind IN ('accept','reject','ignore'))::int) FROM events WHERE user_id=%s",
                (user_id,),
            )
            row = cur.fetchone()
        if not row or not row[1]:
            return None
        return (row[0] or 0) / row[1]

    @_resilient
    def negative_memory(self, user_id: str) -> Counter:
        counts: Counter = Counter()
        with self._tx() as cur:
            cur.execute(
                "SELECT source_type, candidate_type, count(*) FROM events"
                " WHERE user_id=%s AND kind IN ('reject','ignore') GROUP BY source_type, candidate_type",
                (user_id,),
            )
            for src, cand, n in cur.fetchall():
                counts[(src, cand)] = n
        return counts

    @_resilient
    def user_transitions(self, user_id: str, *, now=None) -> list[dict[str, Any]]:
        now = now or time.time()
        rows = []
        with self._tx() as cur:
            cur.execute(
                "SELECT source_type, target_type, count, last_ts FROM transitions WHERE user_id=%s", (user_id,)
            )
            for src, tgt, cnt, last in cur.fetchall():
                age_days = max(0.0, (now - last) / 86400.0)
                weight = cnt * math.pow(0.5, age_days / HALF_LIFE_DAYS)
                rows.append({"source_type": src, "target_type": tgt, "weight": weight, "count": cnt, "last_ts": last})
        return rows

    @_resilient
    def global_transitions(self, *, now=None) -> dict[tuple[str, str], float]:
        agg: dict[tuple[str, str], float] = defaultdict(float)
        now = now or time.time()
        with self._tx() as cur:
            cur.execute(
                "SELECT source_type, target_type, sum(count), max(last_ts) FROM transitions GROUP BY source_type, target_type"
            )
            for src, tgt, cnt, last in cur.fetchall():
                age_days = max(0.0, (now - last) / 86400.0)
                agg[(src, tgt)] = cnt * math.pow(0.5, age_days / HALF_LIFE_DAYS)
        return agg

    @_resilient
    def user_wirings(self, user_id: str, *, now=None) -> list[dict[str, Any]]:
        now = now or time.time()
        rows = []
        with self._tx() as cur:
            cur.execute(
                "SELECT source_type, target_type, source_port, target_port, count, last_ts"
                " FROM wirings WHERE user_id=%s", (user_id,)
            )
            for src, tgt, sp, tp, cnt, last in cur.fetchall():
                age_days = max(0.0, (now - last) / 86400.0)
                weight = cnt * math.pow(0.5, age_days / HALF_LIFE_DAYS)
                rows.append({
                    "source_type": src, "target_type": tgt,
                    "source_port": sp, "target_port": tp,
                    "weight": weight, "count": cnt, "last_ts": last,
                })
        return rows

    @_resilient
    def global_wirings(self, *, now=None) -> list[dict[str, Any]]:
        now = now or time.time()
        out = []
        with self._tx() as cur:
            cur.execute(
                "SELECT source_type, target_type, source_port, target_port, sum(count),"
                " count(DISTINCT user_id), max(last_ts) FROM wirings"
                " GROUP BY source_type, target_type, source_port, target_port"
            )
            for src, tgt, sp, tp, total, users, last in cur.fetchall():
                age_days = max(0.0, (now - last) / 86400.0)
                out.append({
                    "source_type": src, "target_type": tgt,
                    "source_port": sp, "target_port": tp,
                    "count": total, "users": users,
                    "weight": total * math.pow(0.5, age_days / HALF_LIFE_DAYS),
                    "last_ts": last,
                })
        return out

    # ------------------------------------------------------------ canvases
    @_resilient
    def upsert_canvas(self, user_id: str, canvas_id: str, title: str | None,
                      graph_json: str, checksum: str, node_count: int, edge_count: int,
                      ts=None) -> tuple[str, int]:
        ts = ts or time.time()
        with self._tx() as cur:
            cur.execute(
                "SELECT checksum, title, version FROM canvases WHERE user_id=%s AND canvas_id=%s",
                (user_id, canvas_id),
            )
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    "INSERT INTO canvases(user_id, canvas_id, title, graph_json, checksum,"
                    " node_count, edge_count, version, created_ts, updated_ts)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (user_id, canvas_id, title, graph_json, checksum, node_count, edge_count, 1, ts, ts),
                )
                return "created", 1
            old_checksum, old_title, version = row
            if old_checksum == checksum:
                if (old_title or "") != (title or ""):
                    cur.execute(
                        "UPDATE canvases SET title=%s, updated_ts=%s WHERE user_id=%s AND canvas_id=%s",
                        (title, ts, user_id, canvas_id),
                    )
                return "unchanged", version
            cur.execute(
                "UPDATE canvases SET title=%s, graph_json=%s, checksum=%s, node_count=%s, edge_count=%s,"
                " version=version+1, updated_ts=%s WHERE user_id=%s AND canvas_id=%s",
                (title, graph_json, checksum, node_count, edge_count, ts, user_id, canvas_id),
            )
        return "updated", version + 1

    @_resilient
    def get_canvas(self, user_id: str, canvas_id: str) -> dict[str, Any] | None:
        with self._tx() as cur:
            cur.execute(
                "SELECT user_id, canvas_id, title, graph_json, checksum, node_count, edge_count,"
                " version, created_ts, updated_ts FROM canvases WHERE user_id=%s AND canvas_id=%s",
                (user_id, canvas_id),
            )
            row = cur.fetchone()
        if not row:
            return None
        keys = ("user_id", "canvas_id", "title", "graph_json", "checksum", "node_count",
                "edge_count", "version", "created_ts", "updated_ts")
        return dict(zip(keys, row))

    @_resilient
    def list_canvases(self, user_id: str | None = None) -> list[dict[str, Any]]:
        sql = ("SELECT user_id, canvas_id, title, checksum, node_count, edge_count,"
               " version, created_ts, updated_ts FROM canvases")
        args: tuple = ()
        if user_id is not None:
            sql += " WHERE user_id=%s"
            args = (user_id,)
        keys = ("user_id", "canvas_id", "title", "checksum", "node_count",
                "edge_count", "version", "created_ts", "updated_ts")
        with self._tx() as cur:
            cur.execute(sql, args)
            rows = cur.fetchall()
        return [dict(zip(keys, row)) for row in rows]

    @_resilient
    def canvas_count(self) -> int:
        with self._tx() as cur:
            cur.execute("SELECT count(*) FROM canvases")
            row = cur.fetchone()
        return row[0]

    # ------------------------------------------------------------ executions
    @_resilient
    def log_execution(self, user_id: str, canvas_id: str | None, status: str, *,
                      runtime_s=None, error=None, meta=None, ts=None) -> None:
        with self._tx() as cur:
            cur.execute(
                "INSERT INTO executions(user_id, canvas_id, ts, status, runtime_s, error, meta_json)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (user_id, canvas_id, ts or time.time(), status, runtime_s, error,
                 json.dumps(meta or {})),
            )

    @_resilient
    def list_executions(self, user_id: str | None = None, canvas_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT user_id, canvas_id, ts, status, runtime_s, error, meta_json FROM executions"
        conds, args = [], []
        if user_id is not None:
            conds.append("user_id=%s")
            args.append(user_id)
        if canvas_id is not None:
            conds.append("canvas_id=%s")
            args.append(canvas_id)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        keys = ("user_id", "canvas_id", "ts", "status", "runtime_s", "error", "meta_json")
        with self._tx() as cur:
            cur.execute(sql, tuple(args))
            rows = cur.fetchall()
        return [dict(zip(keys, row)) for row in rows]


def open_feedback_store(path_or_url: str):
    """Factory: pick the backend from the RUNBOOK_STORE value."""
    if path_or_url.startswith(("postgres://", "postgresql://")):
        return PostgresFeedbackStore(path_or_url)
    path = path_or_url
    if path.startswith("sqlite://"):
        # sqlite:///var/lib/x.sqlite3 -> /var/lib/x.sqlite3 ; sqlite://rel -> rel
        path = path[len("sqlite://"):]
    return FeedbackStore(path)

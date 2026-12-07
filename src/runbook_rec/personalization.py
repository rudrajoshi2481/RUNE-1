"""Personalization + feedback-learning layer for the runbook recommender.

Production-shaped foundation:
- FeedbackStore: SQLite-backed event log (impressions, accepts, rejects)
  plus per-user transition statistics with recency weighting.
- PersonalProfile: derived per-user signals (node affinity vector,
  repeat/explore ratio, negative memory).
- PersonalizedSemanticTransfer: semantic_transfer whose scoring weights
  adapt per user from accumulated feedback. Falls back to global
  statistics when a user is new (cold-start of the user themselves).
- GlobalLearning: aggregates anonymized transition statistics across
  users so the system improves globally over time.

Design rules (hard-won project lessons applied):
- counting-scale statistics only; no gradient training at this data volume
- every personalization term is additive and bounded, so feedback can
  never destabilize ranking
- cold-start semantics always survive personalization: feedback adjusts,
  never replaces, the catalog layer
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .recommenders import SemanticTransferRecommender

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,          -- impression | accept | reject | ignore | insert | delete
    source_type TEXT,
    candidate_type TEXT,
    task TEXT,                   -- next | branch | insertion
    rank_shown INTEGER,
    meta_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_user ON events(user_id, ts);
CREATE INDEX IF NOT EXISTS idx_events_pair ON events(source_type, candidate_type);

CREATE TABLE IF NOT EXISTS transitions (
    user_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    target_type TEXT NOT NULL,
    count REAL NOT NULL,
    last_ts REAL NOT NULL,
    PRIMARY KEY (user_id, source_type, target_type)
);

-- Port-level wiring evidence: one row per (type pair, port pair) per user.
-- Separated from transitions because one type pair can be carried by
-- several different port pairs across occasions; the type-pair key in
-- transitions cannot represent that. This is the table retraining mines
-- for port-prediction improvements — transitions alone never capture it.
CREATE TABLE IF NOT EXISTS wirings (
    user_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    target_type TEXT NOT NULL,
    source_port TEXT NOT NULL,
    target_port TEXT NOT NULL,
    count REAL NOT NULL,
    last_ts REAL NOT NULL,
    PRIMARY KEY (user_id, source_type, target_type, source_port, target_port)
);

-- Full-canvas snapshots: the complete graph behind the edges, keyed by
-- (user_id, canvas_id) with upsert semantics — re-saving the same canvas
-- updates this row in place instead of accreting copies. graph_json is the
-- runbook-format JSON the client sent, so snapshots are directly
-- exportable as training-ready .runbook files. checksum dedupes debounced
-- re-saves that change nothing; version counts real content changes only.
CREATE TABLE IF NOT EXISTS canvases (
    user_id TEXT NOT NULL,
    canvas_id TEXT NOT NULL,
    title TEXT,
    graph_json TEXT NOT NULL,
    checksum TEXT NOT NULL,
    node_count INTEGER NOT NULL,
    edge_count INTEGER NOT NULL,
    version INTEGER NOT NULL,
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL,
    PRIMARY KEY (user_id, canvas_id)
);

-- Execution outcomes: did the workflow actually RUN? Append-only log —
-- one row per run, so success-rate evolution per canvas is visible.
-- Execution validity is the difference between workflows that look right
-- and workflows that are right; training can weight/filter by it. Without
-- this table the feedback system knows what users build but never whether
-- it worked.
CREATE TABLE IF NOT EXISTS executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    canvas_id TEXT,
    ts REAL NOT NULL,
    status TEXT NOT NULL,      -- success | failed | partial | cancelled
    runtime_s REAL,
    error TEXT,
    meta_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_executions_canvas ON executions(user_id, canvas_id, ts);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

HALF_LIFE_DAYS = 30.0  # recency: transitions lose half their weight per month


class FeedbackStore:
    """Durable per-user event + transition statistics in one SQLite file."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        # check_same_thread=False: the store is shared across ASGI worker
        # threads. C-level sqlite serialization plus service-level locking
        # around writes make this safe; Python 3.11+ sqlite3 is compiled
        # in serialized threading mode on standard builds.
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        # WAL + busy_timeout: multi-process deployments (uvicorn workers) share
        # this file. WAL permits concurrent readers during writes; the busy
        # timeout converts lock collisions into brief waits instead of errors.
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self.db.commit()

    def query_rows(self, sql: str) -> list[tuple]:
        """Analytics escape hatch: run a read-only aggregate query."""
        cur = self.db.execute(sql)
        return list(cur.fetchall())

    def describe(self) -> dict:
        return {"backend": "sqlite", "location": str(self.path)}

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------- events
    def log_event(self, user_id: str, kind: str, *, source_type=None, candidate_type=None,
                  task="next", rank_shown=None, meta=None, ts=None) -> None:
        self.db.execute(
            "INSERT INTO events(user_id, ts, kind, source_type, candidate_type, task, rank_shown, meta_json)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (user_id, ts or time.time(), kind, source_type, candidate_type, task, rank_shown,
             json.dumps(meta or {})),
        )
        self.db.commit()

    def log_transition(self, user_id: str, source_type: str, target_type: str, ts=None,
                       *, source_port=None, target_port=None) -> None:
        ts = ts or time.time()
        self.db.execute(
            "INSERT INTO transitions(user_id, source_type, target_type, count, last_ts) VALUES (?,?,?,1,?)"
            " ON CONFLICT(user_id, source_type, target_type) DO UPDATE SET count=count+1, last_ts=excluded.last_ts",
            (user_id, source_type, target_type, ts),
        )
        if source_port and target_port:
            self.db.execute(
                "INSERT INTO wirings(user_id, source_type, target_type, source_port, target_port, count, last_ts)"
                " VALUES (?,?,?,?,?,1,?)"
                " ON CONFLICT(user_id, source_type, target_type, source_port, target_port)"
                " DO UPDATE SET count=count+1, last_ts=excluded.last_ts",
                (user_id, source_type, target_type, source_port, target_port, ts),
            )
        self.db.commit()

    def last_transition_ts(self, user_id: str, source_type: str, target_type: str) -> float | None:
        row = self.db.execute(
            "SELECT last_ts FROM transitions WHERE user_id=? AND source_type=? AND target_type=?",
            (user_id, source_type, target_type),
        ).fetchone()
        return row[0] if row else None

    def last_event_ts(self, user_id: str) -> float | None:
        """Newest event timestamp for a user: the cross-instance 'did anything
        change since I cached this user' probe. Indexed on (user_id, ts)."""
        row = self.db.execute("SELECT max(ts) FROM events WHERE user_id=?", (user_id,)).fetchone()
        return row[0] if row and row[0] is not None else None

    def recent_reinforced_accept(self, user_id: str, source_type: str, target_type: str, since: float) -> bool:
        """True if an accept already reinforced this edge since `since` —
        lets /v1/transition recognize an edge the accept channel counted."""
        row = self.db.execute(
            "SELECT 1 FROM events WHERE user_id=? AND kind='accept' AND source_type=? AND candidate_type=?"
            " AND ts>=? AND meta_json LIKE ? LIMIT 1",
            (user_id, source_type, target_type, since, '%"reinforced": true%'),
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------ queries
    def acceptance_rate(self, user_id: str) -> float | None:
        row = self.db.execute(
            "SELECT sum(kind='accept'), sum(kind IN ('accept','reject','ignore')) FROM events WHERE user_id=?",
            (user_id,),
        ).fetchone()
        if not row or not row[1]:
            return None
        return (row[0] or 0) / row[1]

    def negative_memory(self, user_id: str) -> Counter:
        """Candidates the user repeatedly rejected/ignored per source."""
        counts: Counter = Counter()
        for src, cand, n in self.db.execute(
            "SELECT source_type, candidate_type, count(*) FROM events"
            " WHERE user_id=? AND kind IN ('reject','ignore') GROUP BY source_type, candidate_type",
            (user_id,),
        ):
            counts[(src, cand)] = n
        return counts

    def user_transitions(self, user_id: str, *, now=None) -> list[dict[str, Any]]:
        """Recency-weighted per-user transition rows shaped like corpus transitions."""
        now = now or time.time()
        rows = []
        for src, tgt, cnt, last in self.db.execute(
            "SELECT source_type, target_type, count, last_ts FROM transitions WHERE user_id=?", (user_id,)
        ):
            age_days = max(0.0, (now - last) / 86400.0)
            weight = cnt * math.pow(0.5, age_days / HALF_LIFE_DAYS)
            rows.append({"source_type": src, "target_type": tgt, "weight": weight, "count": cnt, "last_ts": last})
        return rows

    def global_transitions(self, *, now=None) -> dict[tuple[str, str], float]:
        """Aggregated transition evidence across all users (global learning)."""
        agg: dict[tuple[str, str], float] = defaultdict(float)
        now = now or time.time()
        for src, tgt, cnt, last in self.db.execute(
            "SELECT source_type, target_type, sum(count), max(last_ts) FROM transitions GROUP BY source_type, target_type"
        ):
            age_days = max(0.0, (now - last) / 86400.0)
            agg[(src, tgt)] = cnt * math.pow(0.5, age_days / HALF_LIFE_DAYS)
        return agg

    # ------------------------------------------------------------ wirings
    def user_wirings(self, user_id: str, *, now=None) -> list[dict[str, Any]]:
        """Recency-weighted port-level wiring rows for one user."""
        now = now or time.time()
        rows = []
        for src, tgt, sp, tp, cnt, last in self.db.execute(
            "SELECT source_type, target_type, source_port, target_port, count, last_ts"
            " FROM wirings WHERE user_id=?", (user_id,)
        ):
            age_days = max(0.0, (now - last) / 86400.0)
            weight = cnt * math.pow(0.5, age_days / HALF_LIFE_DAYS)
            rows.append({
                "source_type": src, "target_type": tgt,
                "source_port": sp, "target_port": tp,
                "weight": weight, "count": cnt, "last_ts": last,
            })
        return rows

    def global_wirings(self, *, now=None) -> list[dict[str, Any]]:
        """Port-level wiring evidence aggregated across users (anonymized).

        Retraining mines this: exact (type pair, port pair) frequencies with
        per-user support counts — the data port prediction can never learn
        from type-level transitions alone.
        """
        now = now or time.time()
        agg: dict[tuple, dict[str, Any]] = {}
        for src, tgt, sp, tp, total, users, last in self.db.execute(
            "SELECT source_type, target_type, source_port, target_port, sum(count),"
            " count(DISTINCT user_id), max(last_ts) FROM wirings"
            " GROUP BY source_type, target_type, source_port, target_port"
        ):
            age_days = max(0.0, (now - last) / 86400.0)
            weight = total * math.pow(0.5, age_days / HALF_LIFE_DAYS)
            agg[(src, tgt, sp, tp)] = {
                "source_type": src, "target_type": tgt,
                "source_port": sp, "target_port": tp,
                "count": total, "users": users, "weight": weight, "last_ts": last,
            }
        return list(agg.values())

    # ------------------------------------------------------------ canvases
    def upsert_canvas(self, user_id: str, canvas_id: str, title: str | None,
                      graph_json: str, checksum: str, node_count: int, edge_count: int,
                      ts=None) -> tuple[str, int]:
        """Insert or update one canvas snapshot. Returns (status, version):
        'created' on first sight, 'updated' when the content checksum changed
        (version increments), 'unchanged' when the same content is re-saved
        (no version churn — debounced clients can POST freely)."""
        ts = ts or time.time()
        row = self.db.execute(
            "SELECT checksum, title, version FROM canvases WHERE user_id=? AND canvas_id=?",
            (user_id, canvas_id),
        ).fetchone()
        if row is None:
            self.db.execute(
                "INSERT INTO canvases(user_id, canvas_id, title, graph_json, checksum,"
                " node_count, edge_count, version, created_ts, updated_ts)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (user_id, canvas_id, title, graph_json, checksum, node_count, edge_count, 1, ts, ts),
            )
            self.db.commit()
            return "created", 1
        old_checksum, old_title, version = row
        if old_checksum == checksum:
            if (old_title or "") != (title or ""):
                self.db.execute(
                    "UPDATE canvases SET title=?, updated_ts=? WHERE user_id=? AND canvas_id=?",
                    (title, ts, user_id, canvas_id),
                )
                self.db.commit()
            return "unchanged", version
        self.db.execute(
            "UPDATE canvases SET title=?, graph_json=?, checksum=?, node_count=?, edge_count=?,"
            " version=version+1, updated_ts=? WHERE user_id=? AND canvas_id=?",
            (title, graph_json, checksum, node_count, edge_count, ts, user_id, canvas_id),
        )
        self.db.commit()
        return "updated", version + 1

    def get_canvas(self, user_id: str, canvas_id: str) -> dict[str, Any] | None:
        row = self.db.execute(
            "SELECT user_id, canvas_id, title, graph_json, checksum, node_count, edge_count,"
            " version, created_ts, updated_ts FROM canvases WHERE user_id=? AND canvas_id=?",
            (user_id, canvas_id),
        ).fetchone()
        if not row:
            return None
        keys = ("user_id", "canvas_id", "title", "graph_json", "checksum", "node_count",
                "edge_count", "version", "created_ts", "updated_ts")
        return dict(zip(keys, row))

    def list_canvases(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Metadata rows (no graph_json) — for dashboards and export iteration."""
        sql = ("SELECT user_id, canvas_id, title, checksum, node_count, edge_count,"
               " version, created_ts, updated_ts FROM canvases")
        args: tuple = ()
        if user_id is not None:
            sql += " WHERE user_id=?"
            args = (user_id,)
        keys = ("user_id", "canvas_id", "title", "checksum", "node_count",
                "edge_count", "version", "created_ts", "updated_ts")
        return [dict(zip(keys, row)) for row in self.db.execute(sql, args)]

    def canvas_count(self) -> int:
        return self.db.execute("SELECT count(*) FROM canvases").fetchone()[0]

    # ------------------------------------------------------------ executions
    def log_execution(self, user_id: str, canvas_id: str | None, status: str, *,
                      runtime_s=None, error=None, meta=None, ts=None) -> None:
        self.db.execute(
            "INSERT INTO executions(user_id, canvas_id, ts, status, runtime_s, error, meta_json)"
            " VALUES (?,?,?,?,?,?,?)",
            (user_id, canvas_id, ts or time.time(), status, runtime_s, error,
             json.dumps(meta or {})),
        )
        self.db.commit()

    def list_executions(self, user_id: str | None = None, canvas_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT user_id, canvas_id, ts, status, runtime_s, error, meta_json FROM executions"
        conds, args = [], []
        if user_id is not None:
            conds.append("user_id=?")
            args.append(user_id)
        if canvas_id is not None:
            conds.append("canvas_id=?")
            args.append(canvas_id)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        keys = ("user_id", "canvas_id", "ts", "status", "runtime_s", "error", "meta_json")
        return [dict(zip(keys, row)) for row in self.db.execute(sql, tuple(args))]


class PersonalizedSemanticTransfer(SemanticTransferRecommender):
    """semantic_transfer + per-user adaptive adjustments.

    Personalization terms (all additive, all bounded):
      + personal exact-history counts (recency-weighted) — user repeats themselves
      + global cross-user transfer evidence — system improves globally
      - negative memory penalty — don't re-suggest rejected candidates
      + user-affinity bonus — candidates near the user's usage centroid
    """

    # Must exceed the maximum realistic base score (~4-5): when a user's
    # personal ratio saturates at 1.0 ("every time I extend A, I choose X"),
    # the habit dominates the global prior. Anything smaller caps how much
    # a user can ever adapt their own copilot — a product bug measured in
    # the server integration tests.
    W_PERSONAL = 5.0
    W_GLOBAL = 1.0
    W_NEGATIVE = 0.5
    W_AFFINITY = 0.15

    def __init__(self, store: FeedbackStore | None = None, user_id: str | None = None) -> None:
        super().__init__()
        self.store = store
        self.user_id = user_id
        self.personal_counts: Counter = Counter()
        self.personal_totals: Counter = Counter()
        self.global_counts: dict[tuple[str, str], float] = {}
        self.negatives: Counter = Counter()
        self.affinity = None

    def load_feedback(self, embedder=None) -> None:
        if not self.store or not self.user_id:
            return
        rows = self.store.user_transitions(self.user_id)
        for row in rows:
            pair = (row["source_type"], row["target_type"])
            self.personal_counts[pair] += row["weight"]
            self.personal_totals[row["source_type"]] += row["weight"]
        self.global_counts = self.store.global_transitions()
        self.negatives = self.store.negative_memory(self.user_id)
        # user affinity: mean embedding of nodes the user actually wired up
        if self.embedding_matrix is not None:
            used = [t for (s, t) in self.personal_counts if t in self.embedding_index]
            if used:
                import numpy as np
                mat = self.embedding_matrix[[self.embedding_index[t] for t in used]]
                centroid = mat.mean(axis=0)
                norm = float(np.linalg.norm(centroid)) or 1.0
                self.affinity = centroid / norm
        self._precompute_sparse()

    def _precompute_sparse(self) -> None:
        """Preprocess feedback into per-source sparse delta maps.

        Serving-time cost must be proportional to the user's evidence (sparse),
        not the catalog size (962+). Three artifacts:
          personal_by_source: source -> {candidate: weighted-ratio term}
          sparse_delta_by_source: source -> {candidate: full sparse delta}
            (personal + global + negative — everything except affinity)
          affinity_scores: {candidate: affinity-term} or None — precomputed
            once per user-model build instead of 962 dot products per request
        """
        import math as _math
        self.personal_by_source: dict[str, dict[str, float]] = {}
        for (src, cand), weight in self.personal_counts.items():
            total = self.personal_totals.get(src, 0.0)
            if total:
                self.personal_by_source.setdefault(src, {})[cand] = weight / total
        self.sparse_delta_by_source: dict[str, dict[str, float]] = {}
        for src, cmap in self.personal_by_source.items():
            for cand, ratio in cmap.items():
                self.sparse_delta_by_source.setdefault(src, {})[cand] = self.W_PERSONAL * ratio
        for (src, cand), ev in self.global_counts.items():
            if ev:
                term = self.W_GLOBAL * (_math.log1p(ev) / 5.0)
                self.sparse_delta_by_source.setdefault(src, {})[cand] = (
                    self.sparse_delta_by_source.setdefault(src, {}).get(cand, 0.0) + term
                )
        for (src, cand), n in self.negatives.items():
            penalty = self.W_NEGATIVE * min(1.0, n / 3.0)
            self.sparse_delta_by_source.setdefault(src, {})[cand] = (
                self.sparse_delta_by_source.setdefault(src, {}).get(cand, 0.0) - penalty
            )
        self.affinity_scores = None
        if self.affinity is not None and self.embedding_matrix is not None:
            import numpy as np
            dots = self.embedding_matrix @ self.affinity
            self.affinity_scores = {
                key: self.W_AFFINITY * max(0.0, float(dots[idx]))
                for key, idx in self.embedding_index.items()
                if float(dots[idx]) > 0.0
            }

    def personalization_delta(self, source_type: str, candidate_type: str) -> float:
        """The user-specific additive adjustment, independent of base cost.

        Cheap by design: dict lookups plus at most one small dot product.
        The serving layer adds this to globally-cached base scores, so the
        expensive user-independent ranking is computed once per source for
        ALL users instead of once per user per source.
        """
        pair = (source_type, candidate_type)
        total = self.personal_totals.get(source_type, 0.0)
        personal = self.personal_counts.get(pair, 0.0) / total if total else 0.0
        global_ev = self.global_counts.get(pair, 0.0)
        global_term = math.log1p(global_ev) / 5.0 if global_ev else 0.0  # bounded compression
        negative = min(1.0, self.negatives.get(pair, 0) / 3.0)  # saturates after 3 rejects
        affinity = 0.0
        if self.affinity is not None and candidate_type in (self.embedding_index or {}):
            import numpy as np
            vec = self.embedding_matrix[self.embedding_index[candidate_type]]
            affinity = max(0.0, float(np.dot(self.affinity, vec)))
        return (
            self.W_PERSONAL * personal
            + self.W_GLOBAL * global_term
            - self.W_NEGATIVE * negative
            + self.W_AFFINITY * affinity
        )

    def score(self, source_type: str, candidate_type: str) -> float:
        base = super().score(source_type, candidate_type)
        if base == 0.0:
            return 0.0
        return base + self.personalization_delta(source_type, candidate_type)


def build_store_schema_doc() -> str:
    return SCHEMA

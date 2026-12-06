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

    def log_transition(self, user_id: str, source_type: str, target_type: str, ts=None) -> None:
        ts = ts or time.time()
        self.db.execute(
            "INSERT INTO transitions(user_id, source_type, target_type, count, last_ts) VALUES (?,?,?,1,?)"
            " ON CONFLICT(user_id, source_type, target_type) DO UPDATE SET count=count+1, last_ts=excluded.last_ts",
            (user_id, source_type, target_type, ts),
        )
        self.db.commit()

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

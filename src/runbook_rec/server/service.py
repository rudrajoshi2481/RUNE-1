"""RecommendationService: the production runtime.

Holds the fitted day-one prior models (semantic_transfer for next-node and
branching, type_markov composition for insertion), the full node catalog,
and the per-user personalization layer backed by the FeedbackStore.

Deployment shape (validated in the research phase):
  - generated corpus transitions form the day-one prior
  - catalog nodes never seen in any transition still rank through semantic
    inheritance — cold-start is a first-class path, not an error
  - every wired edge and every accept/reject is logged; personalization
    adjusts scores in real time (counting arithmetic, no retraining)
  - global cross-user evidence is compressed and bounded so no single
    user can destabilize another's rankings

Threading: one RLock guards the SQLite connection and the user-model
registry. Scoring itself is read-only over immutable fitted state, so the
lock is never held during ranking math. At single-machine Studio scale
(one user per backend) this is far beyond sufficient; the scaling path is
a store-per-user shard, documented in Project.md.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import json
from pathlib import Path

from ..experiment import preprocess_corpus
from ..hub_catalog import hub_registry
from ..hub_client import resolve_catalog_dir
from ..insertion import InsertionRecommender
from ..personalization import PersonalizedSemanticTransfer
from ..recommenders import SemanticTransferRecommender, structurally_possible
from ..storage import open_feedback_store
from ..studio_catalog import merge_registry
from .config import ServerConfig


class RecommendationService:
    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.lock = threading.RLock()
        self.store = open_feedback_store(config.store_path)
        Path(config.cache_dir).mkdir(parents=True, exist_ok=True)
        self.base: SemanticTransferRecommender | None = None
        self.insertion: InsertionRecommender | None = None
        self.registry: dict[str, dict[str, Any]] = {}
        self.corpus_stats: dict[str, Any] = {}
        self.started_at = time.time()
        # user_id -> (model, built_ts). Dropped on any feedback write.
        self._user_models: dict[str, tuple[PersonalizedSemanticTransfer, float]] = {}

    # ------------------------------------------------------------ startup
    def start(self) -> None:
        """Load dataset/corpus + catalog, fit prior models. Called once at boot.

        Input resolution order:
          1. RUNBOOK_DATASET — the standardized artifact (production path)
          2. raw corpus + hub catalog (research/training path)
        The hub catalog itself resolves live-url -> cache -> static dump.
        """
        transitions: list[dict[str, Any]] = []
        registry: dict[str, dict[str, Any]] = {}
        self.boot_log: list[str] = []

        if self.config.dataset_dir:
            transitions, registry = self._load_dataset(self.config.dataset_dir)
            self.corpus_stats = {"dataset": self.config.dataset_dir, "transitions": len(transitions), "catalog_nodes": len(registry)}
        else:
            if self.config.corpus_paths:
                transitions, registry, stats, _graphs = preprocess_corpus(self.config.corpus_paths)
                self.corpus_stats = stats
            catalog_dir, messages = resolve_catalog_dir(
                hub_url=self.config.hub_url,
                cache_dir=self.config.cache_dir,
                static_dump=self.config.hub_packages,
            )
            self.boot_log.extend(messages)
            if catalog_dir:
                hub = hub_registry(catalog_dir)
                registry = merge_registry(registry, hub) if registry else hub
        self.registry = registry
        self.transitions = transitions

        base = SemanticTransferRecommender()
        base.fit(transitions, registry)
        self.base = base

        insertion = InsertionRecommender("type_markov")
        insertion.fit(transitions, registry)
        self.insertion = insertion

    @staticmethod
    def _load_dataset(dataset_dir: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Load the standardized RUNE dataset artifact (catalog + transitions)."""
        root = Path(dataset_dir)
        registry: dict[str, dict[str, Any]] = {}
        with (root / "catalog.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                entry = json.loads(line)
                node_type = entry.pop("type", None)
                if node_type:
                    registry[node_type] = entry
        transitions: list[dict[str, Any]] = []
        with (root / "transitions.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                transitions.append(json.loads(line))
        return transitions, registry

    # -------------------------------------------------------- user models
    def _user_model(self, user_id: str) -> PersonalizedSemanticTransfer:
        """Per-user personalized scorer, lazily built from the base fit.

        The instance shallow-shares immutable fitted state (count tables,
        embedding matrix) and layers personal/global feedback on top. Cache
        entries are dropped the moment new feedback arrives for that user,
        and expire after the configured TTL for cross-process freshness.
        """
        with self.lock:
            cached = self._user_models.get(user_id)
            if cached and (time.time() - cached[1]) < self.config.user_cache_ttl_s:
                return cached[0]
            model = PersonalizedSemanticTransfer(self.store, user_id)
            # Inherit the base fit: counts, embeddings, registry, catalog.
            base_dict = self.base.__dict__ if self.base else {}
            for key, value in base_dict.items():
                if key not in ("store", "user_id", "_rank_cache"):
                    model.__dict__[key] = value
            model._rank_cache = type(model._rank_cache)()
            model.personal_counts = type(model.personal_counts)()
            model.personal_totals = type(model.personal_totals)()
            model.negatives = type(model.negatives)()
            model.affinity = None
            model.load_feedback()
            self._user_models[user_id] = (model, time.time())
            return model

    def invalidate_user(self, user_id: str) -> None:
        with self.lock:
            self._user_models.pop(user_id, None)

    # ---------------------------------------------------------- endpoints
    def suggest_next(
        self,
        user_id: str,
        source_type: str,
        *,
        exclude_types: list[str] | None = None,
        top_k: int | None = None,
        task: str = "next",
    ) -> dict[str, Any]:
        if source_type not in self.registry:
            return {"error": "unknown_source_type", "source_type": source_type, "suggestions": []}
        user = self._user_model(user_id)
        top_k = min(top_k or self.config.default_top_k, self.config.max_top_k)
        exclude = set(exclude_types or [])
        # Shared-base + per-user-delta architecture (stress-test driven):
        # the base ranking is user-independent, so it is computed once per
        # source GLOBALLY and shared across all users through the base
        # model's rank cache. Personalization is an additive delta — cheap
        # dict lookups — applied per user afterwards. Rows are copied before
        # mutation because rank() returns cache-shared dicts.
        adjusted = self._adjusted_rows(user, source_type)
        out = []
        for row in adjusted:
            if row["type"] in exclude:
                continue
            if row["score"] <= 0:
                continue
            out.append(self._decorate(self.base, source_type, row))
            if len(out) >= top_k:
                break
        self._normalize_confidence(out)
        return {
            "task": task,
            "source_type": source_type,
            "suggestions": out,
            "personalized": self._has_feedback(user_id),
        }

    def _adjusted_rows(self, user: PersonalizedSemanticTransfer, source_type: str) -> list[dict[str, Any]]:
        """Base ranking for one source with per-user feedback deltas applied.

        Shared-base + per-user-delta architecture (stress-test driven):
        the base ranking is user-independent, so it is computed once per
        source GLOBALLY and shared across all users through the base
        model's rank cache. Personalization is an additive delta — cheap
        dict lookups — applied per user afterwards. Rows are copied before
        mutation because rank() returns cache-shared dicts.
        """
        base_rows = self.base.rank(source_type, self.registry, top_k=None)
        sparse = getattr(user, "sparse_delta_by_source", {}).get(source_type)
        affinity = getattr(user, "affinity_scores", None)
        if not sparse and not affinity:
            # cold user: zero personalization — serve the shared base ranking
            # directly with zero per-candidate work.
            return [
                {"type": row["type"], "label": row["label"], "score": row["score"]}
                for row in base_rows if row["score"] > 0
            ]
        adjusted = []
        for row in base_rows:
            base_score = row["score"]
            if base_score <= 0:
                continue  # forbidden/impossible — feedback may not resurrect
            cand = row["type"]
            delta = (sparse.get(cand, 0.0) if sparse else 0.0) + (affinity.get(cand, 0.0) if affinity else 0.0)
            adjusted.append({"type": cand, "label": row["label"], "score": base_score + delta})
        adjusted.sort(key=lambda r: (-r["score"], r["type"]))
        return adjusted

    def suggest_wiring(
        self,
        user_id: str,
        pairs: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Edge prediction over specific type pairs — the graph-completion
        question: nodes A and B both exist unwired, so instead of "what
        should follow A" (suggest_next) this answers "how plausible is the
        A→B edge itself, and which ports would carry it".

        confidence is per-source relative — pair score divided by the
        source's best adjusted target score — so 1.0 means 'the best
        possible target for this source'. It is ranking-shape information,
        not calibrated probability, same honesty as suggest_next. Personal
        rejects push a pair's delta negative, its confidence clamps to 0,
        and the client stops showing it: the flywheel applies here too.
        """
        user = self._user_model(user_id)
        seen: set[tuple[str, str]] = set()
        unique: list[tuple[str, str]] = []
        for pair in pairs:
            key = (pair.get("source_type") or "", pair.get("target_type") or "")
            if not key[0] or not key[1] or key in seen:
                continue
            seen.add(key)
            unique.append(key)

        rows_by_source: dict[str, list[dict[str, Any]]] = {}
        for src, _tgt in unique:
            if src in rows_by_source or src not in self.registry:
                continue
            rows_by_source[src] = self._adjusted_rows(user, src)

        out: list[dict[str, Any]] = []
        for src, tgt in unique:
            src_entry = self.registry.get(src) or {}
            tgt_entry = self.registry.get(tgt) or {}
            possible = bool(tgt_entry) and structurally_possible(src_entry, tgt_entry)
            rows = rows_by_source.get(src) or []
            row = next((r for r in rows if r["type"] == tgt), None)
            best = rows[0]["score"] if rows else 0.0
            score = row["score"] if row else 0.0
            confidence = min(score / best, 1.0) if best > 0 and score > 0 else 0.0
            connect = None
            if possible:
                src_port, dst_port, pconf = self.base.predict_port_pair(src, tgt)
                if src_port and dst_port:
                    connect = {
                        "source_port": src_port,
                        "target_port": dst_port,
                        "port_confidence": round(pconf, 4),
                    }
            out.append({
                "source_type": src,
                "target_type": tgt,
                "possible": possible,
                "score": round(score, 6),
                "confidence": round(confidence, 4),
                "connect": connect,
            })
        return {"task": "wiring", "pairs": out}


    def suggest_prev(
        self,
        user_id: str,
        target_type: str,
        *,
        exclude_types: list[str] | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Reverse scan — 'what should feed this node'.

        suggest_next ranks targets for a given source; the copilot's
        upstream question is the mirror: rank sources for a given target.
        The scorer is a pair function — score(candidate, target) answers
        'how plausible is the candidate→target edge' regardless of who
        asked — so the scan evaluates every registered candidate toward
        the fixed target. Personalization applies through the same
        per-user machinery: sparse pair deltas live per source, so a
        predecessor the user rejected before stays suppressed, and type
        affinity for the target lifts pairs toward types the user favors.
        """
        if target_type not in self.registry:
            return {"error": "unknown_target_type", "target_type": target_type, "suggestions": []}
        user = self._user_model(user_id)
        top_k = min(top_k or self.config.default_top_k, self.config.max_top_k)
        exclude = set(exclude_types or [])
        sparse_by_source = getattr(user, "sparse_delta_by_source", {}) or {}
        affinity = getattr(user, "affinity_scores", None) or {}
        aff = affinity.get(target_type, 0.0)
        tgt_entry = self.registry.get(target_type) or {}
        rows: list[dict[str, Any]] = []
        for cand, entry in self.registry.items():
            if cand == target_type or cand in exclude:
                continue
            if not structurally_possible(entry, tgt_entry):
                continue
            base_score = self.base.score(cand, target_type)
            if base_score <= 0:
                continue
            delta = (sparse_by_source.get(cand) or {}).get(target_type, 0.0)
            score = base_score + delta + aff
            if score <= 0:
                continue
            rows.append({"type": cand, "label": entry.get("label") or cand, "score": score})
        rows.sort(key=lambda r: (-r["score"], r["type"]))
        rows = rows[:top_k]
        out = []
        for row in rows:
            # the suggested node is the SOURCE of the pair — ports connect
            # candidate out → target in, the opposite direction of next
            src_port, dst_port, conf = self.base.predict_port_pair(row["type"], target_type)
            out.append({
                "type": row["type"],
                "label": row["label"],
                "score": round(row["score"], 6),
                "connect": {"source_port": src_port, "target_port": dst_port, "port_confidence": round(conf, 4)},
            })
        self._normalize_confidence(out)
        return {
            "task": "prev",
            "target_type": target_type,
            "suggestions": out,
            "personalized": self._has_feedback(user_id),
        }

    def suggest_insertion(
        self,
        user_id: str,
        upstream_type: str,
        downstream_type: str,
        *,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        del user_id  # insertion personalization is research-phase; type_markov stands
        for key in (upstream_type, downstream_type):
            if key not in self.registry:
                return {"error": "unknown_node_type", "node_type": key, "suggestions": []}
        top_k = min(top_k or self.config.default_top_k, self.config.max_top_k)
        rows = self.insertion.rank(upstream_type, downstream_type, top_k=top_k)
        model = self.base
        out = []
        for row in rows:
            entry = dict(row)
            # wiring both sides of the inserted node
            src_port, mid_in, in_conf = model.predict_port_pair(upstream_type, row["type"])
            mid_out, dst_port, out_conf = model.predict_port_pair(row["type"], downstream_type)
            entry["connect_upstream"] = {"source_port": src_port, "target_port": mid_in, "port_confidence": round(in_conf, 4)}
            entry["connect_downstream"] = {"source_port": mid_out, "target_port": dst_port, "port_confidence": round(out_conf, 4)}
            entry["score"] = round(row["score"], 6)
            out.append(entry)
        self._normalize_confidence(out)
        return {"task": "insertion", "upstream_type": upstream_type, "downstream_type": downstream_type, "suggestions": out}

    def record_feedback(
        self,
        user_id: str,
        kind: str,
        *,
        source_type: str | None = None,
        candidate_type: str | None = None,
        task: str = "next",
        rank_shown: int | None = None,
        source_port: str | None = None,
        target_port: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if kind not in {"impression", "accept", "reject", "ignore", "insert", "delete"}:
            return {"error": "unknown_kind", "kind": kind}
        # Explicit port fields win; meta-carried ports are tolerated for
        # older clients. Ports land in meta_json either way so the raw event
        # stream always preserves the wiring detail for offline mining.
        meta = dict(meta or {})
        source_port = source_port or meta.get("source_port")
        target_port = target_port or meta.get("target_port")
        if source_port:
            meta.setdefault("source_port", source_port)
        if target_port:
            meta.setdefault("target_port", target_port)
        reinforced = False
        with self.lock:
            self.store.log_event(
                user_id, kind, source_type=source_type, candidate_type=candidate_type,
                task=task, rank_shown=rank_shown, meta=meta,
            )
            # Accept reinforcement (suggestion.md contract): an accept is a
            # strong positive — the suggestion materialized as a real wired
            # branch — so it must reinforce the transition AND the specific
            # port wiring, not just the analytics table.
            # Double-count guard: clients that ALSO fire /v1/transition for
            # the same edge do so within the same gesture, so a very recent
            # transition for this exact pair means the evidence is already
            # counted. Clients must still send exactly one channel per edge;
            # the guard only absorbs ordering accidents, it is not a license
            # to double-report.
            if kind == "accept" and source_type and candidate_type:
                last = self.store.last_transition_ts(user_id, source_type, candidate_type)
                if last is None or (time.time() - last) > self.config.accept_reinforce_window_s:
                    self.store.log_transition(
                        user_id, source_type, candidate_type,
                        source_port=source_port, target_port=target_port,
                    )
                    reinforced = True
            self.invalidate_user(user_id)
        return {"ok": True, "reinforced": reinforced}

    def record_transition(
        self,
        user_id: str,
        source_type: str,
        target_type: str,
        *,
        source_port: str | None = None,
        target_port: str | None = None,
    ) -> dict[str, Any]:
        """A real wired edge: the strongest learning signal there is.

        Ports are optional but precious: without them the edge teaches only
        type-level statistics and is useless for retraining port prediction.
        """
        with self.lock:
            self.store.log_transition(
                user_id, source_type, target_type,
                source_port=source_port, target_port=target_port,
            )
            meta = {}
            if source_port:
                meta["source_port"] = source_port
            if target_port:
                meta["target_port"] = target_port
            self.store.log_event(
                user_id, "accept", source_type=source_type, candidate_type=target_type,
                task="wired", meta=meta,
            )
            self.invalidate_user(user_id)
        return {"ok": True}

    # ------------------------------------------------------------ helpers
    def _decorate(self, model, source_type: str, row: dict[str, Any]) -> dict[str, Any]:
        src_port, dst_port, conf = model.predict_port_pair(source_type, row["type"])
        return {
            "type": row["type"],
            "label": row["label"],
            "score": round(row["score"], 6),
            "connect": {"source_port": src_port, "target_port": dst_port, "port_confidence": round(conf, 4)},
        }

    @staticmethod
    def _normalize_confidence(rows: list[dict[str, Any]]) -> None:
        """Relative confidence within the suggestion set: score / best score.

        Honest semantics — this is ranking-shape information, not calibrated
        probability. Calibrated probabilities require deployment feedback
        volume; documented in Project.md.
        """
        best = max((r["score"] for r in rows), default=0.0)
        for row in rows:
            row["confidence"] = round(row["score"] / best, 4) if best > 0 else 0.0

    def _has_feedback(self, user_id: str) -> bool:
        model = self._user_models.get(user_id)
        return bool(model and model[0].personal_counts)

    def stats(self) -> dict[str, Any]:
        return {
            "boot_log": getattr(self, "boot_log", []),
            "store_backend": type(self.store).__name__,
            "uptime_s": round(time.time() - self.started_at, 1),
            "catalog_nodes": len(self.registry),
            "prior_transitions": len(getattr(self, "transitions", [])),
            "active_users": len(self._user_models),
            "corpus": self.corpus_stats,
        }

    def user_stats(self, user_id: str) -> dict[str, Any]:
        rate = self.store.acceptance_rate(user_id)
        rows = self.store.user_transitions(user_id)
        return {
            "user_id": user_id,
            "acceptance_rate": rate,
            "transitions_logged": len(rows),
            "personalized": bool(rows),
        }

    def close(self) -> None:
        self.store.close()

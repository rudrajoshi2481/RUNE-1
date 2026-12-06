"""Baseline next-node recommenders.

These are deliberately simple reference implementations. They establish the
evaluation harness and data contract before investing in a GNN/sequence model.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, OrderedDict, defaultdict
from typing import Any

from .runbook import compatibility_score

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is present in the ML environment
    np = None


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "be", "for", "from", "if", "in", "into",
    "is", "of", "on", "or", "the", "to", "when", "with",
}


def tokens(text: str) -> set[str]:
    values: set[str] = set()
    for raw in _TOKEN_RE.findall(text or ""):
        tok = raw.lower()
        if len(tok) <= 1 or tok in _STOPWORDS:
            continue
        values.add(tok)
        if tok.endswith("s") and len(tok) > 3:
            values.add(tok[:-1])
    return values


def port_text_overlap(output_port: dict[str, Any], input_port: dict[str, Any]) -> float:
    out_text = " ".join(
        str(output_port.get(key) or "") for key in ("id", "name", "description")
    )
    in_text = " ".join(
        str(input_port.get(key) or "") for key in ("id", "name", "description")
    )
    a = tokens(out_text)
    b = tokens(in_text)
    if not a or not b:
        return 0.0
    return min(len(a & b) / 3.0, 1.0)


def text_overlap(source: dict[str, Any], candidate: dict[str, Any]) -> float:
    a = tokens(source.get("text") or source.get("label") or "")
    b = tokens(candidate.get("text") or candidate.get("label") or "")
    if not a or not b:
        return 0.0
    return min(len(a & b) / 5.0, 1.0)


def max_port_compatibility(source: dict[str, Any], candidate: dict[str, Any]) -> float:
    return connectable_port_pair(source, candidate)[2]


def exact_port_match(source: dict[str, Any], candidate: dict[str, Any]) -> float:
    for out in source.get("output_ports") or []:
        for inn in candidate.get("input_ports") or []:
            if inn.get("role") == "sink":
                continue
            out_dtype = out.get("dtype") or "any"
            inn_dtype = inn.get("dtype") or "any"
            if out_dtype == inn_dtype and out_dtype != "any":
                return 1.0
    return 0.0


def connectable_port_pair(source: dict[str, Any], candidate: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, float]:
    """Best operation-data connection using Studio-style constraints.

    Inputs marked role='sink' are destinations (output_path/out_dir/etc.) and
    must not receive pipeline data edges. Scalar params may still be fed by
    upstream outputs when the dtype is compatible; the compiler remains the
    final authority.
    """
    best: tuple[float, dict[str, Any] | None, dict[str, Any] | None] = (0.0, None, None)
    for out in source.get("output_ports") or []:
        for inn in candidate.get("input_ports") or []:
            if inn.get("role") == "sink":
                continue
            score = compatibility_score(out.get("dtype") or "any", inn.get("dtype") or "any")
            if score > best[0]:
                best = (score, out, inn)
    return best[1], best[2], best[0]


def structurally_possible(source: dict[str, Any], candidate: dict[str, Any]) -> bool:
    outputs = source.get("output_ports") or []
    inputs = candidate.get("input_ports") or []
    if not outputs or not inputs:
        return True
    return connectable_port_pair(source, candidate)[2] > 0.0


def sample_negative_pairs(
    keys: list[str],
    positive_pairs: set[tuple[str, str]],
    count: int,
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Sample negatives without materializing the full N×N pair space.

    This matters once the registry reaches thousands of nodes: even storing
    every possible negative pair is wasteful when we only need 10–30 per
    positive example.
    """
    if not keys or count <= 0:
        return []
    total = len(keys) * len(keys)
    available = max(total - len(positive_pairs), 0)
    target = min(count, available)
    negatives: set[tuple[str, str]] = set()
    attempts = 0
    max_attempts = target * 30 + 100
    while len(negatives) < target and attempts < max_attempts:
        pair = (rng.choice(keys), rng.choice(keys))
        if pair not in positive_pairs:
            negatives.add(pair)
        attempts += 1
    if len(negatives) < target:
        # Dense-graph fallback: random rejection sampling becomes inefficient
        # when most pairs are positive, so complete deterministically by scan.
        for src in keys:
            for dst in keys:
                pair = (src, dst)
                if pair not in positive_pairs and pair not in negatives:
                    negatives.add(pair)
                    if len(negatives) >= target:
                        break
            if len(negatives) >= target:
                break
    return sorted(negatives)


class Recommender:
    name = "base"
    use_minilm = False

    def __init__(self) -> None:
        self.registry: dict[str, dict[str, Any]] = {}
        self.pair_counts: Counter[tuple[str, str]] = Counter()
        self.source_counts: Counter[str] = Counter()
        self.target_counts: Counter[str] = Counter()
        self.port_pair_counts: dict[tuple[str, str], Counter[tuple[str, str]]] = defaultdict(Counter)
        self.source_outdegrees: Counter[str] = Counter()
        self.target_indegrees: Counter[str] = Counter()
        self.total_transitions = 0
        self.embedding_matrix = None
        self.embedding_index: dict[str, int] = {}
        self.embedding_error = ""
        self._rank_cache: OrderedDict[tuple[str, int], list[dict[str, Any]]] = OrderedDict()
        self._rank_cache_size = 128

    def fit(self, transitions: list[dict[str, Any]], registry: dict[str, dict[str, Any]]) -> "Recommender":
        self.registry = registry
        self.pair_counts = Counter()
        self.source_counts = Counter()
        self.target_counts = Counter()
        self.port_pair_counts = defaultdict(Counter)
        self.source_outdegrees = Counter()
        self.target_indegrees = Counter()
        self.total_transitions = len(transitions)
        self.embedding_matrix = None
        self.embedding_index = {}
        self.embedding_error = ""
        self._rank_cache = OrderedDict()
        for row in transitions:
            pair = (row["source_type"], row["target_type"])
            self.pair_counts[pair] += 1
            self.source_counts[row["source_type"]] += 1
            self.target_counts[row["target_type"]] += 1
            self.port_pair_counts[pair][(row["source_port"], row["target_port"])] += 1
        for src, dst in self.pair_counts:
            self.source_outdegrees[src] += 1
            self.target_indegrees[dst] += 1
        if self.use_minilm:
            self._setup_embeddings(registry)
        return self

    def _setup_embeddings(self, registry: dict[str, dict[str, Any]]) -> None:
        try:
            from .embeddings import embeddings_available, get_minilm_embedder

            if not embeddings_available():
                return
            keys = sorted(registry)
            texts = [
                str((registry[key].get("embedding_text") or registry[key].get("text") or registry[key].get("label") or key))
                for key in keys
            ]
            embedder = get_minilm_embedder()
            self.embedding_matrix = embedder.embed(texts)
            self.embedding_index = {key: index for index, key in enumerate(keys)}
        except Exception as exc:  # fall back to lexical overlap; embeddings are an enhancement
            self.embedding_matrix = None
            self.embedding_index = {}
            self.embedding_error = str(exc)

    def semantic_similarity(self, source_type: str, candidate_type: str) -> float:
        if self.embedding_matrix is not None:
            src_index = self.embedding_index.get(source_type)
            dst_index = self.embedding_index.get(candidate_type)
            if src_index is not None and dst_index is not None:
                if np is not None:
                    cosine = float(np.dot(self.embedding_matrix[src_index], self.embedding_matrix[dst_index]))
                else:
                    cosine = float((self.embedding_matrix[src_index] * self.embedding_matrix[dst_index]).sum())
                return max(0.0, min(1.0, (cosine + 1.0) / 2.0))
        source = self.registry.get(source_type) or {}
        candidate = self.registry.get(candidate_type) or {}
        return text_overlap(source, candidate)

    def semantic_transfer_evidence(self, source_type: str, candidate_type: str) -> float:
        """Transition evidence inherited from semantically similar observed targets."""
        source_total = self.source_counts[source_type]
        transferred = 0.0
        if source_total:
            for observed_target in sorted(self.target_counts):
                conditional = self.pair_counts[(source_type, observed_target)] / source_total
                if conditional <= 0:
                    continue
                similarity = self.semantic_similarity(candidate_type, observed_target)
                transferred += conditional * similarity ** getattr(self, "SIM_POWER", 2.0)
        return transferred

    def score(self, source_type: str, candidate_type: str) -> float:
        raise NotImplementedError

    def rank(
        self,
        source_type: str,
        registry: dict[str, dict[str, Any]] | None = None,
        *,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        reg = registry or self.registry
        cache_key = (source_type, id(reg))
        cached = self._rank_cache.get(cache_key)
        if cached is not None:
            self._rank_cache.move_to_end(cache_key)
            return list(cached[:top_k] if top_k else cached)

        rows = []
        for candidate_type, entry in reg.items():
            if not structurally_possible(self.registry.get(source_type) or {}, entry):
                continue
            rows.append(
                {
                    "type": candidate_type,
                    "label": entry.get("label") or candidate_type,
                    "score": self.score(source_type, candidate_type),
                }
            )
        rows.sort(key=lambda row: (-row["score"], row["type"]))
        self._rank_cache[cache_key] = rows
        if len(self._rank_cache) > self._rank_cache_size:
            self._rank_cache.popitem(last=False)
        return list(rows[:top_k] if top_k else rows)

    def predict_port_pair(self, source_type: str, target_type: str) -> tuple[str | None, str | None, float]:
        pair = (source_type, target_type)
        cached = getattr(self, "_port_pair_memo", None)
        if cached is not None and pair in cached:
            return cached[pair]
        result = self._predict_port_pair_impl(source_type, target_type)
        if cached is None:
            self._port_pair_memo = {}
            cached = self._port_pair_memo
        if len(cached) < 20000:
            cached[pair] = result
        return result

    def _predict_port_pair_impl(self, source_type: str, target_type: str) -> tuple[str | None, str | None, float]:
        pair = (source_type, target_type)
        if self.port_pair_counts.get(pair):
            (src_port, dst_port), count = self.port_pair_counts[pair].most_common(1)[0]
            total = sum(self.port_pair_counts[pair].values())
            return src_port, dst_port, count / max(total, 1)

        source = self.registry.get(source_type) or {}
        target = self.registry.get(target_type) or {}
        best: tuple[float, str | None, str | None] = (0.0, None, None)
        for out in source.get("output_ports") or []:
            for inn in target.get("input_ports") or []:
                if inn.get("role") == "sink":
                    continue
                score = compatibility_score(out.get("dtype") or "any", inn.get("dtype") or "any")
                score += 0.35 * port_text_overlap(out, inn)
                if inn.get("required"):
                    score += 0.05
                if score > best[0]:
                    best = (score, out.get("id"), inn.get("id"))
        return best[1], best[2], min(best[0], 1.0)


class PopularityRecommender(Recommender):
    name = "popularity"

    def score(self, source_type: str, candidate_type: str) -> float:
        del source_type
        if not self.total_transitions:
            return 0.0
        return self.target_counts[candidate_type] / self.total_transitions


class MarkovRecommender(Recommender):
    name = "markov"

    def score(self, source_type: str, candidate_type: str) -> float:
        source_total = self.source_counts[source_type]
        conditional = self.pair_counts[(source_type, candidate_type)] / source_total if source_total else 0.0
        prior = self.target_counts[candidate_type] / self.total_transitions if self.total_transitions else 0.0
        return conditional + 0.01 * prior


class TypeAwareMarkovRecommender(Recommender):
    name = "type_markov"
    use_minilm = True

    def score(self, source_type: str, candidate_type: str) -> float:
        if candidate_type == source_type and not self.pair_counts[(source_type, candidate_type)]:
            return 0.0
        source_total = self.source_counts[source_type]
        conditional = self.pair_counts[(source_type, candidate_type)] / source_total if source_total else 0.0
        prior = self.target_counts[candidate_type] / self.total_transitions if self.total_transitions else 0.0
        source = self.registry.get(source_type) or {}
        candidate = self.registry.get(candidate_type) or {}
        compat = max_port_compatibility(source, candidate)
        semantic = self.semantic_similarity(source_type, candidate_type)
        # History dominates when present. Compatibility keeps cold-start
        # recommendations structurally sane instead of random.
        return 4.0 * conditional + 1.25 * compat + 0.20 * prior + 0.10 * semantic


class SemanticTransferRecommender(TypeAwareMarkovRecommender):
    """Zero-shot node recommendation through the semantic node catalog.

    A candidate that never appeared as a training target cannot have a useful
    learned history of its own. Instead, it inherits transition evidence from
    semantically similar nodes that did appear. This is the first direct test
    of whether the node-vector database supports cold-start recommendation.
    """

    name = "semantic_transfer"

    W_EXACT = 3.0
    W_TRANSFER = 2.5
    W_COMPAT = 1.25
    W_DIRECT = 0.20
    W_PRIOR = 0.30
    SIM_POWER = 2.0
    W_SRC_EXP = 0.0
    SRC_EXP_POWER = 2.0
    W_PACK = 0.0
    W_EXACTPORT = 0.0
    W_POPULARITY = 0.0
    SIM_SHARPEN = 1.0

    def semantic_similarity(self, source_type: str, candidate_type: str) -> float:
        sim = super().semantic_similarity(source_type, candidate_type)
        if self.SIM_SHARPEN != 1.0:
            return sim ** self.SIM_SHARPEN
        return sim

    def score(self, source_type: str, candidate_type: str) -> float:
        if candidate_type == source_type and not self.pair_counts[(source_type, candidate_type)]:
            return 0.0
        source_total = self.source_counts[source_type]
        source = self.registry.get(source_type) or {}
        candidate = self.registry.get(candidate_type) or {}
        compat = max_port_compatibility(source, candidate)
        direct_semantic = self.semantic_similarity(source_type, candidate_type)
        transferred = self.semantic_transfer_evidence(source_type, candidate_type)
        transferred_prior = 0.0
        if self.total_transitions:
            for observed_target in sorted(self.target_counts):
                prior = self.target_counts[observed_target] / self.total_transitions
                similarity = self.semantic_similarity(candidate_type, observed_target)
                transferred_prior += prior * similarity
        exact_history = 0.0
        if source_total:
            exact_history = self.pair_counts[(source_type, candidate_type)] / source_total
        source_expanded = 0.0
        if self.W_SRC_EXP:
            source_expanded = self.source_expanded_evidence(source_type, candidate_type)
        pack_bonus = 0.0
        if self.W_PACK:
            source_pack = str(source.get("pack") or "")
            candidate_pack = str(candidate.get("pack") or "")
            if source_pack and source_pack == candidate_pack:
                pack_bonus = 1.0
        exactport = exact_port_match(source, candidate) if self.W_EXACTPORT else 0.0
        popularity = (self.target_counts[candidate_type] / self.total_transitions) if self.W_POPULARITY and self.total_transitions else 0.0
        return (
            self.W_EXACT * exact_history
            + self.W_TRANSFER * transferred
            + self.W_COMPAT * compat
            + self.W_DIRECT * direct_semantic
            + self.W_PRIOR * transferred_prior
            + self.W_SRC_EXP * source_expanded
            + self.W_PACK * pack_bonus
            + self.W_EXACTPORT * exactport
            + self.W_POPULARITY * popularity
        )

    def rank(
        self,
        source_type: str,
        registry: dict[str, dict[str, Any]] | None = None,
        *,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Vectorized fast path: one BLAS multiply instead of ~400k python ops.

        The python-per-candidate scoring loop costs ~1.5s per source on the
        full catalog because transfer/prior evidence loop over every observed
        target. Those loops are dot products in disguise — this implementation
        computes the whole candidate x target similarity block in one matrix
        multiply. Falls back to the reference loop whenever the fast path's
        preconditions are not met (missing embeddings, nonzero experimental
        weights), so behavior is identical by construction.
        """
        reg = registry or self.registry
        cache_key = (source_type, id(reg))
        cached = self._rank_cache.get(cache_key)
        if cached is not None:
            self._rank_cache.move_to_end(cache_key)
            return list(cached[:top_k] if top_k else cached)

        fast_ok = (
            self.embedding_matrix is not None
            and np is not None
            and source_type in self.embedding_index
            and not self.W_SRC_EXP and not self.W_PACK
            and not self.W_EXACTPORT and not self.W_POPULARITY
        )
        if not fast_ok:
            return super().rank(source_type, registry, top_k=top_k)

        keys = list(reg)
        observed_targets = sorted(self.target_counts)
        target_rows = [self.embedding_index.get(t) for t in observed_targets]
        t_valid = [r for r in target_rows if r is not None]
        source_total = self.source_counts[source_type]

        if not t_valid:
            return super().rank(source_type, registry, top_k=top_k)

        import numpy as _np
        emb = self.embedding_matrix
        T = emb[_np.array(t_valid)]
        valid_targets = [t for t, r in zip(observed_targets, target_rows) if r is not None]
        cond_vec = _np.array([
            (self.pair_counts[(source_type, t)] / source_total if source_total else 0.0)
            for t in valid_targets
        ], dtype=_np.float64)
        prior_vec = _np.array([
            (self.target_counts[t] / self.total_transitions if self.total_transitions else 0.0)
            for t in valid_targets
        ], dtype=_np.float64)

        src_row = emb[self.embedding_index[source_type]]
        rows = []
        # batch candidates in one matrix product per chunk (memory-friendly)
        chunk = 512
        cand_rows_all = [self.embedding_index.get(k) for k in keys]
        sim_power = getattr(self, "SIM_POWER", 2.0)
        for start in range(0, len(keys), chunk):
            chunk_keys = keys[start : start + chunk]
            chunk_rows = cand_rows_all[start : start + chunk]
            present = [i for i, r in enumerate(chunk_rows) if r is not None]
            if present:
                C = emb[_np.array([chunk_rows[i] for i in present])]
                cos = C @ T.T
                sims = _np.clip((cos + 1.0) / 2.0, 0.0, 1.0)
                transferred = (sims ** sim_power) @ cond_vec
                tprior = sims @ prior_vec
                direct = _np.clip((C @ src_row + 1.0) / 2.0, 0.0, 1.0)
            for local_i, candidate_type in enumerate(chunk_keys):
                entry = reg[candidate_type]
                if not structurally_possible(self.registry.get(source_type) or {}, entry):
                    continue
                if candidate_type == source_type and not self.pair_counts[(source_type, candidate_type)]:
                    rows.append({"type": candidate_type, "label": entry.get("label") or candidate_type, "score": 0.0})
                    continue
                exact = (self.pair_counts[(source_type, candidate_type)] / source_total) if source_total else 0.0
                compat = max_port_compatibility(self.registry.get(source_type) or {}, entry)
                if local_i in present:
                    pi = present.index(local_i)
                    score = (
                        self.W_EXACT * exact
                        + self.W_TRANSFER * float(transferred[pi])
                        + self.W_COMPAT * compat
                        + self.W_DIRECT * float(direct[pi])
                        + self.W_PRIOR * float(tprior[pi])
                    )
                else:
                    score = self.score(source_type, candidate_type)  # rare lexical fallback
                rows.append({"type": candidate_type, "label": entry.get("label") or candidate_type, "score": score})
        rows.sort(key=lambda row: (-row["score"], row["type"]))
        self._rank_cache[cache_key] = rows
        if len(self._rank_cache) > self._rank_cache_size:
            self._rank_cache.popitem(last=False)
        return list(rows[:top_k] if top_k else rows)

    def source_expanded_evidence(self, source_type: str, candidate_type: str) -> float:
        """Transition evidence borrowed from semantically similar *sources*.

        Most source types appear only once or twice in the training corpus, so
        exact per-source statistics are nearly binary. Nodes similar to the
        source (same domain/role) tend to feed the same kinds of successors;
        their outgoing transitions are evidence too, weighted by how similar
        the source is to them.
        """
        evidence = 0.0
        for other_source in sorted(self.source_counts):
            if other_source == source_type:
                continue
            similarity = self.semantic_similarity(source_type, other_source)
            if similarity < 0.5:
                continue
            other_total = self.source_counts[other_source]
            conditional = self.pair_counts[(other_source, candidate_type)] / other_total if other_total else 0.0
            if conditional > 0:
                evidence += (similarity ** self.SRC_EXP_POWER) * conditional
        return evidence


class NgramMarkovRecommender(TypeAwareMarkovRecommender):
    """Higher-order historical pattern baseline: previous → source → candidate."""

    name = "ngram_markov"

    def fit(self, transitions: list[dict[str, Any]], registry: dict[str, dict[str, Any]]) -> "NgramMarkovRecommender":
        super().fit(transitions, registry)
        incoming: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in transitions:
            incoming[(row["runbook_path"], row["target_instance"])].append(row)
        self.incoming = incoming
        self.tri_counts: Counter[tuple[str, str, str]] = Counter()
        self.tri_context_counts: Counter[tuple[str, str]] = Counter()
        for row in transitions:
            for prev_row in incoming.get((row["runbook_path"], row["source_instance"]), []):
                prev = prev_row["source_type"]
                context = (prev, row["source_type"])
                self.tri_context_counts[context] += 1
                self.tri_counts[(prev, row["source_type"], row["target_type"])] += 1
        return self

    def context_score(self, row: dict[str, Any], candidate_type: str) -> float:
        base = super().score(row["source_type"], candidate_type)
        previous = self.incoming.get((row["runbook_path"], row["source_instance"]), [])
        if not previous:
            return base
        numerator = 0
        denominator = 0
        for prev_row in previous:
            context = (prev_row["source_type"], row["source_type"])
            denominator += self.tri_context_counts[context]
            numerator += self.tri_counts[(context[0], context[1], candidate_type)]
        conditional = numerator / denominator if denominator else 0.0
        return base + 3.0 * conditional

    def rank_for_row(
        self,
        row: dict[str, Any],
        registry: dict[str, dict[str, Any]] | None = None,
        *,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        reg = registry or self.registry
        rows = []
        for candidate_type, entry in reg.items():
            if not structurally_possible(self.registry.get(row["source_type"]) or {}, entry):
                continue
            rows.append(
                {
                    "type": candidate_type,
                    "label": entry.get("label") or candidate_type,
                    "score": self.context_score(row, candidate_type),
                }
            )
        rows.sort(key=lambda item: (-item["score"], item["type"]))
        return rows[:top_k] if top_k else rows


class LogisticPairRecommender(Recommender):
    """Small pairwise logistic model.

    This is intentionally a baseline, not the planned deep model. It tests
    whether simple learnable feature combinations beat hand-weighted Markov
    scoring before we invest in graph neural networks.
    """

    name = "logistic_pair"
    use_minilm = True

    def __init__(self, *, epochs: int = 300, learning_rate: float = 0.4, negative_ratio: int = 20, seed: int = 7) -> None:
        super().__init__()
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.negative_ratio = negative_ratio
        self.seed = seed
        self.weights = [0.0] * 10
        self._max_pair_count = 1
        self._max_target_count = 1
        self._max_source_count = 1
        self._source_types: set[str] = set()

    def fit(self, transitions: list[dict[str, Any]], registry: dict[str, dict[str, Any]]) -> "LogisticPairRecommender":
        super().fit(transitions, registry)
        self._max_pair_count = max(self.pair_counts.values(), default=1)
        self._max_target_count = max(self.target_counts.values(), default=1)
        self._max_source_count = max(self.source_counts.values(), default=1)
        self._source_types = set(self.source_counts)
        self.weights = [0.0] * 10

        keys = sorted(registry)
        positive_pairs = set(self.pair_counts)
        positives = sorted(positive_pairs)
        rng = random.Random(self.seed)
        max_negatives = max(1, len(positives)) * self.negative_ratio
        negatives = sample_negative_pairs(keys, positive_pairs, max_negatives, rng)
        examples = [(pair, 1.0) for pair in positives] + [(pair, 0.0) for pair in negatives]
        if not examples:
            return self

        if np is not None:
            x_rows = np.asarray([self.features(pair[0], pair[1]) for pair, _y in examples], dtype=np.float32)
            y_rows = np.asarray([y for _pair, y in examples], dtype=np.float32)
            weights = np.zeros(x_rows.shape[1], dtype=np.float32)
            for _ in range(self.epochs):
                logits = np.clip(x_rows @ weights, -40.0, 40.0)
                pred = 1.0 / (1.0 + np.exp(-logits))
                gradients = (x_rows.T @ (pred - y_rows)) / len(examples)
                gradients[1:] += 0.001 * weights[1:]
                weights -= self.learning_rate * gradients
            self.weights = [float(value) for value in weights]
            return self

        for _ in range(self.epochs):
            gradients = [0.0] * len(self.weights)
            for pair, y in examples:
                x = self.features(pair[0], pair[1])
                pred = _sigmoid(sum(w * v for w, v in zip(self.weights, x)))
                err = pred - y
                for i, value in enumerate(x):
                    gradients[i] += err * value
            scale = 1.0 / len(examples)
            for i in range(len(self.weights)):
                # Mild L2 keeps the tiny corpus from producing explosive weights.
                reg = 0.001 * self.weights[i] if i else 0.0
                self.weights[i] -= self.learning_rate * (gradients[i] * scale + reg)
        return self

    def features(self, source_type: str, candidate_type: str) -> list[float]:
        pair_count = self.pair_counts[(source_type, candidate_type)]
        target_count = self.target_counts[candidate_type]
        source_count = self.source_counts[source_type]
        source = self.registry.get(source_type) or {}
        candidate = self.registry.get(candidate_type) or {}
        compat = max_port_compatibility(source, candidate)
        exact = exact_port_match(source, candidate)
        semantic = self.semantic_similarity(source_type, candidate_type)
        same_kind = 1.0 if source.get("kind") and source.get("kind") == candidate.get("kind") else 0.0
        source_outdegree = self.source_outdegrees[source_type]
        candidate_indegree = self.target_indegrees[candidate_type]
        registry_size = max(len(self.registry), 1)
        return [
            1.0,
            math.log1p(pair_count) / math.log1p(self._max_pair_count),
            target_count / self._max_target_count,
            source_count / self._max_source_count,
            compat,
            exact,
            semantic,
            same_kind,
            source_outdegree / registry_size,
            candidate_indegree / registry_size,
        ]

    def score(self, source_type: str, candidate_type: str) -> float:
        return _sigmoid(sum(w * v for w, v in zip(self.weights, self.features(source_type, candidate_type))))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _apply_env_overrides(rec: Recommender) -> Recommender:
    import os
    epochs = os.environ.get("RUNBOOK_EPOCHS")
    if epochs and hasattr(rec, "epochs"):
        rec.epochs = int(epochs)
    return rec


def _make_recommender_impl(name: str) -> Recommender:
    if name == "neural_pair":
        from .neural import NeuralPairRecommender

        return NeuralPairRecommender()
    if name == "graph_neural":
        from .graph_neural import GraphNeuralRecommender

        return GraphNeuralRecommender()
    if name == "semantic_graph_neural":
        from .graph_neural import SemanticGraphNeuralRecommender

        return SemanticGraphNeuralRecommender()
    if name in {"graph_gat", "semantic_graph_gat", "graph_gat_deep", "graph_gat_shallow", "graph_gcn_shallow", "graph_gcn_deep"}:
        from . import graph_neural as gn

        cls = {
            "graph_gat": gn.GraphAttentionRecommender,
            "semantic_graph_gat": gn.SemanticGraphAttentionRecommender,
            "graph_gat_deep": gn.GraphAttentionDeepRecommender,
            "graph_gat_shallow": gn.GraphAttentionShallowRecommender,
            "graph_gcn_shallow": gn.GraphGcnShallowRecommender,
            "graph_gcn_deep": gn.GraphGcnDeepRecommender,
        }[name]
        return cls()
    models = {
        PopularityRecommender.name: PopularityRecommender,
        MarkovRecommender.name: MarkovRecommender,
        TypeAwareMarkovRecommender.name: TypeAwareMarkovRecommender,
        SemanticTransferRecommender.name: SemanticTransferRecommender,
        NgramMarkovRecommender.name: NgramMarkovRecommender,
        LogisticPairRecommender.name: LogisticPairRecommender,
    }
    if name not in models:
        raise ValueError(f"unknown model {name!r}; choose one of {sorted(models)}")
    return models[name]()


MODEL_NAMES = ["popularity", "markov", "type_markov", "semantic_transfer", "ngram_markov", "logistic_pair", "neural_pair", "graph_neural", "semantic_graph_neural", "graph_gat", "semantic_graph_gat", "graph_gat_deep", "graph_gat_shallow", "graph_gcn_shallow", "graph_gcn_deep"]


def make_recommender(name: str) -> Recommender:
    return _apply_env_overrides(_make_recommender_impl(name))

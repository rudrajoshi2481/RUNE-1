"""Node-insertion recommendation.

Task: given upstream A and downstream B, rank candidate middle nodes X such
that A → X → B is structurally and historically plausible.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .recommenders import make_recommender, max_port_compatibility, structurally_possible


def insertion_examples(transitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract A → X → B triples from operation transitions."""
    outgoing: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in transitions:
        outgoing[(row["runbook_path"], row["source_instance"])].append(row)

    examples: list[dict[str, Any]] = []
    for first in transitions:
        key = (first["runbook_path"], first["target_instance"])
        for second in outgoing.get(key, []):
            examples.append(
                {
                    "runbook_path": first["runbook_path"],
                    "upstream_instance": first["source_instance"],
                    "middle_instance": first["target_instance"],
                    "downstream_instance": second["target_instance"],
                    "upstream_type": first["source_type"],
                    "middle_type": first["target_type"],
                    "downstream_type": second["target_type"],
                    "upstream_label": first["source_label"],
                    "middle_label": first["target_label"],
                    "downstream_label": second["target_label"],
                    "in_edge_id": first["edge_id"],
                    "out_edge_id": second["edge_id"],
                    "in_source_port": first["source_port"],
                    "in_target_port": first["target_port"],
                    "out_source_port": second["source_port"],
                    "out_target_port": second["target_port"],
                }
            )
    return examples


class InsertionRecommender:
    """Pairwise-model composition for insertion: score(A→X) * score(X→B)."""

    def __init__(self, base_model_name: str = "type_markov") -> None:
        self.base_model_name = base_model_name
        self.model = None
        self.registry: dict[str, dict[str, Any]] = {}

    def fit(self, transitions: list[dict[str, Any]], registry: dict[str, dict[str, Any]]) -> "InsertionRecommender":
        self.registry = registry
        self.model = make_recommender(self.base_model_name).fit(transitions, registry)
        return self

    def score(self, upstream_type: str, middle_type: str, downstream_type: str) -> float:
        if self.model is None:
            return 0.0
        upstream = self.registry.get(upstream_type) or {}
        middle = self.registry.get(middle_type) or {}
        downstream = self.registry.get(downstream_type) or {}
        if not structurally_possible(upstream, middle) or not structurally_possible(middle, downstream):
            return 0.0
        forward = float(self.model.score(upstream_type, middle_type))
        backward = float(self.model.score(middle_type, downstream_type))
        compat = max_port_compatibility(upstream, middle) * max_port_compatibility(middle, downstream)
        # Small floor avoids impossible zeroes when one side is merely unseen
        # rather than invalid. Compatibility remains a hard constraint above.
        return (forward + 1e-4) * (backward + 1e-4) * (0.25 + compat)

    def rank(self, upstream_type: str, downstream_type: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        # The full-catalog scan is a pure function of immutable fitted counts,
        # so memoize per (upstream, downstream). Load testing showed uncached
        # insertion costing ~300ms CPU per request — at scale it starves every
        # other endpoint sharing the worker. Cached: amortized zero.
        cache = getattr(self, "_rank_memo", None)
        if cache is None:
            cache = self._rank_memo = {}
        key = (upstream_type, downstream_type)
        rows = cache.get(key)
        if rows is None:
            rows = self._rank_impl(upstream_type, downstream_type)
            if len(cache) < 20000:
                cache[key] = rows
        return list(rows[:top_k] if top_k else rows)

    def _rank_impl(self, upstream_type: str, downstream_type: str) -> list[dict[str, Any]]:
        rows = []
        for candidate, entry in self.registry.items():
            score = self.score(upstream_type, candidate, downstream_type)
            if score <= 0:
                continue
            rows.append({"type": candidate, "label": entry.get("label") or candidate, "score": score})
        rows.sort(key=lambda row: (-row["score"], row["type"]))
        return rows


def template_key(runbook_path: str) -> str:
    """Generated-corpus template key: strip the numeric filename prefix.

    `0004_single_standardize_descriptors.runbook` and another copy of the
    same template share `single_standardize_descriptors`; unknown/custom file
    names fall back to the full stem.
    """
    stem = Path(runbook_path).stem
    first, sep, rest = stem.partition("_")
    if sep and first.isdigit() and rest:
        return rest
    return stem


def evaluate_insertion(
    transitions: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    *,
    model_name: str = "type_markov",
    split: str = "edge",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate insertion under increasingly strict holdout modes.

    - `edge`: remove only the two edges forming the tested triple.
    - `runbook`: remove every transition from the tested runbook.
    - `template`: remove every generated copy of the tested workflow template.

    `edge` measures pattern recall. `template` is the honest generalization
    benchmark on the current generated corpus.
    """
    if split not in {"edge", "runbook", "template"}:
        raise ValueError(f"unknown insertion split: {split}")
    examples = insertion_examples(transitions)
    predictions: list[dict[str, Any]] = []
    for index, example in enumerate(examples):
        if split == "edge":
            removed = {
                (example["runbook_path"], example["in_edge_id"]),
                (example["runbook_path"], example["out_edge_id"]),
            }
            train = [
                row for row in transitions
                if (row["runbook_path"], row["edge_id"]) not in removed
            ]
        elif split == "runbook":
            train = [row for row in transitions if row["runbook_path"] != example["runbook_path"]]
        else:
            held_template = template_key(example["runbook_path"])
            train = [row for row in transitions if template_key(row["runbook_path"]) != held_template]
        model = InsertionRecommender(model_name).fit(train, registry)
        ranking = model.rank(example["upstream_type"], example["downstream_type"])
        ranked = [row["type"] for row in ranking]
        true = example["middle_type"]
        rank = ranked.index(true) + 1 if true in ranked else None
        predictions.append(
            {
                **example,
                "model": model_name,
                "true_rank": rank,
                "correct_top1": rank == 1,
                "correct_top3": rank is not None and rank <= 3,
                "reciprocal_rank": 1.0 / rank if rank else 0.0,
                "top1_type": ranked[0] if ranked else None,
                "top5": ranking[:5],
            }
        )
    n = len(predictions)
    metrics = {
        "model": model_name,
        "task": "node_insertion",
        "split": split,
        "examples": n,
        "accuracy_at_1": sum(r["correct_top1"] for r in predictions) / n if n else 0.0,
        "accuracy_at_3": sum(r["correct_top3"] for r in predictions) / n if n else 0.0,
        "mrr": sum(r["reciprocal_rank"] for r in predictions) / n if n else 0.0,
    }
    return metrics, predictions


def write_insertion_run(
    transitions: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    *,
    model_name: str,
    trash_dir: str | Path,
    split: str = "edge",
) -> tuple[Path, dict[str, Any]]:
    metrics, predictions = evaluate_insertion(transitions, registry, model_name=model_name, split=split)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    run_dir = Path(trash_dir) / f"{stamp}_insertion_{split}_{model_name}"
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = Path(trash_dir) / f"{stamp}_insertion_{split}_{model_name}_{suffix}"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
    )
    return run_dir, metrics

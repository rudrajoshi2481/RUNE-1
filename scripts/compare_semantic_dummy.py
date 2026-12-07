#!/usr/bin/env python3
"""Compare graph and non-graph models on the semantic context dummy corpus."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from runbook_rec.experiment import evaluate_model, preprocess_corpus


CONTEXT_SOURCES = {
    "custom:semantic_shared_quality_filter",
    "custom:semantic_table_clean_rows",
    "custom:semantic_seq_trim_reads",
    "custom:semantic_text_tokenize_text",
}

MODEL_GROUPS = {
    "popularity": "traditional_statistical",
    "markov": "traditional_statistical",
    "type_markov": "traditional_statistical_plus_type_semantics",
    "ngram_markov": "higher_order_statistical",
    "logistic_pair": "pairwise_statistical_ml",
    "neural_pair": "pairwise_neural_no_graph",
    "graph_neural": "graph_neural",
}


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows) if rows else 0.0


def summarize_predictions(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    critical = [row for row in predictions if row["source_type"] in CONTEXT_SOURCES]

    def pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "examples": len(rows),
            "accuracy_at_1": mean(rows, "correct_top1"),
            "accuracy_at_3": mean(rows, "correct_top3"),
            "mrr": mean(rows, "reciprocal_rank"),
        }

    by_source = {}
    for source in sorted(CONTEXT_SOURCES):
        rows = [row for row in critical if row["source_type"] == source]
        if rows:
            by_source[source] = pack(rows)
    return {
        "overall": pack(predictions),
        "context_dependent": pack(critical),
        "context_by_source": by_source,
    }


def compare_models(
    transitions: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    *,
    models: list[str],
    split: str,
) -> dict[str, Any]:
    results = {}
    for model in models:
        metrics, predictions = evaluate_model(model, transitions, registry, split=split)
        results[model] = {
            "group": MODEL_GROUPS.get(model, "other"),
            "metrics": metrics,
            "summary": summarize_predictions(predictions),
            "predictions": predictions,
        }
    return results


def print_table(results: dict[str, Any]) -> None:
    print("model          group                                overall@1  context@1  context@3  context_mrr")
    for model, result in results.items():
        overall = result["summary"]["overall"]
        critical = result["summary"]["context_dependent"]
        print(
            f"{model:14s} {result['group']:36s} "
            f"{overall['accuracy_at_1']:.3f}     {critical['accuracy_at_1']:.3f}      "
            f"{critical['accuracy_at_3']:.3f}      {critical['mrr']:.3f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=["generated/semantic_dummy"])
    parser.add_argument("--models", nargs="+", default=list(MODEL_GROUPS))
    parser.add_argument("--split", default="random-edge", choices=["random-edge", "random-runbook", "loo-type-pair"])
    parser.add_argument("--out", default="trash/semantic_dummy_comparison.json")
    parser.add_argument("--keep-predictions", action="store_true")
    args = parser.parse_args()

    transitions, registry, stats, _graphs = preprocess_corpus(args.data)
    results = compare_models(transitions, registry, models=args.models, split=args.split)
    print(
        f"corpus: {stats['runbooks']} runbooks, {stats['registry_nodes']} node types, "
        f"{stats['operation_transitions']} transitions, split={args.split}"
    )
    print_table(results)

    output = {
        "corpus": {key: value for key, value in stats.items() if key != "runbook_files"},
        "split": args.split,
        "context_sources": sorted(CONTEXT_SOURCES),
        "results": results,
    }
    if not args.keep_predictions:
        for result in output["results"].values():
            result.pop("predictions", None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

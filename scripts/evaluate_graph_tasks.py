"""Graph-level task evaluation beyond simple next-node prediction.

Tasks evaluated on the strict random-runbook holdout (same fold as the
autoresearch harness):

1. insertion: given upstream A and downstream C, rank middle nodes X so
   that A -> X -> C. Tested only on triples fully inside held-out runbooks.
2. branch prediction: next-node accuracy split by whether the source
   instance branches (outdegree >= 2) in its runbook graph.
3. conditioned branch prediction: exclude already-connected sibling targets
   of the source instance (simulating a UI that filters existing edges).
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from runbook_rec.experiment import preprocess_corpus, _folds
from runbook_rec.hub_catalog import filter_used_packages, hub_registry
from runbook_rec.insertion import InsertionRecommender, insertion_examples
from runbook_rec.recommenders import make_recommender
from runbook_rec.studio_catalog import merge_registry

DATA = ["data/sorcery_workspace/runbook"]


def setup() -> dict[str, Any]:
    transitions, registry, stats, graphs = preprocess_corpus(DATA)
    hub_cat = filter_used_packages(hub_registry("data/hub_packages"), set(registry))
    registry = merge_registry(registry, hub_cat)
    train_rows, test_rows, _ = _folds(transitions, "random-runbook")[0]
    return {
        "transitions": transitions,
        "registry": registry,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "test_runbooks": sorted({r["runbook_path"] for r in test_rows}),
    }


def _metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "acc1": sum(r["correct_top1"] for r in rows) / n,
        "acc3": sum(r["correct_top3"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
    }


# ---------------------------------------------------------------- insertion

def eval_insertion(ctx: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Strict holdout: triples entirely within held-out runbooks."""
    all_examples = insertion_examples(ctx["transitions"])
    test_runbooks = set(ctx["test_runbooks"])
    test_examples = [e for e in all_examples if e["runbook_path"] in test_runbooks]
    train_middles = {
        row["target_type"] for row in ctx["transitions"]
        if row["runbook_path"] not in test_runbooks
    }

    model = InsertionRecommender(model_name).fit(ctx["train_rows"], ctx["registry"])
    rows = []
    for ex in test_examples:
        ranking = model.rank(ex["upstream_type"], ex["downstream_type"])
        ranked = [r["type"] for r in ranking]
        true = ex["middle_type"]
        rank = ranked.index(true) + 1 if true in ranked else 0
        rows.append({
            "true": true,
            "unseen_middle": true not in train_middles,
            "correct_top1": rank == 1,
            "correct_top3": 0 < rank <= 3,
            "rr": 1.0 / rank if rank else 0.0,
            "top1": ranked[0] if ranked else None,
        })
    out = _metrics(rows)
    unseen = [r for r in rows if r["unseen_middle"]]
    out["unseen"] = _metrics(unseen)
    out["examples"] = rows
    return out


# ---------------------------------------------------------------- branching

def _outdegrees(rows: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (row["runbook_path"], row["source_instance"])
        counts[key] = counts.get(key, 0) + 1
    return counts


def _sibling_targets(rows: list[dict[str, Any]]) -> dict[tuple[str, str], set[str]]:
    sibs: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        key = (row["runbook_path"], row["source_instance"])
        sibs.setdefault(key, set()).add(row["target_type"])
    return sibs


def eval_branching(ctx: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Next-node accuracy split into linear vs branching source instances,
    plus the conditioned variant that filters existing sibling targets."""
    model = make_recommender(model_name).fit(ctx["train_rows"], ctx["registry"])
    model.registry = ctx["registry"]

    outdeg = _outdegrees(ctx["transitions"])
    sibs = _sibling_targets(ctx["transitions"])

    rows = []
    for row in ctx["test_rows"]:
        key = (row["runbook_path"], row["source_instance"])
        branching = outdeg.get(key, 0) >= 2
        if hasattr(model, "rank_for_row"):
            ranking = model.rank_for_row(row, ctx["registry"])
        else:
            ranking = model.rank(row["source_type"], ctx["registry"])
        if not ranking:
            continue
        true = row["target_type"]

        def measure(ranked_types):
            rank = ranked_types.index(true) + 1 if true in ranked_types else 0
            return rank == 1, 0 < rank <= 3, (1.0 / rank if rank else 0.0)

        base_types = [r["type"] for r in ranking]
        b1, b3, brr = measure(base_types)

        # conditioned: drop sibling targets other than the true edge's target
        blocked = sibs.get(key, set()) - {true}
        cond_types = [t for t in base_types if t not in blocked]
        c1, c3, crr = measure(cond_types)

        rows.append({
            "true": true,
            "branching": branching,
            "correct_top1": b1, "correct_top3": b3, "rr": brr,
            "cond_top1": c1, "cond_top3": c3, "cond_rr": crr,
        })

    linear = [r for r in rows if not r["branching"]]
    branch = [r for r in rows if r["branching"]]
    result = {
        "linear": _metrics(linear),
        "branch": _metrics(branch),
        "branch_conditioned": {
            "n": len(branch),
            "acc1": sum(r["cond_top1"] for r in branch) / max(len(branch), 1),
            "acc3": sum(r["cond_top3"] for r in branch) / max(len(branch), 1),
            "mrr": sum(r["cond_rr"] for r in branch) / max(len(branch), 1),
        },
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="trash/graph_tasks_report.json")
    args = parser.parse_args()

    t0 = time.time()
    ctx = setup()
    print(f"setup done ({time.time()-t0:.0f}s): {len(ctx['test_rows'])} test edges, "
          f"{len(ctx['test_runbooks'])} held-out runbooks")

    report: dict[str, Any] = {}
    for task, fn in [("insertion", eval_insertion), ("branching", eval_branching)]:
        report[task] = {}
        for model_name in ["type_markov", "semantic_transfer"]:
            t1 = time.time()
            result = fn(ctx, model_name)
            examples = result.pop("examples", None)
            report[task][model_name] = result
            summary = json.dumps(result, indent=None)[:400]
            print(f"{task}/{model_name}: {summary}  ({time.time()-t1:.0f}s)")
            if examples is not None and task == "insertion" and model_name == "semantic_transfer":
                report.setdefault("insertion_examples", examples)

    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

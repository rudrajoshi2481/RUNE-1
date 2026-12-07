"""Fast in-process evaluation harness for autoresearch iterations.

Builds the corpus + used-packs catalog + random-runbook fold once, then
evaluates semantic_transfer configurations in a few seconds each. Validated
to reproduce the official run_experiments baseline metrics exactly.
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import time
from collections import Counter
from typing import Any

from runbook_rec.code_features import augment_registry_with_code, collect_script_code
from runbook_rec.experiment import preprocess_corpus, _folds
from runbook_rec.runbook import load_corpus
from runbook_rec.hub_catalog import filter_used_packages, hub_registry
from runbook_rec.recommenders import SemanticTransferRecommender
from runbook_rec.studio_catalog import merge_registry

_CACHE: dict[str, Any] = {}


def setup() -> dict[str, Any]:
    if _CACHE:
        return _CACHE
    transitions, registry, stats, graphs = preprocess_corpus(["data/sorcery_workspace/runbook"])
    hub_cat = filter_used_packages(hub_registry("data/hub_packages"), set(registry))
    registry = merge_registry(registry, hub_cat)
    train_rows, test_rows, _ = _folds(transitions, "random-runbook")[0]
    train_targets = {r["target_type"] for r in train_rows}
    docs = load_corpus(["data/sorcery_workspace/runbook"])
    _CACHE.update({
        "transitions": transitions,
        "registry": registry,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "train_targets": train_targets,
        "script_code": collect_script_code(docs),
    })
    return _CACHE


def evaluate(config: dict[str, Any] | None = None, *, verbose: bool = False) -> dict[str, float]:
    ctx = setup()
    config = dict(config or {})
    registry = ctx["registry"]
    if config.pop("CODE_AUGMENT", False):
        registry = augment_registry_with_code(registry, ctx["script_code"])
    model = SemanticTransferRecommender()
    for key, value in config.items():
        setattr(model, key, value)
    model.fit(ctx["train_rows"], registry)
    model.registry = registry

    rows = []
    for row in ctx["test_rows"]:
        if hasattr(model, "rank_for_row"):
            ranking = model.rank_for_row(row, registry)
        else:
            ranking = model.rank(row["source_type"], registry)
        if not ranking:
            continue
        top_types = [r["type"] for r in ranking]
        true = row["target_type"]
        rank = top_types.index(true) + 1 if true in top_types else 0
        rows.append({
            "true": true,
            "correct_top1": rank == 1,
            "correct_top3": 0 < rank <= 3,
            "rr": 1.0 / rank if rank else 0.0,
        })
    n = max(len(rows), 1)
    metrics = {
        "acc1": sum(r["correct_top1"] for r in rows) / n,
        "acc3": sum(r["correct_top3"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
    }
    unseen = [r for r in rows if r["true"] not in ctx["train_targets"]]
    nu = max(len(unseen), 1)
    metrics["unseen_acc1"] = sum(r["correct_top1"] for r in unseen) / nu
    metrics["unseen_acc3"] = sum(r["correct_top3"] for r in unseen) / nu
    metrics["n"] = len(rows)
    if verbose:
        print(f"acc1={metrics['acc1']:.3f} acc3={metrics['acc3']:.3f} mrr={metrics['mrr']:.3f} "
              f"| unseen acc1={metrics['unseen_acc1']:.3f} acc3={metrics['unseen_acc3']:.3f}")
    return metrics


if __name__ == "__main__":
    print("baseline validation run (expect acc1=0.494 acc3=0.734 mrr=0.645):")
    t0 = time.time()
    evaluate(verbose=True)
    print(f"took {time.time()-t0:.1f}s (first run includes embedding build)")

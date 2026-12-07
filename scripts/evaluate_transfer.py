"""Cross-corpus transfer validation: train on generated corpus, test on real.

This is the deployment-critical experiment. All previous numbers mixed
corpora or tested within-corpus. Here the model NEVER sees a real runbook
in training — accuracy on the real holdout measures whether generated
pipeline knowledge transfers to real user behavior.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")

from runbook_rec.experiment import preprocess_corpus
from runbook_rec.hub_catalog import filter_used_packages, hub_registry
from runbook_rec.studio_catalog import merge_registry
from runbook_rec.recommenders import make_recommender

GEN = ["data/share_runbooks/share_data_runbook"]
REAL = ["data/sorcery_workspace/runbook"]

gen_t, gen_reg, gen_stats, _ = preprocess_corpus(GEN)
real_t, real_reg, real_stats, _ = preprocess_corpus(REAL)

# catalog: union of both corpora's used packs (realistic deployment)
hub_cat = filter_used_packages(hub_registry("data/hub_packages"), set(gen_reg) | set(real_reg))
registry = merge_registry(merge_registry(gen_reg, real_reg), hub_cat)

print(f"train: {gen_stats['operation_transitions']} generated transitions "
      f"({gen_stats['runbooks']} runbooks)")
print(f"test:  {len(real_t)} real transitions ({real_stats['runbooks']} runbooks) — NEVER seen in training")

results = {}
for model_name in ["type_markov", "graph_neural", "semantic_transfer"]:
    model = make_recommender(model_name).fit(gen_t, registry)
    model.registry = registry
    rows = []
    train_targets = {r["target_type"] for r in gen_t}
    for row in real_t:
        if hasattr(model, "rank_for_row"):
            ranking = model.rank_for_row(row, registry)
        else:
            ranking = model.rank(row["source_type"], registry)
        if not ranking:
            continue
        types = [r["type"] for r in ranking]
        true = row["target_type"]
        rank = types.index(true) + 1 if true in types else 0
        rows.append({
            "correct_top1": rank == 1,
            "correct_top3": 0 < rank <= 3,
            "rr": 1.0 / rank if rank else 0.0,
            "unseen": true not in train_targets,
        })
    n = max(len(rows), 1)
    unseen = [r for r in rows if r["unseen"]]
    nu = max(len(unseen), 1)
    results[model_name] = {
        "acc1": sum(r["correct_top1"] for r in rows) / n,
        "acc3": sum(r["correct_top3"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
        "unseen_acc1": sum(r["correct_top1"] for r in unseen) / nu,
        "unseen_acc3": sum(r["correct_top3"] for r in unseen) / nu,
        "n": len(rows), "n_unseen": len(unseen),
    }
    r = results[model_name]
    print(f"{model_name:20s} acc1={r['acc1']:.3f} acc3={r['acc3']:.3f} mrr={r['mrr']:.3f} | "
          f"unseen acc1={r['unseen_acc1']:.3f} acc3={r['unseen_acc3']:.3f}")

# comparison anchors
print("\nanchors: train+test on real-only (from earlier): semantic_transfer acc1=0.506 acc3=0.734")
print("         combined-corpus holdout: semantic_transfer 0.688/0.905, graph_neural 0.710/0.899")
Path("trash/transfer_validation.json").write_text(json.dumps(results, indent=2))
print("\nwrote trash/transfer_validation.json")

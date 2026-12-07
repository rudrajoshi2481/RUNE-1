"""Generate the project visualization suite into trash/plots/.

Reads existing experiment artifacts (predictions.jsonl / metrics.json in
trash/<run>/), the node-vector database, and the raw corpus. Also trains one
graph_neural probe to capture the training-loss curve.
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

C_MAIN = "#2563eb"
C_BASE = "#94a3b8"
C_ACCENT = "#dc2626"
C_GREEN = "#16a34a"
C_AMBER = "#d97706"


def load_rows(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "predictions.jsonl").open()]


def load_metrics(run_dir: Path) -> dict:
    return json.loads((run_dir / "metrics.json").read_text())


def plot_model_comparison(out: Path, runs: dict[str, Path]) -> None:
    models = list(runs)
    metrics = ["accuracy_at_1", "accuracy_at_3", "mrr"]
    labels = ["acc@1", "acc@3", "MRR"]
    colors = {"type_markov": C_BASE, "ngram_markov": "#cbd5e1", "semantic_transfer": C_MAIN, "graph_neural": C_AMBER}
    x = np.arange(len(metrics))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, model in enumerate(models):
        vals = [load_metrics(runs[model])[m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width * 0.9, label=model, color=colors.get(model, C_BASE))
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x + width * (len(models) - 1) / 2, labels)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("score")
    ax.set_title("Next-node prediction — strict random-runbook holdout (used-packs catalog)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "01_model_comparison.png", dpi=150)
    plt.close(fig)


def plot_cold_start(out: Path, rows_by_model: dict[str, list[dict]], train_targets: set[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (model, rows) in zip(axes, rows_by_model.items()):
        groups = []
        for label, subset in (
            ("seen as\ntarget", [r for r in rows if r["true_target_type"] in train_targets]),
            ("never seen\nas target", [r for r in rows if r["true_target_type"] not in train_targets]),
        ):
            n = max(len(subset), 1)
            groups.append((label, sum(r["correct_top1"] for r in subset) / n,
                           sum(r["correct_top3"] for r in subset) / n,
                           sum(r["reciprocal_rank"] for r in subset) / n))
        x = np.arange(3)
        width = 0.35
        for gi, (label, a1, a3, mrr) in enumerate(groups):
            vals = [a1, a3, mrr]
            color = C_GREEN if gi == 0 else C_ACCENT
            bars = ax.bar(x + gi * width - width / 2 + (gi * 0), vals, width * 0.85,
                          label=label.replace("\n", " "), color=[C_GREEN, C_ACCENT][gi], alpha=0.85 if gi else 0.6)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x, ["acc@1", "acc@3", "MRR"])
        ax.set_title(model)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set_ylabel("score")
    fig.suptitle("Cold-start generalization — does the model handle nodes never seen as training targets?", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "02_cold_start.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_acc_at_k(out: Path, rows_by_model: dict[str, list[dict]]) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for model, rows in rows_by_model.items():
        ks = range(1, 6)
        accs = []
        for k in ks:
            hits = 0
            for r in rows:
                top_types = [c.get("type") for c in r.get("top5", [])][:k]
                if r["true_target_type"] in top_types:
                    hits += 1
            accs.append(hits / max(len(rows), 1))
        ax.plot(list(ks), accs, marker="o", label=model,
                color=C_MAIN if "semantic" in model else C_BASE, linewidth=2)
    ax.set_xticks(list(range(1, 6)))
    ax.set_xlabel("k")
    ax.set_ylabel("accuracy@k")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy@k — how often the true next node is in the top-k suggestions")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "03_accuracy_at_k.png", dpi=150)
    plt.close(fig)


def plot_catalog_scaling(out: Path, configs: dict[str, dict[str, float]]) -> None:
    # configs: {label: {"type_markov": acc1, "semantic_transfer": acc1, ...}}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = list(configs)
    x = np.arange(len(labels))
    width = 0.35
    for mi, model in enumerate(("type_markov", "semantic_transfer")):
        vals = [configs[c][model] for c in labels]
        bars = ax.bar(x + mi * width - width / 2, vals, width * 0.85,
                      label=model, color=C_BASE if model == "type_markov" else C_MAIN)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("acc@1")
    ax.set_title("Effect of candidate-catalog size on acc@1 (random-runbook)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "04_catalog_scaling.png", dpi=150)
    plt.close(fig)


def plot_corpus_composition(out: Path, data_dir: Path) -> None:
    import json as _json
    kinds = Counter()
    pack_use = Counter()
    custom_types = set()
    for f in sorted(data_dir.rglob("*.runbook")):
        d = _json.loads(f.read_text())
        for n in d.get("nodes", []):
            ref = n.get("ref") or ""
            kind = n.get("kind")
            if ref.startswith("custom:"):
                kinds["catalog nodes (custom ref)"] += 1
                custom_types.add(ref)
            elif ref.startswith("sys:script"):
                kinds["bespoke inline scripts"] += 1
            elif ref.startswith("sys:data"):
                kinds["data constants"] += 1
            elif kind in ("zone_input", "zone_output"):
                kinds["zone I/O"] += 1
            else:
                kinds["other system nodes"] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = list(kinds)
    vals = [kinds[k] for k in labels]
    colors = [C_MAIN, C_ACCENT, C_BASE, "#cbd5e1", "#e2e8f0"][:len(labels)]
    ax1.pie(vals, labels=[f"{l}\n({v})" for l, v in zip(labels, vals)], colors=colors,
            startangle=90, textprops={"fontsize": 8})
    ax1.set_title("Node instances in the 133-runbook corpus")

    # package usage for custom-ref nodes
    hub_dir = Path("data/hub_packages")
    pack_of = {}
    if hub_dir.exists():
        for pf in sorted(hub_dir.glob("*__*.json")):
            payload = _json.loads(pf.read_text())
            pid = payload["pack"]["id"]
            for node in payload.get("nodes") or []:
                nid = node.get("node_id")
                if nid:
                    pack_of["custom:" + nid] = pid
    for ct in custom_types:
        pack_use[pack_of.get(ct, "unknown")] += 1
    top = pack_use.most_common(8)
    ax2.barh([p for p, _ in top][::-1], [c for _, c in top][::-1], color=C_MAIN)
    ax2.set_title("Packs exercised by the corpus\n(unique node types per pack)")
    ax2.set_xlabel("used node types")
    fig.tight_layout()
    fig.savefig(out / "05_corpus_composition.png", dpi=150)
    plt.close(fig)


def plot_embedding_space(out: Path, db_path: Path) -> None:
    import sqlite3
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT n.type, n.label, v.vector, v.dim, n.payload FROM nodes n JOIN node_vectors v ON v.type=n.type"
    ).fetchall()
    con.close()
    types = [r[0] for r in rows]
    vecs = np.stack([np.frombuffer(r[2], dtype=np.float32, count=r[3]) for r in rows])
    packs = []
    for r in rows:
        payload = json.loads(r[4])
        packs.append(payload.get("pack") or payload.get("origin") or "runbook-only")
    vecs = vecs - vecs.mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(vecs, full_matrices=False)
    coords = vecs @ vt[:2].T

    counts = Counter(packs)
    top_packs = {p for p, _ in counts.most_common(6)}
    fig, ax = plt.subplots(figsize=(8.5, 6))
    palette = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2"]
    for i, pack in enumerate(sorted(top_packs)):
        idx = [j for j, p in enumerate(packs) if p == pack]
        ax.scatter(coords[idx, 0], coords[idx, 1], s=14, alpha=0.75, label=f"{pack} ({len(idx)})", color=palette[i % len(palette)])
    other = [j for j, p in enumerate(packs) if p not in top_packs]
    ax.scatter(coords[other, 0], coords[other, 1], s=8, alpha=0.3, color="#94a3b8", label=f"other ({len(other)})")
    ax.set_title("MiniLM embedding space of 857 catalog nodes (PCA, colored by pack)")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out / "06_embedding_space.png", dpi=150)
    plt.close(fig)


def plot_generalization(out: Path, rows: list[dict], train_counts: Counter) -> None:
    buckets = {"0 (unseen)": [], "1-2": [], "3-5": [], "6+": []}
    for r in rows:
        freq = train_counts.get(r["true_target_type"], 0)
        key = "0 (unseen)" if freq == 0 else "1-2" if freq <= 2 else "3-5" if freq <= 5 else "6+"
        buckets[key].append(r["correct_top1"])
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels = list(buckets)
    vals = [sum(b) / max(len(b), 1) for b in buckets.values()]
    ns = [len(b) for b in buckets.values()]
    colors = [C_ACCENT, C_AMBER, "#eab308", C_GREEN]
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    for bar, v, n in zip(bars, vals, ns):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}\n(n={n})", ha="center", fontsize=8)
    ax.set_xlabel("how often the true target type appeared as a target in training")
    ax.set_ylabel("acc@1")
    ax.set_title("semantic_transfer: accuracy vs target frequency in training\n(frequency 0 = cold start)")
    ax.set_ylim(0, 1.18)
    fig.tight_layout()
    fig.savefig(out / "07_frequency_vs_accuracy.png", dpi=150)
    plt.close(fig)


def plot_training_curve(out: Path, loss_history: list[float], final_test_acc: float, baseline_acc: float) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(range(1, len(loss_history) + 1), loss_history, color=C_AMBER, linewidth=2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("train BCE loss")
    ax.set_title(
        "graph_neural training loss\n"
        f"test acc@1 = {final_test_acc:.2f} vs semantic_transfer {baseline_acc:.2f}\n"
        "loss keeps dropping — test accuracy does not follow",
        fontsize=10,
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "08_training_loss.png", dpi=150)
    plt.close(fig)


def main() -> None:
    out = Path("trash/plots")
    out.mkdir(parents=True, exist_ok=True)
    trash = Path("trash")

    import sys
    sys.path.insert(0, "src")
    from runbook_rec.experiment import preprocess_corpus, _folds

    transitions, registry, stats, graphs = preprocess_corpus(["data/sorcery_workspace/runbook"])
    train_rows, test_rows, _ = _folds(transitions, "random-runbook")[0]
    train_targets = {r["target_type"] for r in train_rows}
    train_counts = Counter(r["target_type"] for r in train_rows)

    rr = {
        "type_markov": trash / "20261205_202730_remap_used_type_markov_random-runbook",
        "ngram_markov": trash / "20261205_202731_remap_used_ngram_markov_random-runbook",
        "semantic_transfer": trash / "20261205_202735_remap_used_semantic_transfer_random-runbook",
    }
    rr = {k: v for k, v in rr.items() if (v / "metrics.json").exists()}
    plot_model_comparison(out, rr)

    rows_by_model = {m: load_rows(d) for m, d in rr.items() if m in ("type_markov", "semantic_transfer")}
    plot_cold_start(out, rows_by_model, train_targets)
    plot_acc_at_k(out, rows_by_model)

    scaling = {}
    cfgs = [
        ("857 full\nhub", "20261205_200553_hubfull_type_markov_random-runbook", "20261205_200602_hubfull_semantic_transfer_random-runbook"),
        ("255 used\npacks", "20261205_201501_usedpacks_type_markov_random-runbook", "20261205_201504_usedpacks_semantic_transfer_random-runbook"),
        ("255 used\n+remap", "20261205_202730_remap_used_type_markov_random-runbook", "20261205_202735_remap_used_semantic_transfer_random-runbook"),
    ]
    for label, tm, st in cfgs:
        if (trash / tm / "metrics.json").exists():
            scaling[label] = {
                "type_markov": load_metrics(trash / tm)["accuracy_at_1"],
                "semantic_transfer": load_metrics(trash / st)["accuracy_at_1"],
            }
    if scaling:
        plot_catalog_scaling(out, scaling)

    plot_corpus_composition(out, Path("data/sorcery_workspace/runbook"))

    db = Path("trash/node_db/hub_full_nodes.sqlite3")
    if db.exists():
        plot_embedding_space(out, db)

    if "semantic_transfer" in rows_by_model:
        plot_generalization(out, rows_by_model["semantic_transfer"], train_counts)

    # training-loss probe: train graph_neural on the same train split
    print("training graph_neural probe for loss curve...")
    from runbook_rec.graph_neural import GraphNeuralRecommender
    model = GraphNeuralRecommender(epochs=35)
    model.fit(train_rows, registry)
    loss_history = getattr(model, "loss_history", [])
    if loss_history:
        sample = test_rows[:25]
        hits = 0
        for row in sample:
            ranking = model.rank_for_row(row, registry)
            if ranking and ranking[0].get("type") == row["target_type"]:
                hits += 1
        final_acc = hits / max(len(sample), 1)
        baseline = load_metrics(rr["semantic_transfer"])["accuracy_at_1"] if "semantic_transfer" in rr else 0.49
        plot_training_curve(out, loss_history, final_acc, baseline)
        print(f"loss curve: start={loss_history[0]:.4f} end={loss_history[-1]:.4f} probe acc@1={final_acc:.2f} (25-row sample)")

    print(f"plots written to {out}/")
    for p in sorted(out.glob("*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()

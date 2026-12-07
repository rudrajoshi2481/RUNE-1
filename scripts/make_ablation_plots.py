"""Comprehensive ablation study plots — all measured results from the project."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("trash/plots/ablations")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.facecolor": "white", "font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

C = {"neural": "#d62728", "semantic": "#1f77b4", "counting": "#ff7f0e", "trivial": "#999999", "hybrid": "#9467bd"}

# ---- 1. DATA SCALING: the neural crossover (measured this session) ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
scales = [391, 2955, 3346]
data = {
    "graph_neural":   ([0.342, 0.645, 0.710], C["neural"], "graph_neural (trained GNN)"),
    "neural_pair":    ([0.139, 0.547, 0.527], "#ff9896", "neural_pair (trained MLP)"),
    "semantic_transfer":([0.506, 0.671, 0.688], C["semantic"], "semantic_transfer"),
    "type_markov":    ([0.405, 0.671, 0.682], C["counting"], "type_markov (counting)"),
    "logistic_pair":  ([0.329, 0.218, 0.329], "#c49c94", "logistic_pair"),
}
ax = axes[0]
for key, (vals, col, lab) in data.items():
    ax.plot(scales, vals, "o-", color=col, label=lab, linewidth=2.5 if key in ("graph_neural", "semantic_transfer") else 1.2)
ax.axvspan(2500, 3400, alpha=0.08, color="red")
ax.annotate("crossover zone", xy=(2955, 0.66), xytext=(1500, 0.75), arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9)
ax.set_xlabel("training transitions"); ax.set_ylabel("acc@1 (strict runbook holdout)")
ax.set_title("A. Neural crossover: same models, only data volume changes", fontweight="bold")
ax.legend(fontsize=8, loc="lower right"); ax.set_xscale("log")

# acc@3 panel
ax = axes[1]
d3 = {"graph_neural": [0.456, 0.850, 0.899], "semantic_transfer": [0.734, 0.876, 0.908], "type_markov": [0.595, 0.874, 0.920]}
for key, vals in d3.items():
    ax.plot(scales, vals, "s--", label=key, linewidth=2)
ax.set_xlabel("training transitions"); ax.set_ylabel("acc@3")
ax.set_title("B. Same curves at acc@3 — counting stays strong", fontweight="bold")
ax.legend(fontsize=8); ax.set_xscale("log")
plt.tight_layout(); plt.savefig(OUT / "01_data_scaling_crossover.png", dpi=130); plt.close()

# ---- 2. WEIGHT ABLATION: autoresearch 30 experiments ----
rows = [l.split("\t") for l in Path("trash/autoresearch/results.tsv").read_text().strip().split("\n")[1:] if len(l.split("\t")) >= 6]
names = [r[0].replace("e", "").split("-")[0] for r in rows]
labels = [r[0] for r in rows]
acc1 = [float(r[1]) for r in rows]; acc3 = [float(r[2]) for r in rows]
u1 = [float(r[4]) for r in rows]
order = np.argsort(acc1)
fig, ax = plt.subplots(figsize=(11, 7))
y = np.arange(len(rows))
colors = ["#2ca02c" if "KEEP" in r[6] else "#d62728" if float(r[1]) < 0.45 else "#1f77b4" for r in rows]
ax.barh(y, [acc1[i] for i in order], color=[colors[i] for i in order], alpha=0.85)
ax.set_yticks(y); ax.set_yticklabels([labels[i] for i in order], fontsize=7.5)
ax.axvline(0.494, color="black", linestyle="--", linewidth=1, label="baseline e00 (0.494)")
ax.set_xlabel("acc@1 strict random-runbook holdout")
ax.set_title("C. Weight/config ablation — 30 controlled experiments (green=kept, red=hurt)", fontweight="bold")
ax.legend()
plt.tight_layout(); plt.savefig(OUT / "02_weight_ablation.png", dpi=130); plt.close()

# ---- 3. TERM ABLATION: what each scoring term contributes ----
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
terms = ["full\nmodel", "no direct\nsimilarity", "no transfer\ninheritance", "no exact\nhistory", "sharpen\nx2", "popularity\nprior", "exact-dtype\nbonus"]
a1 = [0.494, 0.367, 0.494, None, 0.481, 0.481, 0.418]
cs = [0.250, 0.000, 0.250, None, 0.225, 0.225, 0.100]
ax = axes[0]
xs = np.arange(len(terms))
ax.bar(xs - 0.2, [v if v is not None else 0 for v in a1], 0.4, label="overall acc@1", color="#1f77b4")
ax.bar(xs + 0.2, [v if v is not None else 0 for v in cs], 0.4, label="cold-start acc@1", color="#d62728")
ax.set_xticks(xs); ax.set_xticklabels(terms, fontsize=8)
ax.set_ylabel("acc@1"); ax.legend()
ax.set_title("D. Term ablation — direct similarity IS the cold-start engine", fontweight="bold")
for i, v in enumerate(cs):
    if v == 0:
        ax.annotate("COLLAPSE", xy=(i + 0.2, 0.01), ha="center", fontsize=7, color="red", fontweight="bold")

# insertion composition ablation
ax = axes[1]
comp = ["default\nproduct", "backward\nheavy", "sum not\nproduct", "backward\nonly"]
tm = [0.692, 0.346, 0.635, 0.385]
st = [0.462, 0.327, 0.462, 0.346]
xs = np.arange(len(comp))
ax.bar(xs - 0.2, tm, 0.4, label="type_markov", color="#ff7f0e")
ax.bar(xs + 0.2, st, 0.4, label="semantic_transfer", color="#1f77b4")
ax.set_xticks(xs); ax.set_xticklabels(comp, fontsize=8)
ax.set_ylabel("insertion acc@1"); ax.legend()
ax.set_title("E. Insertion composition ablation — semantic hurts bridging", fontweight="bold")
plt.tight_layout(); plt.savefig(OUT / "03_term_ablation.png", dpi=130); plt.close()

# ---- 4. TASK CAPABILITY MATRIX ----
fig, ax = plt.subplots(figsize=(10, 5.2))
tasks = ["next-node\nacc@1", "next-node\nacc@3", "branch\nacc@3*", "insertion\nacc@3", "cold-start\nacc@3", "port pair\n(oracle)"]
models_m = {
    "semantic_transfer": [0.688, 0.905, 0.77, 0.67, 0.53, 0.886],
    "type_markov":       [0.682, 0.920, 0.54, 0.90, 0.28, None],
    "graph_neural":      [0.710, 0.899, None, None, 0.00, None],
}
mat = []
mlabels = []
for m, vals in models_m.items():
    mat.append([v if v is not None else np.nan for v in vals]); mlabels.append(m)
mat = np.array(mat, dtype=float)
im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(tasks))); ax.set_xticklabels(tasks, fontsize=9)
ax.set_yticks(range(len(mlabels))); ax.set_yticklabels(mlabels)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=9,
                color="gray" if np.isnan(v) else "black", fontweight="bold")
ax.set_title("F. Task-capability matrix — different models win different tasks\n(*branch acc@3 is sibling-filtered; port accuracy from real-corpus eval)", fontweight="bold")
plt.colorbar(im, ax=ax, label="accuracy")
plt.tight_layout(); plt.savefig(OUT / "04_task_matrix.png", dpi=130); plt.close()

# ---- 5. PORT/EDGE STRATIFICATION ----
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
ax = axes[0]
cats = ["pair exact\n(oracle)", "source side\nexact", "target side\nexact", "dtype\ncorrect src", "dtype\ncorrect dst"]
vals = [0.886, 0.886, 0.899, 0.949, 0.962]
ax.bar(cats, vals, color="#2ca02c", alpha=0.8)
ax.set_ylim(0.7, 1.0); ax.set_ylabel("accuracy")
ax.set_title("G. Port prediction detail — dtype right even when exact port wrong", fontweight="bold")
for i, v in enumerate(vals):
    ax.text(i, v + 0.005, f"{v:.2f}", ha="center", fontsize=9)

ax = axes[1]
cats2 = ["seen type-pairs\n(memorized)", "never-seen pairs\n(pure heuristic)", "end-to-end edge\n(node+ports)"]
vals2 = [0.973, 0.810, 0.481]
bars = ax.bar(cats2, vals2, color=["#1f77b4", "#17becf", "#d62728"], alpha=0.85)
ax.set_ylabel("accuracy")
ax.set_title("H. Memorization vs generalization + end-to-end reality", fontweight="bold")
for i, v in enumerate(vals2):
    ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "05_port_stratification.png", dpi=130); plt.close()

# ---- 6. COLD-START FINAL MATRIX ----
fig, ax = plt.subplots(figsize=(9, 4.8))
models = ["popularity", "neural_pair", "logistic_pair", "graph_neural", "type_markov", "semantic_transfer"]
cs1 = [0.000, 0.000, 0.000, 0.000, 0.075, 0.275]
cs3 = [0.000, 0.025, 0.000, 0.000, 0.275, 0.525]
xs = np.arange(len(models))
ax.bar(xs - 0.2, cs1, 0.4, label="cold-start acc@1", color="#d62728")
ax.bar(xs + 0.2, cs3, 0.4, label="cold-start acc@3", color="#ff9896")
ax.set_xticks(xs); ax.set_xticklabels(models, fontsize=9)
ax.set_ylabel("accuracy on never-seen-in-training targets")
ax.set_title("I. Cold-start is architecturally impossible for trained neural models", fontweight="bold")
ax.legend()
plt.tight_layout(); plt.savefig(OUT / "06_cold_start_matrix.png", dpi=130); plt.close()

print("wrote:")
for p in sorted(OUT.glob("*.png")):
    print(" ", p)

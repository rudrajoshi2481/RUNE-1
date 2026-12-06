"""Run a batch of autoresearch configs in one process and log to tsv."""
import json, sys, time
from pathlib import Path
from autoresearch_eval import evaluate

def run_batch(experiments, results_path="trash/autoresearch/results.tsv"):
    path = Path(results_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("exp\tacc1\tacc3\tmrr\tunseen_acc1\tunseen_acc3\tstatus\tdescription\n")
    lines = []
    for name, config, desc in experiments:
        t0 = time.time()
        m = evaluate(config)
        dt = time.time() - t0
        line = (f"{name}\t{m['acc1']:.3f}\t{m['acc3']:.3f}\t{m['mrr']:.3f}"
                f"\t{m['unseen_acc1']:.3f}\t{m['unseen_acc3']:.3f}\t?\t{desc}")
        print(f"{line}  ({dt:.1f}s)")
        lines.append(line)
    with path.open("a") as f:
        for line in lines:
            f.write(line + "\n")

if __name__ == "__main__":
    experiments = json.loads(sys.stdin.read())
    run_batch([ (e["name"], e["config"], e["desc"]) for e in experiments ])

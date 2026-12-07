"""Build the production model bundle: fit once here, ship the artifact.

Usage:
    .venv/bin/python src/export_model_bundle.py --dataset data/rune1 --out dist/model_bundle

The output directory is the complete serving input — production boots with
RUNBOOK_MODEL_BUNDLE=<dir> and never fits, embeds, or needs torch. Rebuild
the bundle whenever training data or model code changes; the manifest's
checksums and format version make stale or corrupt artifacts fail loudly
at boot rather than serve wrong rankings.
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runbook_rec.insertion import InsertionRecommender
from runbook_rec.model_bundle import save_bundle
from runbook_rec.recommenders import SemanticTransferRecommender

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "data" / "rune1"),
                        help="standardized dataset dir (catalog.jsonl + transitions.jsonl)")
    parser.add_argument("--out", default=str(ROOT / "dist" / "model_bundle"),
                        help="output bundle directory")
    args = parser.parse_args()

    override_vars = [k for k in os.environ if k.startswith("RUNBOOK_W_") or k.startswith("RUNBOOK_SIM")]
    if override_vars:
        print(f"WARNING: experimental weight overrides active {override_vars} — "
              "they affect fit and must match at serving time", file=sys.stderr)

    dataset = Path(args.dataset)
    registry: dict[str, dict] = {}
    with (dataset / "catalog.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            entry = json.loads(line)
            node_type = entry.pop("type", None)
            if node_type:
                registry[node_type] = entry
    transitions = []
    with (dataset / "transitions.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            transitions.append(json.loads(line))

    source_meta: dict = {"dataset": str(dataset), "transitions": len(transitions)}
    dataset_manifest = dataset / "manifest.json"
    if dataset_manifest.exists():
        source_meta["dataset_manifest"] = json.loads(dataset_manifest.read_text(encoding="utf-8"))

    t0 = time.time()
    base = SemanticTransferRecommender().fit(transitions, registry)
    insertion = InsertionRecommender("type_markov").fit(transitions, registry)
    fit_s = time.time() - t0

    manifest = save_bundle(args.out, base, insertion, registry, source_meta=source_meta)
    size_mb = sum(f.stat().st_size for f in Path(args.out).iterdir() if f.is_file()) / 1e6
    print(json.dumps({
        "out": args.out,
        "catalog_nodes": manifest["catalog_nodes"],
        "total_transitions": manifest["total_transitions"],
        "has_embeddings": manifest["has_embeddings"],
        "fit_seconds": round(fit_s, 1),
        "bundle_mb": round(size_mb, 2),
    }, indent=2))


if __name__ == "__main__":
    main()

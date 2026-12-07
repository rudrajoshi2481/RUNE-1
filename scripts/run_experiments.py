#!/usr/bin/env python3
"""Run recommender baselines and write one artifact folder per run."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import argparse
from pathlib import Path

from runbook_rec.experiment import preprocess_corpus, run_experiment
from runbook_rec.hub_catalog import filter_used_packages, hub_registry, load_hub_packages
from runbook_rec.runbook import corpus_stats, load_corpus
from runbook_rec.script_map import apply_type_mapping, build_script_catalog_mapping
from runbook_rec.recommenders import MODEL_NAMES
from runbook_rec.studio_catalog import load_studio_registry, merge_registry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=["data"], help="runbook files or directories")
    parser.add_argument("--trash", default="trash", help="directory for experiment outputs")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument(
        "--split",
        default="loo-edge",
        choices=["loo-edge", "loo-type-pair", "holdout-runbook", "random-edge", "random-runbook"],
    )
    parser.add_argument("--include-constants", action="store_true", help="include sys:data:* literal nodes")
    parser.add_argument("--studio-db", default=None, help="optional Studio user db.sqlite with installed custom-node catalog")
    parser.add_argument("--hub-packages", default=None, help="optional directory of downloaded hub pack dumps (see download_hub_catalog.py)")
    parser.add_argument("--used-packages-only", action="store_true", help="restrict hub catalog to packs exercised by the runbook corpus")
    parser.add_argument("--remap-scripts", action="store_true", help="map inline script copies back to their hub catalog node identities")
    parser.add_argument("--run-tag", default=None, help="optional suffix shared by this batch")
    args = parser.parse_args()

    transitions, registry, stats, graphs = preprocess_corpus(args.data, include_constants=args.include_constants)
    if not transitions:
        raise SystemExit("no operation transitions extracted; check input data or --include-constants")
    if args.remap_scripts and args.hub_packages:
        docs = load_corpus(args.data)
        mapping = build_script_catalog_mapping(docs, load_hub_packages(args.hub_packages))
        if mapping:
            transitions, registry, graphs = apply_type_mapping(transitions, registry, graphs, mapping)
            stats = corpus_stats(docs, transitions, registry)
            print(f"remapped {len(mapping)} inline-script types onto hub catalog identities")

    catalog_nodes = 0
    if args.studio_db or args.hub_packages:
        catalog: dict = {}
        if args.studio_db:
            catalog = merge_registry(catalog, load_studio_registry(args.studio_db))
        if args.hub_packages:
            hub_cat = hub_registry(args.hub_packages)
            if args.used_packages_only:
                hub_cat = filter_used_packages(hub_cat, set(registry))
            catalog = merge_registry(catalog, hub_cat)
        catalog_nodes = len(catalog)
        registry = merge_registry(registry, catalog)
        stats = dict(stats)
        stats["runbook_observed_nodes"] = stats["registry_nodes"]
        stats["registry_nodes"] = len(registry)
        stats["studio_catalog_nodes"] = catalog_nodes

    print(
        "corpus: "
        f"{stats['runbooks']} runbooks, {stats['registry_nodes']} registry nodes, "
        f"{stats['operation_transitions']} transitions, {stats['unique_type_pairs']} unique type pairs"
    )
    rows = []
    for model_name in args.models:
        run_dir, metrics = run_experiment(
            model_name,
            transitions,
            registry,
            stats,
            graphs,
            trash_dir=args.trash,
            split=args.split,
            include_constants=args.include_constants,
            run_tag=args.run_tag,
        )
        rows.append((run_dir, metrics))
        print(
            f"{model_name:14s} acc@1={metrics['accuracy_at_1']:.3f} "
            f"acc@3={metrics['accuracy_at_3']:.3f} mrr={metrics['mrr']:.3f} "
            f"port_acc={metrics['port_accuracy_given_correct_top1']:.3f} -> {run_dir}"
        )
    print(f"summary: {Path(args.trash) / 'results.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

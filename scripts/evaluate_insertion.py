#!/usr/bin/env python3
"""Evaluate node-insertion recommendation on a runbook corpus."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import argparse

from runbook_rec.experiment import preprocess_corpus
from runbook_rec.insertion import insertion_examples, write_insertion_run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=["generated/rdkit_validated"])
    parser.add_argument("--trash", default="trash")
    parser.add_argument("--models", nargs="+", default=["type_markov", "logistic_pair"])
    parser.add_argument("--split", choices=["edge", "runbook", "template"], default="edge")
    args = parser.parse_args()

    transitions, registry, stats, _graphs = preprocess_corpus(args.data)
    examples = insertion_examples(transitions)
    print(
        f"corpus: {stats['runbooks']} runbooks, {stats['registry_nodes']} registry nodes, "
        f"{stats['operation_transitions']} transitions, {len(examples)} insertion examples"
    )
    for model in args.models:
        run_dir, metrics = write_insertion_run(transitions, registry, model_name=model, trash_dir=args.trash, split=args.split)
        print(
            f"{model:14s} insert_acc@1={metrics['accuracy_at_1']:.3f} "
            f"insert_acc@3={metrics['accuracy_at_3']:.3f} mrr={metrics['mrr']:.3f} -> {run_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

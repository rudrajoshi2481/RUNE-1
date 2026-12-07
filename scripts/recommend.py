#!/usr/bin/env python3
"""Train a baseline on the supplied corpus and print next-node recommendations."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import argparse
import json

from runbook_rec.experiment import preprocess_corpus
from runbook_rec.recommenders import MODEL_NAMES, make_recommender


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=["data"], help="runbook files or directories")
    parser.add_argument("--source", required=True, help="semantic node type, label substring, or registry type prefix")
    parser.add_argument("--model", default="type_markov", choices=MODEL_NAMES)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--include-constants", action="store_true")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()

    transitions, registry, _stats, _graphs = preprocess_corpus(args.data, include_constants=args.include_constants)
    source_type = resolve_source(args.source, registry)
    model = make_recommender(args.model).fit(transitions, registry)
    rows = []
    for item in model.rank(source_type, registry, top_k=args.top_k):
        src_port, dst_port, port_confidence = model.predict_port_pair(source_type, item["type"])
        rows.append(
            {
                **item,
                "suggested_source_port": src_port,
                "suggested_target_port": dst_port,
                "port_confidence": port_confidence,
            }
        )

    payload = {"source_type": source_type, "model": args.model, "recommendations": rows}
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"source: {source_type}")
        for i, row in enumerate(rows, 1):
            ports = ""
            if row["suggested_source_port"] and row["suggested_target_port"]:
                ports = f" [{row['suggested_source_port']} -> {row['suggested_target_port']}]"
            print(f"{i}. {row['label']} ({row['type']}) score={row['score']:.3f}{ports}")
    return 0


def resolve_source(query: str, registry: dict[str, dict]) -> str:
    if query in registry:
        return query
    matches = [key for key in registry if key.startswith(query)]
    if len(matches) == 1:
        return matches[0]
    lowered = query.lower()
    label_matches = [key for key, entry in registry.items() if lowered in str(entry.get("label") or "").lower()]
    if len(label_matches) == 1:
        return label_matches[0]
    choices = sorted(set(matches + label_matches))
    if not choices:
        raise SystemExit(f"source {query!r} not found in registry")
    raise SystemExit("source is ambiguous; matching types:\n" + "\n".join(choices))


if __name__ == "__main__":
    raise SystemExit(main())

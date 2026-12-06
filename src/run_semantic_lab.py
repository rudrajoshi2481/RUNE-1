#!/usr/bin/env python3
"""Run the zero-shot semantic component/probe evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from runbook_rec.semantic_lab import build_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", default="semantic_testing/nodes.json")
    parser.add_argument("--intents", default="semantic_testing/intents.json")
    parser.add_argument("--graph", default="semantic_testing/graphs/molecule_clustering.json")
    parser.add_argument("--out", default="semantic_testing/report.json")
    args = parser.parse_args()

    report = build_report(args.nodes, args.intents, args.graph)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rich = report["node_queries"]["rich"]
    label = report["node_queries"]["label"]
    params = report["parameter_queries"]
    graph = report["workflow_graph"]
    print(f"nodes: {report['nodes']}")
    print(
        "node intent rich: "
        f"acc@1={rich['accuracy_at_1']:.3f} acc@3={rich['accuracy_at_3']:.3f} mrr={rich['mrr']:.3f}"
    )
    print(
        "node intent label-only: "
        f"acc@1={label['accuracy_at_1']:.3f} acc@3={label['accuracy_at_3']:.3f} mrr={label['mrr']:.3f}"
    )
    print(
        "parameter intent: "
        f"acc@1={params['accuracy_at_1']:.3f} acc@3={params['accuracy_at_3']:.3f} mrr={params['mrr']:.3f}"
    )
    if "hard_node_queries" in report:
        hard = report["hard_node_queries"]["rich"]
        print(
            "hard node intent rich: "
            f"acc@1={hard['accuracy_at_1']:.3f} acc@3={hard['accuracy_at_3']:.3f} mrr={hard['mrr']:.3f}"
        )
    if "hard_parameter_queries" in report:
        hard_params = report["hard_parameter_queries"]
        print(
            "hard parameter intent: "
            f"acc@1={hard_params['accuracy_at_1']:.3f} acc@3={hard_params['accuracy_at_3']:.3f} mrr={hard_params['mrr']:.3f}"
        )
    print(
        "workflow graph: "
        f"acc@1={graph['accuracy_at_1']:.3f} acc@3={graph['accuracy_at_3']:.3f} mrr={graph['mrr']:.3f} "
        f"negative_margin={graph['negative_below_positive_mean']}/{graph['negative_total']} "
        f"hard_negative_margin={graph['hard_negative_below_positive_mean']}/{graph['hard_negative_total']}"
    )
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

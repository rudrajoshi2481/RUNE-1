"""Deep analysis of port-pair (edge) prediction quality.

Splits accuracy into trivial cases (only one possible port) vs real choices,
reports per-side accuracy, dtype-level correctness, and end-to-end edge
accuracy (right node AND right ports) for semantic_transfer on the strict
random-runbook holdout.
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import sys
from typing import Any

sys.path.insert(0, "src")

from evaluate_graph_tasks import setup
from runbook_rec.recommenders import make_recommender


def port_dtype(entry: dict[str, Any], port_id: str | None, direction: str) -> str | None:
    if port_id is None:
        return None
    key = "output_ports" if direction == "out" else "input_ports"
    for port in entry.get(key) or []:
        if port.get("id") == port_id:
            return port.get("dtype") or "any"
    return None


def main() -> None:
    ctx = setup()
    reg = ctx["registry"]
    model = make_recommender("semantic_transfer").fit(ctx["train_rows"], reg)
    model.registry = reg

    rows = []
    for row in ctx["test_rows"]:
        src_type, true_type = row["source_type"], row["target_type"]
        if hasattr(model, "rank_for_row"):
            ranking = model.rank_for_row(row, reg)
        else:
            ranking = model.rank(src_type, reg)
        top1 = ranking[0]["type"] if ranking else None

        # oracle-node port prediction: given the TRUE target, are ports right?
        o_src, o_dst, o_conf = model.predict_port_pair(src_type, true_type)
        # end-to-end: ports for the predicted top-1 target
        p_src, p_dst, p_conf = (None, None, 0.0)
        if top1:
            p_src, p_dst, p_conf = model.predict_port_pair(src_type, top1)

        src_entry = reg.get(src_type) or {}
        true_entry = reg.get(true_type) or {}
        n_out = len(src_entry.get("output_ports") or [])
        n_in = len(true_entry.get("input_ports") or [])

        rows.append({
            "true_src_port": row["source_port"],
            "true_dst_port": row["target_port"],
            "true_src_dtype": row["source_dtype"],
            "true_dst_dtype": row["target_dtype"],
            "n_out_ports": n_out,
            "n_in_ports": n_in,
            "trivial": n_out <= 1 and n_in <= 1,
            "node_correct": top1 == true_type,
            # oracle-node breakdown
            "o_src_correct": o_src == row["source_port"],
            "o_dst_correct": o_dst == row["target_port"],
            "o_pair_correct": o_src == row["source_port"] and o_dst == row["target_port"],
            "o_src_dtype": port_dtype(src_entry, o_src, "out"),
            "o_dst_dtype": port_dtype(true_entry, o_dst, "in"),
            # end-to-end
            "e2e_pair_correct": (
                top1 == true_type and p_src == row["source_port"] and p_dst == row["target_port"]
            ),
        })

    def rate(rs, key):
        return sum(r[key] for r in rs) / max(len(rs), 1)

    n = len(rows)
    trivial = [r for r in rows if r["trivial"]]
    hard = [r for r in rows if not r["trivial"]]
    multi_out = [r for r in rows if r["n_out_ports"] > 1]
    multi_in = [r for r in rows if r["n_in_ports"] > 1]

    print(f"test edges: {n}")
    print(f"  trivial (single-port both sides): {len(trivial)} ({len(trivial)/n:.0%})")
    print(f"  real choice involved:             {len(hard)} ({len(hard)/n:.0%})")
    print(f"    source has multiple outputs:    {len(multi_out)}")
    print(f"    target has multiple inputs:     {len(multi_in)}")

    print(f"\n== ORACLE-NODE port prediction (given correct target node) ==")
    print(f"  overall pair exact:        {rate(rows, 'o_pair_correct'):.3f}")
    print(f"  source-port side exact:    {rate(rows, 'o_src_correct'):.3f}")
    print(f"  target-port side exact:    {rate(rows, 'o_dst_correct'):.3f}")
    print(f"  trivial cases pair exact:  {rate(trivial, 'o_pair_correct'):.3f} (n={len(trivial)})")
    print(f"  REAL-CHOICE pair exact:    {rate(hard, 'o_pair_correct'):.3f} (n={len(hard)})")
    print(f"  real-choice source side:   {rate(hard, 'o_src_correct'):.3f}")
    print(f"  real-choice target side:   {rate(hard, 'o_dst_correct'):.3f}")

    print(f"\n== DTYPE-level correctness (oracle node) ==")
    src_dtype_ok = [r for r in rows if r["o_src_dtype"] is not None]
    dst_dtype_ok = [r for r in rows if r["o_dst_dtype"] is not None]
    print(f"  predicted source dtype == true dtype: "
          f"{sum(r['o_src_dtype'] == r['true_src_dtype'] for r in src_dtype_ok) / max(len(src_dtype_ok),1):.3f}")
    print(f"  predicted target dtype == true dtype: "
          f"{sum(r['o_dst_dtype'] == r['true_dst_dtype'] for r in dst_dtype_ok) / max(len(dst_dtype_ok),1):.3f}")
    # exact-port misses: is the dtype at least right?
    misses = [r for r in rows if not r["o_pair_correct"]]
    if misses:
        dtype_salvage = sum(
            r["o_src_dtype"] == r["true_src_dtype"] and r["o_dst_dtype"] == r["true_dst_dtype"]
            for r in misses
        )
        print(f"  exact-pair misses where dtype still correct: {dtype_salvage}/{len(misses)}")

    print(f"\n== END-TO-END edge prediction (realistic: node AND ports must be right) ==")
    print(f"  correct node top-1:        {rate(rows, 'node_correct'):.3f}")
    print(f"  correct full edge top-1:   {rate(rows, 'e2e_pair_correct'):.3f}")
    node_ok = [r for r in rows if r["node_correct"]]
    print(f"  port accuracy when node correct: {rate(node_ok, 'e2e_pair_correct'):.3f} (n={len(node_ok)})")

    print(f"\n== dtype distribution of true edges ==")
    from collections import Counter
    pairs = Counter(f"{r['true_src_dtype']} -> {r['true_dst_dtype']}" for r in rows)
    for pair, count in pairs.most_common(8):
        print(f"  {pair:40s} {count}")


if __name__ == "__main__":
    main()

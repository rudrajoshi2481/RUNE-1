"""Export feedback-store evidence as training-compatible rows.

Closes the data flywheel: what users wire, accept, and reject in production
becomes input to the next offline retrain alongside the runbook corpus.

Outputs (prefix from --out):
  <out>.transitions.jsonl  training-schema-compatible positive rows
                           (feedback:// provenance, count-expanded, anonymized)
  <out>.wirings.jsonl      port-level evidence: positive rows from the wirings
                           table plus negative rows mined from reject/ignore
                           events carrying ports — the only place port-pair
                           supervision exists outside runbook files
  <out>.report.json        coverage analysis: which feedback types/pairs the
                           training corpus never saw (the custom:node_* and
                           sys:* builtin gaps from suggestion.md)

Accounting rule: wirings rows are a strict port-annotated subset of the
transitions they accompany, so each (user, type-pair) count is distributed
across its observed port pairs first; only the unexplained remainder is
exported as a portless row. Nothing is double-counted.
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runbook_rec.runbook import compatible

ROOT = Path(__file__).resolve().parent.parent


def load_catalog(path: str | None) -> dict[str, dict]:
    if not path:
        return {}
    registry: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            entry = json.loads(line)
            node_type = entry.get("type")
            if node_type:
                registry[node_type] = entry
    return registry


def port_dtype(registry: dict[str, dict], node_type: str, direction: str, port_id: str | None) -> str:
    if not port_id or node_type not in registry:
        return "any"
    key = "output_ports" if direction == "out" else "input_ports"
    for port in registry[node_type].get(key) or []:
        if port.get("id") == port_id:
            return port.get("dtype") or "any"
    return "any"


def label_of(registry: dict[str, dict], node_type: str) -> str:
    return str(registry.get(node_type, {}).get("label") or node_type)


def user_hash(user_id: str) -> str:
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]


def export(db_path: str, catalog: dict[str, dict], cap: int) -> tuple[list[dict], list[dict], dict]:
    db = sqlite3.connect(db_path)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    has_wirings = "wirings" in tables

    # ---- per-user type-pair counts, distributed across port pairs first
    trans: dict[tuple, float] = {}
    for user, src, tgt, cnt in db.execute("SELECT user_id, source_type, target_type, count FROM transitions"):
        trans[(user, src, tgt)] = trans.get((user, src, tgt), 0.0) + cnt

    wired_detail: dict[tuple, list] = defaultdict(list)
    if has_wirings:
        for user, src, tgt, sp, tp, cnt in db.execute(
            "SELECT user_id, source_type, target_type, source_port, target_port, count FROM wirings"
        ):
            wired_detail[(user, src, tgt)].append((sp, tp, cnt))

    # aggregate across users at the finest available granularity
    # key: (src, tgt, sp or None, tp or None) -> {"count": n, "users": set}
    fine: dict[tuple, dict] = defaultdict(lambda: {"count": 0.0, "users": set()})
    for (user, src, tgt), total in trans.items():
        details = wired_detail.get((user, src, tgt), [])
        explained = 0.0
        for sp, tp, cnt in details:
            key = (src, tgt, sp, tp)
            fine[key]["count"] += cnt
            fine[key]["users"].add(user)
            explained += cnt
        remainder = max(0.0, total - explained)
        if remainder > 0:
            key = (src, tgt, None, None)
            fine[key]["count"] += remainder
            fine[key]["users"].add(user)

    # ---- training-compatible positive rows, count-expanded with cap
    rows: list[dict] = []
    edge_n = 0
    sortable = lambda item: tuple(x or "" for x in item[0])
    for (src, tgt, sp, tp), info in sorted(fine.items(), key=sortable):
        copies = max(1, min(cap, int(round(info["count"]))))
        for _ in range(copies):
            edge_n += 1
            uhash = user_hash(sorted(info["users"])[0]) if info["users"] else "anon"
            sd = port_dtype(catalog, src, "out", sp)
            td = port_dtype(catalog, tgt, "in", tp)
            rows.append({
                "runbook_path": f"feedback://u/{uhash}",
                "runbook_id": f"feedback-{uhash}",
                "runbook_name": "live feedback",
                "edge_id": f"fb_{edge_n}",
                "source_instance": "fb_src",
                "target_instance": "fb_tgt",
                "source_type": src,
                "target_type": tgt,
                "source_label": label_of(catalog, src),
                "target_label": label_of(catalog, tgt),
                "source_port": sp,
                "target_port": tp,
                "source_dtype": sd,
                "target_dtype": td,
                "dtypes_compatible": compatible(sd, td),
                "origin": "feedback",
                "feedback_count": info["count"],
                "feedback_users": len(info["users"]),
            })

    # ---- wiring evidence: positive (wirings table) + negative (reject/ignore events with ports)
    wirings_out: list[dict] = []
    pos: dict[tuple, dict] = defaultdict(lambda: {"count": 0.0, "users": set()})
    if has_wirings:
        for user, src, tgt, sp, tp, cnt in db.execute(
            "SELECT user_id, source_type, target_type, source_port, target_port, count FROM wirings"
        ):
            key = (src, tgt, sp, tp)
            pos[key]["count"] += cnt
            pos[key]["users"].add(user)
    for (src, tgt, sp, tp), info in sorted(pos.items(), key=sortable):
        wirings_out.append({
            "evidence": "positive", "source_type": src, "target_type": tgt,
            "source_port": sp, "target_port": tp,
            "count": info["count"], "users": len(info["users"]),
        })

    neg: Counter = Counter()
    neg_users: dict[tuple, set] = defaultdict(set)
    for user, kind, src, cand, task, meta_json in db.execute(
        "SELECT user_id, kind, source_type, candidate_type, task, meta_json FROM events"
        " WHERE kind IN ('reject','ignore')"
    ):
        meta = json.loads(meta_json or "{}")
        sp, tp = meta.get("source_port"), meta.get("target_port")
        key = (src, cand, sp, tp, kind)
        neg[key] += 1
        neg_users[key].add(user)
    for (src, cand, sp, tp, kind), n in sorted(neg.items(), key=sortable):
        wirings_out.append({
            "evidence": "negative", "kind": kind, "source_type": src, "target_type": cand,
            "source_port": sp, "target_port": tp,
            "count": n, "users": len(neg_users[(src, cand, sp, tp, kind)]),
        })

    # ---- coverage report: does the feedback involve types/pairs the corpus never saw?
    corpus_pairs: set[tuple] = set()
    corpus_types: set[str] = set()
    corpus_tx = ROOT / "data" / "rune1" / "transitions.jsonl"
    if corpus_tx.exists():
        with corpus_tx.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                corpus_pairs.add((row["source_type"], row["target_type"]))
                corpus_types.add(row["source_type"])
                corpus_types.add(row["target_type"])

    fb_types: Counter = Counter()
    fb_pairs: Counter = Counter()
    for (src, tgt, _sp, _tp), info in fine.items():
        fb_types[src] += info["count"]
        fb_types[tgt] += info["count"]
        fb_pairs[(src, tgt)] += info["count"]

    uncovered_types = sorted(
        [(t, c) for t, c in fb_types.items() if t not in corpus_types],
        key=lambda x: -x[1],
    )
    uncovered_pairs = sorted(
        [(f"{s} -> {t}", c) for (s, t), c in fb_pairs.items() if (s, t) not in corpus_pairs],
        key=lambda x: -x[1],
    )
    custom_uncovered = [x for x in uncovered_types if x[0].startswith("custom:")]
    builtin_uncovered = [x for x in uncovered_types if x[0].startswith("sys:")]

    report = {
        "store": db_path,
        "positive_rows_exported": len(rows),
        "unique_type_pairs": len({(r["source_type"], r["target_type"]) for r in rows}),
        "rows_with_ports": sum(1 for r in rows if r["source_port"]),
        "wiring_evidence_positive": sum(1 for w in wirings_out if w["evidence"] == "positive"),
        "wiring_evidence_negative": sum(1 for w in wirings_out if w["evidence"] == "negative"),
        "feedback_types_total": len(fb_types),
        "types_not_in_corpus": len(uncovered_types),
        "pairs_not_in_corpus": len(uncovered_pairs),
        "uncovered_custom_nodes": custom_uncovered[:25],
        "uncovered_builtins": builtin_uncovered[:25],
        "uncovered_pairs_top": uncovered_pairs[:25],
    }
    return rows, wirings_out, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default="trash/feedback.sqlite3", help="feedback sqlite path")
    parser.add_argument("--catalog", default=str(ROOT / "data" / "rune1" / "catalog.jsonl"),
                        help="catalog.jsonl for dtype/label enrichment")
    parser.add_argument("--out", default=str(ROOT / "trash" / "feedback_export"),
                        help="output prefix; writes .transitions.jsonl .wirings.jsonl .report.json")
    parser.add_argument("--cap", type=int, default=5,
                        help="max row copies per unit of feedback count (frequency weighting)")
    args = parser.parse_args()

    catalog = load_catalog(args.catalog if Path(args.catalog).exists() else None)
    rows, wirings_out, report = export(args.store, catalog, args.cap)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.transitions.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with open(f"{out}.wirings.jsonl", "w", encoding="utf-8") as fh:
        for row in wirings_out:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with open(f"{out}.report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)

    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}, indent=2, sort_keys=True))
    print(f"\nwrote {out}.transitions.jsonl / .wirings.jsonl / .report.json")


if __name__ == "__main__":
    main()

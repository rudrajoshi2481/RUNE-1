"""Export stored canvas snapshots as training-ready .runbook files.

The canvas-snapshot flywheel lands here: every graph POSTed to
/v1/canvas/snapshot is already runbook-shaped JSON, so retraining is just
a matter of writing the snapshots back out as files and pointing the
dataset builder at them — no upload pipeline, no conversion loss.

Outputs (--out is a directory):
  <out>/<user>/<canvas>.runbook   one file per stored canvas, latest version
  <out>/index.json                manifest: user, canvas id, title, version,
                                  checksum, counts, exported filename, plus
                                  per-file parse validation results

Multiple --store flags may be passed (e.g. both halves of a split feedback
deployment); the same (user, canvas) in several stores resolves to the
newest updated_ts.
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runbook_rec.runbook import parse_runbook, is_constant_node

ROOT = Path(__file__).resolve().parent.parent

COLS = ("user_id", "canvas_id", "title", "graph_json", "checksum", "node_count",
        "edge_count", "version", "created_ts", "updated_ts")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)[:120] or "anon"


def read_canvases(store: str) -> list[dict]:
    if not Path(store).exists():
        return []
    db = sqlite3.connect(store)
    try:
        rows = db.execute(
            "SELECT user_id, canvas_id, title, graph_json, checksum, node_count,"
            " edge_count, version, created_ts, updated_ts FROM canvases"
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []  # store predates the canvases table
    finally:
        db.close()
    return [dict(zip(COLS, row)) for row in rows]


def export(stores: list[str], out_dir: str) -> dict:
    merged: dict[tuple[str, str], dict] = {}
    for store in stores:
        for row in read_canvases(store):
            key = (row["user_id"], row["canvas_id"])
            if key not in merged or row["updated_ts"] >= merged[key]["updated_ts"]:
                merged[key] = row

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    totals = {"canvases": 0, "nodes": 0, "edges": 0, "parse_failures": 0,
              "operation_edges": 0, "constant_edges": 0}
    for row in sorted(merged.values(), key=lambda r: (r["user_id"], r["canvas_id"])):
        try:
            graph = json.loads(row["graph_json"])
        except (json.JSONDecodeError, TypeError):
            totals["parse_failures"] += 1
            continue
        graph.setdefault("id", row["canvas_id"])
        if row["title"] and not graph.get("name"):
            graph["name"] = row["title"]
        user_dir = out / safe_name(row["user_id"])
        user_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{safe_name(row['canvas_id'])}.runbook"
        path = user_dir / fname
        path.write_text(json.dumps(graph, indent=1, ensure_ascii=False), encoding="utf-8")

        entry = {k: row[k] for k in COLS if k != "graph_json"}
        entry["file"] = str(path.relative_to(out))
        # validate: the exported file must round-trip through the training parser
        try:
            doc = parse_runbook(path)
            entry["parsed_nodes"] = len(doc.nodes)
            entry["parsed_edges"] = len(doc.edges)
            nm = doc.node_map
            for e in doc.edges:
                src = nm.get(e.source_node)
                if src is None:
                    continue
                if is_constant_node(src):
                    totals["constant_edges"] += 1
                else:
                    totals["operation_edges"] += 1
            totals["nodes"] += len(doc.nodes)
            totals["edges"] += len(doc.edges)
        except Exception as exc:  # tolerant: report, keep exporting the rest
            entry["parse_error"] = str(exc)[:200]
            totals["parse_failures"] += 1
        totals["canvases"] += 1
        manifest.append(entry)

    index = {"stores": stores, "totals": totals, "canvases": manifest}
    (out / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", action="append",
                        help="feedback sqlite path; repeat for split deployments."
                             " Defaults to both standard locations that exist.")
    parser.add_argument("--out", default=str(ROOT / "trash" / "canvas_export"),
                        help="output directory for .runbook files + index.json")
    args = parser.parse_args()

    stores = args.store or [str(p) for p in
                            (ROOT / "feedback.sqlite3", ROOT / "trash" / "feedback.sqlite3") if p.exists()]
    if not stores:
        print("no feedback stores found", file=sys.stderr)
        sys.exit(1)
    index = export(stores, args.out)
    print(json.dumps(index["totals"], indent=2, sort_keys=True))
    print(f"\nwrote {index['totals']['canvases']} canvas runbooks + index.json under {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Execute generated RDKit runbooks through Sorcery Studio's orchestrator.

Only runbooks whose nodes all complete are copied to the validated output
corpus. The execution report is written as JSON for inspection.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_STUDIO = "/home/rudra/Desktop/sorcery/Bioinformatics-Studio/backend"
TERMINAL = {"completed", "failed", "cancelled", "interrupted"}

MOLECULES_SMI = """CCO ethanol
c1ccccc1 benzene
CC(=O)O acetic_acid
CC(=O)C acetone
c1ccccc1O phenol
CCN ethylamine
"""
REACTANTS_SMI = """CCO ethanol
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="directory containing generated .runbook files")
    parser.add_argument("--validated-out", required=True, help="directory for execution-validated runbooks")
    parser.add_argument("--report", required=True, help="JSON execution report path")
    parser.add_argument("--studio-backend", default=DEFAULT_STUDIO)
    parser.add_argument("--python", default=str(Path.cwd() / ".venv/bin/python"), help="Python interpreter containing rdkit")
    parser.add_argument("--input-dir", default="generated/rdkit_inputs")
    parser.add_argument("--output-dir", default="trash/rdkit_execution_outputs")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--limit", type=int, default=0, help="optional maximum number of runbooks")
    args = parser.parse_args()

    root = Path.cwd()
    corpus = Path(args.corpus)
    validated_out = Path(args.validated_out)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report)
    validated_out.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    molecules = (input_dir / "molecules.smi").resolve()
    reactants = (input_dir / "reactants.smi").resolve()
    molecules.write_text(MOLECULES_SMI, encoding="utf-8")
    reactants.write_text(REACTANTS_SMI, encoding="utf-8")

    sys.path.insert(0, str(Path(args.studio_backend).resolve()))
    from app.core.store import Store  # noqa: PLC0415
    from app.orchestrator.flags import OrchestratorFlags  # noqa: PLC0415
    from app.orchestrator.service import OrchestratorService  # noqa: PLC0415

    python_path = args.python
    if not Path(python_path).is_absolute():
        python_path = str(root / python_path)

    files = sorted(corpus.glob("*.runbook"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no .runbook files in {corpus}")

    tmp = tempfile.TemporaryDirectory(prefix="rdkit-orch-")
    data_dir = Path(tmp.name) / "data"
    svc = OrchestratorService(
        Store(data_dir),
        data_dir,
        flags=OrchestratorFlags(log_flush_ms=0, max_parallel_nodes=2),
    )
    results: list[dict[str, Any]] = []
    try:
        for path in files:
            doc = json.loads(path.read_text(encoding="utf-8"))
            patch_runbook(doc, python_path, molecules, reactants, output_dir.resolve(), path.stem)
            result = execute_one(svc, doc, path.resolve(), args.timeout)
            results.append(result)
            if result["ok"]:
                (validated_out / path.name).write_text(json.dumps(doc, indent=2), encoding="utf-8")
            print(
                f"{path.name}: {result['state']} "
                f"completed={result['completed_nodes']} failed={result['failed_nodes']} skipped={result['skipped_nodes']}"
            )
    finally:
        svc.shutdown()
        tmp.cleanup()

    ok_count = sum(1 for row in results if row["ok"])
    report = {
        "corpus": str(corpus),
        "validated_out": str(validated_out),
        "python": python_path,
        "total": len(results),
        "ok": ok_count,
        "failed": len(results) - ok_count,
        "runs": results,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"execution-validated: {ok_count}/{len(results)}")
    print(f"validated corpus: {validated_out}")
    print(f"report: {report_path}")
    return 0 if ok_count == len(results) else 1


def patch_runbook(doc: dict[str, Any], python_path: str, molecules: Path, reactants: Path, output_dir: Path, stem: str) -> None:
    for node in doc.get("nodes") or []:
        if node.get("ref") == "sys:script:python":
            node["env"] = {**node.get("env", {}), "python": python_path}
        if node.get("ref") == "sys:data:string":
            params = node.setdefault("params", {})
            value = str(params.get("value") or "")
            if value == "data/molecules.sdf":
                value = str(molecules)
            elif value == "data/reactants.smi":
                value = str(reactants)
            elif value.startswith("out/"):
                value = str(output_dir / f"{stem}_{Path(value).name}")
            params["value"] = value
            node["label"] = value


def execute_one(svc: Any, doc: dict[str, Any], path: Path, timeout: float) -> dict[str, Any]:
    row: dict[str, Any] = {"runbook": path.name, "ok": False, "state": "not_started"}
    try:
        run = svc.cast_doc(doc, str(path), ws_root=str(path.parent))
    except Exception as exc:
        row.update({"state": "cast_error", "error": f"{type(exc).__name__}: {exc}"})
        return row

    row["run_id"] = run.get("id")
    deadline = time.monotonic() + timeout
    agg: dict[str, Any] = {}
    while time.monotonic() < deadline:
        agg = svc.status(run["id"])
        if agg.get("state") in TERMINAL:
            break
        time.sleep(0.1)

    nodes = agg.get("nodes") or []
    row["state"] = agg.get("state", "timeout")
    row["completed_nodes"] = sum(1 for node in nodes if node.get("status") == "completed")
    row["failed_nodes"] = sum(1 for node in nodes if node.get("status") == "failed")
    row["skipped_nodes"] = sum(1 for node in nodes if node.get("status") == "skipped")
    row["node_count"] = len(nodes)
    row["failures"] = []
    for node in nodes:
        if node.get("status") != "failed":
            continue
        err = node.get("error") or {}
        row["failures"].append(
            {
                "node_id": node.get("node_id"),
                "headline": err.get("headline") or err.get("message") or "",
                "stderr_tail": str(err.get("stderr_tail") or "")[-1000:],
            }
        )
    row["ok"] = (
        row["state"] == "completed"
        and row["failed_nodes"] == 0
        and row["skipped_nodes"] == 0
        and row["completed_nodes"] == row["node_count"]
    )
    return row


if __name__ == "__main__":
    raise SystemExit(main())

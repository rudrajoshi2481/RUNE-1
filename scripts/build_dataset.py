#!/usr/bin/env python3
"""Build inspectable preprocessing artifacts from .runbook files."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from runbook_rec.experiment import preprocess_corpus, write_dataset_artifacts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=["data"], help="runbook files or directories")
    parser.add_argument("--out", default=None, help="artifact directory (default: trash/dataset_<timestamp>)")
    parser.add_argument("--include-constants", action="store_true", help="include sys:data:* literal nodes")
    args = parser.parse_args()

    transitions, registry, stats, graphs = preprocess_corpus(args.data, include_constants=args.include_constants)
    out = Path(args.out) if args.out else Path("trash") / f"dataset_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
    write_dataset_artifacts(out, transitions, registry, stats, graphs)
    print(json.dumps(stats, indent=2, sort_keys=True))
    print(f"artifacts: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

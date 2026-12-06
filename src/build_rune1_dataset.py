"""Build the standardized RUNE-1 dataset artifact.

Produces data/rune1/ — the complete, self-contained training/serving artifact:
  catalog.jsonl     one JSON object per line: full node registry entry
                    (type, label, kind, pack, ports with dtypes, descriptions)
  transitions.jsonl one JSON object per line: observed wiring evidence
                    (source_type, target_type, ports, provenance)
  manifest.json     version, counts, sha256 checksums, generation metadata
  README.md         format specification

Design contract: the production server boots from THIS artifact alone
(RUNBOOK_DATASET=data/rune1). The raw corpus is training-time input; the
dataset is the versioned, uploadable, reproducible artifact.
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runbook_rec.experiment import preprocess_corpus
from runbook_rec.hub_catalog import hub_registry
from runbook_rec.studio_catalog import merge_registry

ROOT = Path(__file__).resolve().parent.parent

# Reconstructed corpus set: the original share_data_runbook bundle (a share
# export of workspace + generated corpora) was lost; these are its surviving
# constituent sources. generated/rdkit_validated/reduced are subsets of
# generated/rdkit and are excluded to avoid double-counting.
CORPUS = [
    "data/imported_9d61a5ea70d4c663/runbook",
    "generated/rdkit",
    "generated/rdkit_v1_25nodes",
]
HUB = "data/hub_packages"
OUT = ROOT / "data" / "rune1"

DATASET_VERSION = "1.1.0"


def sha256_lines(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    transitions, observed, stats, _graphs = preprocess_corpus([str(ROOT / c) for c in CORPUS])
    catalog = merge_registry(observed, hub_registry(str(ROOT / HUB)))

    OUT.mkdir(parents=True, exist_ok=True)

    # catalog.jsonl — full node entries, sorted for deterministic diffs
    catalog_path = OUT / "catalog.jsonl"
    with catalog_path.open("w", encoding="utf-8") as fh:
        for node_type in sorted(catalog):
            entry = dict(catalog[node_type])
            entry["type"] = node_type
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    # transitions.jsonl — keep only fields the serving path consumes plus provenance
    keep = (
        "source_type", "target_type", "source_port", "target_port",
        "source_dtype", "target_dtype", "source_label", "target_label",
        "runbook_path", "edge_id",
    )
    transitions_path = OUT / "transitions.jsonl"
    with transitions_path.open("w", encoding="utf-8") as fh:
        for row in transitions:
            fh.write(json.dumps({k: row.get(k) for k in keep}, sort_keys=True) + "\n")

    manifest = {
        "name": "RUNE-1 dataset",
        "version": DATASET_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "catalog_nodes": len(catalog),
        "transitions": len(transitions),
        "provenance": {
            "corpus": CORPUS,
            "hub_packages": HUB,
            "corpus_stats": stats,
        },
        "checksums": {
            "catalog.jsonl": sha256_lines(catalog_path),
            "transitions.jsonl": sha256_lines(transitions_path),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    (OUT / "README.md").write_text(
        """# RUNE-1 dataset

Self-contained training/serving artifact for the RUNE-1 runbook recommender.
The production server boots from this folder alone:

```
RUNBOOK_DATASET=data/rune1 .venv/bin/python src/serve.py
```

## Files

- `catalog.jsonl` — one node per line. Fields: `type` (stable node-type key),
  `label`, `kind`, `pack`, `input_ports`/`output_ports` (each with `id`,
  `dtype`, `role`, `required`), `description`/`purpose`/`workflow_role`,
  `embedding_text` (the exact text embedded for semantic scoring),
  `instances` (observed usage count; 0 = catalog-only cold-start node).
- `transitions.jsonl` — one observed wiring per line: `source_type`,
  `target_type`, `source_port`, `target_port`, dtypes, labels, and
  provenance (`runbook_path`, `edge_id`). These form the day-one prior;
  user feedback personalizes on top at runtime.
- `manifest.json` — version, counts, sha256 checksums, provenance.

## Guarantees

- deterministic ordering (sorted keys) — diffs are meaningful
- checksums in the manifest verify integrity after upload/download
- regenerable: `.venv/bin/python src/build_rune1_dataset.py`
""",
        encoding="utf-8",
    )

    print(f"dataset written to {OUT}")
    print(f"  catalog nodes: {len(catalog)}")
    print(f"  transitions:   {len(transitions)}")
    print(f"  catalog.jsonl sha256:     {manifest['checksums']['catalog.jsonl'][:16]}...")
    print(f"  transitions.jsonl sha256: {manifest['checksums']['transitions.jsonl'][:16]}...")


if __name__ == "__main__":
    main()

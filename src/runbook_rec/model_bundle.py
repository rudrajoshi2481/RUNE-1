"""Shippable precomputed-model bundle: fit offline, load in production.

The production server's expensive boot work is fitting: counting is cheap
but embedding the ~1k-node catalog with MiniLM takes ~100s cold and forces
torch/transformers into the serving image. None of that is inherent — the
fitted state is just count tables, one embedding matrix, and the registry.
This module serializes that state after an offline fit so production only
loads it: boot in ~1s, no torch required at runtime (embeddings are
precomputed rows; personalization arithmetic reads the matrix, never the
embedder).

Bundle layout (a directory):
  manifest.json    format version, creation time, source dataset info,
                   per-file sha256 checksums — verified at load
  registry.json    the node catalog the model serves
  base.json        count tables + embedding index for the next-node model
  insertion.json   count tables for the insertion model
  embeddings.npz   the compressed embedding matrix (shared)

Format versioning: FORMAT_VERSION must match exactly. Bundles are built by
src/export_model_bundle.py — never edited by hand.
"""

from __future__ import annotations

import json
import time
from collections import Counter, OrderedDict, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .insertion import InsertionRecommender
from .recommenders import SemanticTransferRecommender, make_recommender

FORMAT_VERSION = 1


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _encode_tables(model) -> dict[str, Any]:
    """Counters use tuple keys; encode as tab-joined strings (types never
    contain tabs — they are colon-namespaced identifiers)."""
    return {
        "pair_counts": {"\t".join(pair): n for pair, n in model.pair_counts.items()},
        "source_counts": dict(model.source_counts),
        "target_counts": dict(model.target_counts),
        "port_pair_counts": {
            "\t".join(pair): {"\t".join(ports): n for ports, n in ports_counter.items()}
            for pair, ports_counter in model.port_pair_counts.items()
        },
        "source_outdegrees": dict(model.source_outdegrees),
        "target_indegrees": dict(model.target_indegrees),
        "total_transitions": model.total_transitions,
        "embedding_index": model.embedding_index or {},
    }


def _decode_tables(model, tables: dict[str, Any], registry: dict[str, dict],
                   embedding_matrix) -> None:
    model.registry = registry
    model.pair_counts = Counter({tuple(k.split("\t")): n for k, n in tables["pair_counts"].items()})
    model.source_counts = Counter(tables["source_counts"])
    model.target_counts = Counter(tables["target_counts"])
    model.port_pair_counts = defaultdict(Counter, {
        tuple(pair.split("\t")): Counter({tuple(p.split("\t")): n for p, n in ports.items()})
        for pair, ports in tables["port_pair_counts"].items()
    })
    model.source_outdegrees = Counter(tables["source_outdegrees"])
    model.target_indegrees = Counter(tables["target_indegrees"])
    model.total_transitions = tables["total_transitions"]
    model.embedding_matrix = embedding_matrix
    model.embedding_index = tables["embedding_index"]
    model.embedding_error = ""
    model._rank_cache = OrderedDict()


def save_bundle(out_dir: str | Path, base, insertion, registry: dict[str, dict],
                *, source_meta: dict[str, Any]) -> dict[str, Any]:
    """Serialize fitted models + registry into a production-loadable bundle."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    (out / "registry.json").write_text(json.dumps(registry, sort_keys=True), encoding="utf-8")
    (out / "base.json").write_text(json.dumps(_encode_tables(base), sort_keys=True), encoding="utf-8")
    inner = insertion.model
    insertion_tables = _encode_tables(inner)
    insertion_tables["base_model_name"] = insertion.base_model_name
    (out / "insertion.json").write_text(json.dumps(insertion_tables, sort_keys=True), encoding="utf-8")

    has_embeddings = base.embedding_matrix is not None
    if has_embeddings:
        np.savez_compressed(out / "embeddings.npz", embedding_matrix=base.embedding_matrix)

    files = ["registry.json", "base.json", "insertion.json"] + (["embeddings.npz"] if has_embeddings else [])
    manifest = {
        "format_version": FORMAT_VERSION,
        "created_ts": time.time(),
        "source": source_meta,
        "base_model": base.name,
        "insertion_model": insertion.base_model_name,
        "catalog_nodes": len(registry),
        "total_transitions": base.total_transitions,
        "has_embeddings": has_embeddings,
        "embedding_dim": int(base.embedding_matrix.shape[1]) if has_embeddings else 0,
        "checksums": {name: _sha256(out / name) for name in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def load_bundle(path: str | Path, *, verify_checksums: bool = True):
    """Reconstruct fitted models without fitting. Returns
    (base, insertion, registry, manifest). Raises on format or integrity
    mismatch — a corrupt or stale artifact must fail loudly at boot, not
    silently serve wrong rankings."""
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"model bundle format {manifest.get('format_version')} != supported {FORMAT_VERSION}"
            " — rebuild with src/export_model_bundle.py"
        )
    if verify_checksums:
        for name, expected in manifest["checksums"].items():
            actual = _sha256(root / name)
            if actual != expected:
                raise ValueError(f"model bundle checksum mismatch: {name} — artifact corrupt or tampered")

    registry = json.loads((root / "registry.json").read_text(encoding="utf-8"))
    embedding_matrix = None
    if manifest.get("has_embeddings"):
        with np.load(root / "embeddings.npz") as npz:
            embedding_matrix = npz["embedding_matrix"]

    base = SemanticTransferRecommender()
    _decode_tables(base, json.loads((root / "base.json").read_text(encoding="utf-8")),
                   registry, embedding_matrix)

    insertion_tables = json.loads((root / "insertion.json").read_text(encoding="utf-8"))
    insertion = InsertionRecommender(insertion_tables.get("base_model_name") or manifest.get("insertion_model") or "type_markov")
    insertion.registry = registry
    inner = make_recommender(insertion.base_model_name)
    # type_markov also carries a semantic term (0.10 * similarity), so it
    # needs the same embedding matrix — without it scoring silently degrades
    # to lexical overlap and insertion rankings diverge from fit-at-boot.
    _decode_tables(inner, insertion_tables, registry,
                   embedding_matrix if inner.use_minilm else None)
    insertion.model = inner

    return base, insertion, registry, manifest

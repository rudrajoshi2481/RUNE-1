"""Dataset construction and experiment execution."""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .recommenders import make_recommender, max_port_compatibility
from .runbook import build_registry, corpus_stats, corpus_transitions, graph_records, load_corpus


def preprocess_corpus(
    data_paths: list[str | Path],
    *,
    include_constants: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    docs = load_corpus(data_paths)
    transitions = corpus_transitions(docs, include_constants=include_constants)
    registry = build_registry(docs, include_constants=include_constants)
    stats = corpus_stats(docs, transitions, registry)
    graphs = graph_records(docs)
    return transitions, registry, stats, graphs


def write_dataset_artifacts(
    out_dir: str | Path,
    transitions: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    stats: dict[str, Any],
    graphs: list[dict[str, Any]],
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "transitions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in transitions),
        encoding="utf-8",
    )
    (out / "graphs.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in graphs),
        encoding="utf-8",
    )
    (out / "registry.json").write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")
    (out / "vocab.json").write_text(json.dumps(build_vocab(registry, transitions), indent=2, sort_keys=True), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")


def build_vocab(
    registry: dict[str, dict[str, Any]],
    transitions: list[dict[str, Any]],
) -> dict[str, Any]:
    dtypes = set()
    ports = set()
    for entry in registry.values():
        for port in entry.get("input_ports") or []:
            dtypes.add(port.get("dtype") or "any")
            ports.add(f"in:{port.get('id')}")
        for port in entry.get("output_ports") or []:
            dtypes.add(port.get("dtype") or "any")
            ports.add(f"out:{port.get('id')}")
    for row in transitions:
        dtypes.add(row.get("source_dtype") or "any")
        dtypes.add(row.get("target_dtype") or "any")
    node_types = sorted(registry)
    dtype_types = sorted(dtypes)
    port_types = sorted(ports)
    return {
        "node_type_to_index": {value: i for i, value in enumerate(node_types)},
        "dtype_to_index": {value: i for i, value in enumerate(dtype_types)},
        "port_to_index": {value: i for i, value in enumerate(port_types)},
        "unknown_node_index": len(node_types),
    }


def evaluate_model(
    model_name: str,
    transitions: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    *,
    split: str = "loo-edge",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    folds = _folds(transitions, split)
    prediction_rows: list[dict[str, Any]] = []
    devices = set()

    for fold_index, (train, test, fold_name) in enumerate(folds):
        model = make_recommender(model_name).fit(train, registry)
        if hasattr(model, "set_graph_context"):
            model.set_graph_context(transition_graphs(transitions))
        device = getattr(model, "device", None)
        if device is not None:
            devices.add(str(device))
        for row in test:
            if hasattr(model, "rank_for_row"):
                ranking = model.rank_for_row(row, registry)
            else:
                ranking = model.rank(row["source_type"], registry)
            ranked_types = [item["type"] for item in ranking]
            true_type = row["target_type"]
            true_rank = ranked_types.index(true_type) + 1 if true_type in ranked_types else None
            top1_type = ranked_types[0] if ranked_types else None
            pred_src_port = pred_dst_port = None
            port_confidence = 0.0
            if top1_type:
                pred_src_port, pred_dst_port, port_confidence = model.predict_port_pair(row["source_type"], top1_type)
            oracle_src_port, oracle_dst_port, oracle_port_conf = model.predict_port_pair(row["source_type"], true_type)
            source_entry = registry.get(row["source_type"]) or {}
            top1_entry = registry.get(top1_type) or {}
            top1_compat = max_port_compatibility(source_entry, top1_entry) if top1_type else 0.0
            prediction_rows.append(
                {
                    "fold": fold_name,
                    "fold_index": fold_index,
                    "runbook_path": row["runbook_path"],
                    "edge_id": row["edge_id"],
                    "source_type": row["source_type"],
                    "source_label": row["source_label"],
                    "true_target_type": true_type,
                    "true_target_label": row["target_label"],
                    "true_rank": true_rank,
                    "top1_type": top1_type,
                    "top1_label": (registry.get(top1_type) or {}).get("label") if top1_type else None,
                    "top1_score": ranking[0]["score"] if ranking else 0.0,
                    "top1_port_compatibility": top1_compat,
                    "top5": ranking[:5],
                    "correct_top1": top1_type == true_type,
                    "correct_top3": true_rank is not None and true_rank <= 3,
                    "reciprocal_rank": 1.0 / true_rank if true_rank else 0.0,
                    "predicted_source_port": pred_src_port,
                    "predicted_target_port": pred_dst_port,
                    "port_confidence": port_confidence,
                    "correct_port_pair_top1": (
                        top1_type == true_type
                        and pred_src_port == row["source_port"]
                        and pred_dst_port == row["target_port"]
                    ),
                    "oracle_node_predicted_source_port": oracle_src_port,
                    "oracle_node_predicted_target_port": oracle_dst_port,
                    "oracle_node_port_confidence": oracle_port_conf,
                    "correct_port_pair_oracle_node": (
                        oracle_src_port == row["source_port"] and oracle_dst_port == row["target_port"]
                    ),
                    "true_source_port": row["source_port"],
                    "true_target_port": row["target_port"],
                    "true_source_dtype": row["source_dtype"],
                    "true_target_dtype": row["target_dtype"],
                }
            )

    n = len(prediction_rows)
    metrics = {
        "model": model_name,
        "split": split,
        "examples": n,
        "accuracy_at_1": _mean(r["correct_top1"] for r in prediction_rows),
        "accuracy_at_3": _mean(r["correct_top3"] for r in prediction_rows),
        "mrr": _mean(r["reciprocal_rank"] for r in prediction_rows),
        "port_accuracy_given_correct_top1": _mean(
            r["correct_port_pair_top1"] for r in prediction_rows if r["correct_top1"]
        ),
        "oracle_node_port_accuracy": _mean(r["correct_port_pair_oracle_node"] for r in prediction_rows),
        "top1_type_compatible_rate": _mean((r["top1_port_compatibility"] or 0) > 0 for r in prediction_rows),
        "unranked_examples": sum(1 for r in prediction_rows if r["true_rank"] is None),
        "devices": sorted(devices),
        "runtime": runtime_info(),
    }
    return metrics, prediction_rows


def run_experiment(
    model_name: str,
    transitions: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    stats: dict[str, Any],
    graphs: list[dict[str, Any]],
    *,
    trash_dir: str | Path,
    split: str,
    include_constants: bool,
    run_tag: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    metrics, predictions = evaluate_model(model_name, transitions, registry, split=split)
    run_dir = _new_run_dir(Path(trash_dir), model_name, split, run_tag)
    run_dir.mkdir(parents=True, exist_ok=False)

    config = {
        "model": model_name,
        "split": split,
        "include_constants": include_constants,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "baseline recommender experiment; registry is inferred from the supplied runbooks",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
    )
    write_dataset_artifacts(run_dir / "preprocessed", transitions, registry, stats, graphs)
    _append_results(Path(trash_dir) / "results.tsv", metrics, run_dir)
    return run_dir, metrics


def runtime_info() -> dict[str, Any]:
    info: dict[str, Any] = {"torch_available": False}
    try:
        import torch
    except ImportError:
        return info
    info.update(
        {
            "torch_available": True,
            "torch_version": torch.__version__,
            "torch_cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
    )
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cuda_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    try:
        import transformers

        info["transformers_version"] = transformers.__version__
        info["text_embedder"] = "sentence-transformers/all-MiniLM-L6-v2"
    except ImportError:
        info["text_embedder"] = "unavailable"
    return info



def transition_graphs(transitions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Group operation transitions by runbook for graph-context inference."""
    grouped: dict[str, dict[str, Any]] = defaultdict(lambda: {"nodes": {}, "edges": []})
    for row in transitions:
        graph = grouped[row["runbook_path"]]
        graph["nodes"][row["source_instance"]] = row["source_type"]
        graph["nodes"][row["target_instance"]] = row["target_type"]
        graph["edges"].append(
            {
                "id": row["edge_id"],
                "source_instance": row["source_instance"],
                "target_instance": row["target_instance"],
            }
        )
    return dict(grouped)

def _folds(
    transitions: list[dict[str, Any]],
    split: str,
) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]], str]]:
    if split == "loo-edge":
        return [
            (transitions[:i] + transitions[i + 1 :], [transitions[i]], f"edge-{i}")
            for i in range(len(transitions))
        ]
    if split == "random-edge":
        rng = random.Random(7)
        rows = list(transitions)
        rng.shuffle(rows)
        test_count = max(1, int(len(rows) * 0.2)) if rows else 0
        test = rows[:test_count]
        train = rows[test_count:]
        return [(train, test, "random-edge")]
    if split == "random-runbook":
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in transitions:
            grouped[row["runbook_path"]].append(row)
        paths = sorted(grouped)
        rng = random.Random(7)
        rng.shuffle(paths)
        test_count = max(1, int(len(paths) * 0.2)) if paths else 0
        test_paths = set(paths[:test_count])
        train = [row for path, rows in grouped.items() if path not in test_paths for row in rows]
        test = [row for path in test_paths for row in grouped[path]]
        return [(train, test, "random-runbook")]
    if split == "loo-type-pair":
        pairs = sorted({(row["source_type"], row["target_type"]) for row in transitions})
        return [
            (
                [row for row in transitions if (row["source_type"], row["target_type"]) != pair],
                [row for row in transitions if (row["source_type"], row["target_type"]) == pair],
                f"pair-{i}",
            )
            for i, pair in enumerate(pairs)
        ]
    if split == "holdout-runbook":
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in transitions:
            grouped[row["runbook_path"]].append(row)
        folds = []
        for path in sorted(grouped):
            test = grouped[path]
            train = [row for other, rows in grouped.items() if other != path for row in rows]
            folds.append((train, test, Path(path).stem))
        return folds
    raise ValueError("split must be 'loo-edge', 'loo-type-pair', 'holdout-runbook', 'random-edge', or 'random-runbook'")


def _mean(values) -> float:
    vals = [float(v) for v in values]
    return sum(vals) / len(vals) if vals else 0.0


def _new_run_dir(trash_dir: Path, model_name: str, split: str, run_tag: str | None) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    tag = f"_{run_tag}" if run_tag else ""
    base = trash_dir / f"{stamp}{tag}_{model_name}_{split}"
    if not base.exists():
        return base
    for suffix in range(2, 100):
        candidate = trash_dir / f"{base.name}_{suffix}"
        if not candidate.exists():
            return candidate
    raise RuntimeError("could not allocate run directory")


def _append_results(path: Path, metrics: dict[str, Any], run_dir: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "run_dir\tmodel\tsplit\texamples\tacc_at_1\tacc_at_3\tmrr\tport_acc_correct_top1\toracle_port_acc\ttop1_type_compatible\n",
            encoding="utf-8",
        )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            "\t".join(
                [
                    run_dir.name,
                    str(metrics["model"]),
                    str(metrics["split"]),
                    str(metrics["examples"]),
                    f"{metrics['accuracy_at_1']:.6f}",
                    f"{metrics['accuracy_at_3']:.6f}",
                    f"{metrics['mrr']:.6f}",
                    f"{metrics['port_accuracy_given_correct_top1']:.6f}",
                    f"{metrics['oracle_node_port_accuracy']:.6f}",
                    f"{metrics['top1_type_compatible_rate']:.6f}",
                ]
            )
            + "\n"
        )

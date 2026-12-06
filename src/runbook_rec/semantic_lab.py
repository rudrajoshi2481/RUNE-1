"""Semantic component probes for node-level metadata.

This module is intentionally separate from the trained recommenders. It tests
whether text embeddings over purpose/when-to-use/ports/parameters encode useful
semantic relationships before those fields are wired into the learning model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .embeddings import get_minilm_embedder
from .runbook import compatibility_score


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cosine01(value: float) -> float:
    return max(0.0, min(1.0, (float(value) + 1.0) / 2.0))


def node_text(node: dict[str, Any], *, mode: str = "rich") -> str:
    label = str(node.get("label") or node.get("id") or "")
    if mode == "label":
        return label
    parts = [
        label,
        str(node.get("purpose") or ""),
        str(node.get("when_to_use") or ""),
    ]
    if mode == "rich":
        parts.extend(str(port.get("meaning") or port.get("id") or "") for port in node.get("inputs") or [])
        parts.extend(str(port.get("meaning") or port.get("id") or "") for port in node.get("outputs") or [])
        parts.extend(str(param.get("meaning") or param.get("name") or "") for param in node.get("parameters") or [])
    parts.extend(str(tag) for tag in node.get("domain_tags") or [])
    parts.append(str(node.get("workflow_role") or ""))
    return " ".join(part for part in parts if part)


def port_text(port: dict[str, Any]) -> str:
    return " ".join(
        part for part in [str(port.get("id") or ""), str(port.get("meaning") or "")] if part
    )


def parameter_text(node: dict[str, Any], param: dict[str, Any]) -> str:
    return " ".join(
        part
        for part in [
            str(node.get("label") or ""),
            str(node.get("purpose") or ""),
            str(param.get("name") or ""),
            str(param.get("meaning") or ""),
            str(param.get("dtype") or ""),
        ]
        if part
    )


class SemanticProbe:
    """Zero-shot semantic probe over enriched dummy node metadata."""

    def __init__(self, nodes: Iterable[dict[str, Any]]) -> None:
        self.nodes = {str(node["id"]): dict(node) for node in nodes}
        self.embedder = get_minilm_embedder()
        self._vectors: dict[str, Any] = {}

    def vector(self, text: str):
        key = str(text or "")
        if key not in self._vectors:
            self._vectors[key] = self.embedder.embed([key])[0]
        return self._vectors[key]

    def similarity(self, left: str, right: str) -> float:
        return float(self.vector(left) @ self.vector(right))

    def node_similarity(self, left_id: str, right_id: str, *, mode: str = "rich") -> float:
        return self.similarity(node_text(self.nodes[left_id], mode=mode), node_text(self.nodes[right_id], mode=mode))

    def rank_nodes(self, query: str, *, mode: str = "rich", top_k: int | None = None) -> list[dict[str, Any]]:
        rows = []
        for node_id, node in self.nodes.items():
            raw = self.similarity(query, node_text(node, mode=mode))
            rows.append(
                {
                    "node": node_id,
                    "label": node.get("label") or node_id,
                    "raw_cosine": raw,
                    "score": cosine01(raw),
                }
            )
        rows.sort(key=lambda row: (-row["score"], row["node"]))
        return rows[:top_k] if top_k else rows

    def rank_parameters(self, query: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        rows = []
        for node_id, node in self.nodes.items():
            for param in node.get("parameters") or []:
                raw = self.similarity(query, parameter_text(node, param))
                rows.append(
                    {
                        "node": node_id,
                        "parameter": param.get("name"),
                        "meaning": param.get("meaning") or "",
                        "raw_cosine": raw,
                        "score": cosine01(raw),
                    }
                )
        rows.sort(key=lambda row: (-row["score"], row["node"], str(row["parameter"])))
        return rows[:top_k] if top_k else rows

    def best_port_contract(self, source_id: str, target_id: str) -> dict[str, Any]:
        source = self.nodes[source_id]
        target = self.nodes[target_id]
        best: dict[str, Any] = {
            "score": 0.0,
            "semantic": 0.0,
            "raw_cosine": -1.0,
            "dtype_score": 0.0,
            "source_port": None,
            "target_port": None,
        }
        for out in source.get("outputs") or []:
            for inn in target.get("inputs") or []:
                if inn.get("role") == "sink":
                    continue
                dtype_score = compatibility_score(str(out.get("dtype") or "any"), str(inn.get("dtype") or "any"))
                if dtype_score <= 0:
                    continue
                raw = self.similarity(port_text(out), port_text(inn))
                semantic = cosine01(raw)
                score = 0.70 * semantic + 0.30 * dtype_score
                if score > best["score"]:
                    best = {
                        "score": score,
                        "semantic": semantic,
                        "raw_cosine": raw,
                        "dtype_score": dtype_score,
                        "source_port": out.get("id"),
                        "target_port": inn.get("id"),
                    }
        return best

    def transition_score(self, source_id: str, target_id: str, query: str = "") -> dict[str, Any]:
        contract = self.best_port_contract(source_id, target_id)
        if contract["score"] <= 0:
            return {**contract, "intent": 0.0, "node_pair": 0.0, "score": 0.0}
        target = self.nodes[target_id]
        intent = cosine01(self.similarity(query, node_text(target, mode="purpose"))) if query else 0.5
        node_pair = cosine01(self.node_similarity(source_id, target_id, mode="purpose"))
        score = 0.55 * contract["score"] + 0.30 * intent + 0.15 * node_pair
        return {
            **contract,
            "intent": intent,
            "node_pair": node_pair,
            "score": score,
        }

    def rank_next(self, source_id: str, query: str = "", *, top_k: int | None = None) -> list[dict[str, Any]]:
        rows = []
        for target_id, target in self.nodes.items():
            if target_id == source_id:
                continue
            result = self.transition_score(source_id, target_id, query)
            if result["score"] <= 0:
                continue
            rows.append(
                {
                    "node": target_id,
                    "label": target.get("label") or target_id,
                    **result,
                }
            )
        rows.sort(key=lambda row: (-row["score"], row["node"]))
        return rows[:top_k] if top_k else rows


def rank_position(rows: list[dict[str, Any]], key: str, expected: str) -> int | None:
    for index, row in enumerate(rows, start=1):
        if row.get(key) == expected:
            return index
    return None


def evaluate_node_queries(probe: SemanticProbe, queries: list[dict[str, str]]) -> dict[str, Any]:
    modes: dict[str, list[dict[str, Any]]] = {"label": [], "rich": []}
    for row in queries:
        for mode in modes:
            ranking = probe.rank_nodes(row["query"], mode=mode)
            rank = rank_position(ranking, "node", row["expected"])
            modes[mode].append(
                {
                    **row,
                    "rank": rank,
                    "correct_top1": rank == 1,
                    "correct_top3": rank is not None and rank <= 3,
                    "reciprocal_rank": 1.0 / rank if rank else 0.0,
                    "top3": ranking[:3],
                }
            )
    result = {}
    for mode, rows in modes.items():
        n = len(rows)
        result[mode] = {
            "examples": n,
            "accuracy_at_1": sum(row["correct_top1"] for row in rows) / n if n else 0.0,
            "accuracy_at_3": sum(row["correct_top3"] for row in rows) / n if n else 0.0,
            "mrr": sum(row["reciprocal_rank"] for row in rows) / n if n else 0.0,
            "predictions": rows,
        }
    return result


def evaluate_parameter_queries(probe: SemanticProbe, queries: list[dict[str, str]]) -> dict[str, Any]:
    rows = []
    for row in queries:
        ranking = probe.rank_parameters(row["query"])
        rank = None
        for index, pred in enumerate(ranking, start=1):
            if pred["node"] == row["expected_node"] and pred["parameter"] == row["expected"]:
                rank = index
                break
        rows.append(
            {
                **row,
                "rank": rank,
                "correct_top1": rank == 1,
                "correct_top3": rank is not None and rank <= 3,
                "reciprocal_rank": 1.0 / rank if rank else 0.0,
                "top3": ranking[:3],
            }
        )
    n = len(rows)
    return {
        "examples": n,
        "accuracy_at_1": sum(row["correct_top1"] for row in rows) / n if n else 0.0,
        "accuracy_at_3": sum(row["correct_top3"] for row in rows) / n if n else 0.0,
        "mrr": sum(row["reciprocal_rank"] for row in rows) / n if n else 0.0,
        "predictions": rows,
    }


def evaluate_graph(probe: SemanticProbe, graph: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for edge in graph.get("edges") or []:
        ranking = probe.rank_next(edge["source"], edge.get("query") or "")
        rank = rank_position(ranking, "node", edge["target"])
        actual = probe.transition_score(edge["source"], edge["target"], edge.get("query") or "")
        rows.append(
            {
                **edge,
                "rank": rank,
                "correct_top1": rank == 1,
                "correct_top3": rank is not None and rank <= 3,
                "reciprocal_rank": 1.0 / rank if rank else 0.0,
                "actual": actual,
                "top3": ranking[:3],
            }
        )
    n = len(rows)
    positive_semantics = [row["actual"]["semantic"] for row in rows]
    positive_mean = sum(positive_semantics) / len(positive_semantics) if positive_semantics else 0.0

    def negative_group(key: str) -> tuple[list[dict[str, Any]], int]:
        negative_rows = []
        for pair in graph.get(key) or []:
            result = probe.best_port_contract(pair["source"], pair["target"])
            row = {**pair, **result, "below_positive_mean": result["semantic"] < positive_mean}
            if pair.get("reference_source"):
                reference = probe.best_port_contract(pair["reference_source"], pair["target"])
                row["reference_semantic"] = reference["semantic"]
                row["reference_gap"] = reference["semantic"] - result["semantic"]
                row["reference_preferred"] = row["reference_gap"] > 0
            negative_rows.append(row)
        return negative_rows, sum(row["below_positive_mean"] for row in negative_rows)

    negative_rows, negative_ok = negative_group("negative_pairs")
    hard_rows, hard_ok = negative_group("hard_negative_pairs")
    return {
        "examples": n,
        "accuracy_at_1": sum(row["correct_top1"] for row in rows) / n if n else 0.0,
        "accuracy_at_3": sum(row["correct_top3"] for row in rows) / n if n else 0.0,
        "mrr": sum(row["reciprocal_rank"] for row in rows) / n if n else 0.0,
        "positive_contract_semantic_mean": positive_mean,
        "negative_pairs": negative_rows,
        "negative_below_positive_mean": negative_ok,
        "negative_total": len(negative_rows),
        "hard_negative_pairs": hard_rows,
        "hard_negative_below_positive_mean": hard_ok,
        "hard_negative_total": len(hard_rows),
        "hard_negative_reference_preferred": sum(row.get("reference_preferred") is True for row in hard_rows),
        "hard_negative_reference_gap_mean": (
            sum(row.get("reference_gap") or 0.0 for row in hard_rows) / len(hard_rows) if hard_rows else 0.0
        ),
        "predictions": rows,
    }


def build_report(nodes_path: str | Path, intents_path: str | Path, graph_path: str | Path) -> dict[str, Any]:
    nodes = load_json(nodes_path)
    intents = load_json(intents_path)
    graph = load_json(graph_path)
    probe = SemanticProbe(nodes)
    report = {
        "nodes": len(nodes),
        "node_queries": evaluate_node_queries(probe, intents.get("node_queries") or []),
        "parameter_queries": evaluate_parameter_queries(probe, intents.get("parameter_queries") or []),
        "workflow_graph": evaluate_graph(probe, graph),
    }
    if intents.get("hard_node_queries"):
        report["hard_node_queries"] = evaluate_node_queries(probe, intents["hard_node_queries"])
    if intents.get("hard_parameter_queries"):
        report["hard_parameter_queries"] = evaluate_parameter_queries(probe, intents["hard_parameter_queries"])
    return report

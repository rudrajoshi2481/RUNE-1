"""Runbook parsing and preprocessing utilities.

This mirrors the parts of Sorcery Studio's format that matter for
recommendation: nodes, typed ports, and edges addressed as ``node.port``.
The parser is intentionally tolerant because Studio itself tolerates unknown
fields for forward compatibility.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class PortSpec:
    id: str
    dtype: str = "any"
    name: str = ""
    description: str = ""
    required: bool = False
    multi: bool = False
    role: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class NodeSpec:
    id: str
    kind: str
    ref: str
    label: str = ""
    origin: str = ""
    description: str = ""
    purpose: str = ""
    when_to_use: str = ""
    when_not_to_use: str = ""
    workflow_role: str = ""
    domain_tags: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    inputs: list[PortSpec] = field(default_factory=list)
    outputs: list[PortSpec] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def semantic_type(self) -> str:
        """Stable type identity used for learning.

        Custom/hub nodes are serialized with a generic runtime ref such as
        ``sys:script:bash``; their semantic identity is in ``origin``. Using
        ``ref`` alone would collapse every custom bash/python script into one
        meaningless type.
        """
        if self.origin.startswith("custom:"):
            return self.origin
        if self.ref == "sys:blueprint:runbook":
            path = self.params.get("path") or self.label
            if path:
                return f"{self.ref}:{path}"
        if self.ref.startswith("sys:script:"):
            function_name = self.params.get("function_name")
            if function_name:
                return f"{self.ref}:fn:{function_name}"
            code = self.params.get("code")
            if isinstance(code, str) and code.strip():
                digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]
                return f"{self.ref}:code:{digest}"
        return self.ref or "unknown"


@dataclass
class EdgeSpec:
    id: str
    source_node: str
    source_port: str
    target_node: str
    target_port: str
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunbookDoc:
    path: str
    runbook_id: str
    name: str
    nodes: list[NodeSpec]
    edges: list[EdgeSpec]
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def node_map(self) -> dict[str, NodeSpec]:
        return {n.id: n for n in self.nodes}


def split_port_ref(value: str) -> tuple[str, str] | None:
    if not isinstance(value, str) or "." not in value:
        return None
    node, port = value.split(".", 1)
    if not node or not port:
        return None
    return node, port


def _parse_port(raw: Any) -> PortSpec | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
        return None
    return PortSpec(
        id=raw["id"],
        dtype=str(raw.get("dtype") or raw.get("type") or "any"),
        name=str(raw.get("name") or raw["id"]),
        description=str(raw.get("description") or ""),
        required=raw.get("required") is True,
        multi=raw.get("multi") is True,
        role=str(raw.get("role") or ""),
        raw=raw,
    )


def _parse_node(raw: Any, index: int) -> NodeSpec:
    if not isinstance(raw, dict):
        raw = {}
    kind = raw.get("kind") if raw.get("kind") in {"tool", "script", "zone_input", "zone_output"} else "tool"
    semantic = raw.get("semantic") if isinstance(raw.get("semantic"), dict) else {}

    def semantic_value(key: str) -> str:
        return str(raw.get(key) or semantic.get(key) or "")

    tags = raw.get("domain_tags") or semantic.get("domain_tags") or []
    if not isinstance(tags, list):
        tags = [str(tags)] if tags else []
    return NodeSpec(
        id=str(raw.get("id") or f"n_auto{index}"),
        kind=kind,
        ref=str(raw.get("ref") or "unknown"),
        label=str(raw.get("label") or ""),
        origin=str(raw.get("origin") or ""),
        description=semantic_value("description"),
        purpose=semantic_value("purpose"),
        when_to_use=semantic_value("when_to_use"),
        when_not_to_use=semantic_value("when_not_to_use"),
        workflow_role=semantic_value("workflow_role"),
        domain_tags=[str(tag) for tag in tags],
        params=dict(raw.get("params") or {}),
        inputs=[p for p in (_parse_port(x) for x in raw.get("in") or []) if p],
        outputs=[p for p in (_parse_port(x) for x in raw.get("out") or []) if p],
        raw=raw,
    )


def _parse_edge(raw: Any, index: int) -> EdgeSpec | None:
    if not isinstance(raw, dict):
        return None
    src = split_port_ref(raw.get("from"))
    dst = split_port_ref(raw.get("to"))
    if not src or not dst:
        return None
    return EdgeSpec(
        id=str(raw.get("id") or f"e_auto{index}"),
        source_node=src[0],
        source_port=src[1],
        target_node=dst[0],
        target_port=dst[1],
        raw=raw,
    )


def parse_runbook(path: str | Path) -> RunbookDoc:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: runbook is not a JSON object")
    return RunbookDoc(
        path=str(path),
        runbook_id=str(raw.get("id") or path.stem),
        name=str(raw.get("name") or path.stem),
        nodes=[_parse_node(n, i) for i, n in enumerate(raw.get("nodes") or [])],
        edges=[e for e in (_parse_edge(x, i) for i, x in enumerate(raw.get("edges") or [])) if e],
        raw=raw,
    )


def load_corpus(paths: Iterable[str | Path]) -> list[RunbookDoc]:
    files: list[Path] = []
    for item in paths:
        path = Path(item)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.runbook")))
        elif path.is_file():
            files.append(path)
    if not files:
        raise FileNotFoundError("no .runbook files found in the supplied paths")
    return [parse_runbook(path) for path in files]


def is_constant_node(node: NodeSpec) -> bool:
    # sys:data:* nodes are literal/configuration carriers. They matter for
    # execution, but treating them as workflow operations makes next-node
    # statistics mostly "string constant feeds everything".
    return node.ref.startswith("sys:data:")


def _port_map(ports: list[PortSpec]) -> dict[str, PortSpec]:
    return {p.id: p for p in ports}


def extract_transitions(
    doc: RunbookDoc,
    *,
    include_constants: bool = False,
) -> list[dict[str, Any]]:
    """Extract edge-level supervised examples from one runbook."""
    nodes = doc.node_map
    rows: list[dict[str, Any]] = []
    for edge in doc.edges:
        src = nodes.get(edge.source_node)
        dst = nodes.get(edge.target_node)
        if not src or not dst:
            continue
        if not include_constants and (is_constant_node(src) or is_constant_node(dst)):
            continue
        src_port = _port_map(src.outputs).get(edge.source_port)
        dst_port = _port_map(dst.inputs).get(edge.target_port)
        src_dtype = src_port.dtype if src_port else "any"
        dst_dtype = dst_port.dtype if dst_port else "any"
        rows.append(
            {
                "runbook_path": doc.path,
                "runbook_id": doc.runbook_id,
                "runbook_name": doc.name,
                "edge_id": edge.id,
                "source_instance": src.id,
                "target_instance": dst.id,
                "source_type": src.semantic_type,
                "target_type": dst.semantic_type,
                "source_label": src.label or src.semantic_type,
                "target_label": dst.label or dst.semantic_type,
                "source_ref": src.ref,
                "target_ref": dst.ref,
                "source_kind": src.kind,
                "target_kind": dst.kind,
                "source_port": edge.source_port,
                "target_port": edge.target_port,
                "source_dtype": src_dtype,
                "target_dtype": dst_dtype,
                "dtypes_compatible": compatible(src_dtype, dst_dtype),
            }
        )
    return rows


def corpus_transitions(
    docs: Iterable[RunbookDoc],
    *,
    include_constants: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for doc in docs:
        rows.extend(extract_transitions(doc, include_constants=include_constants))
    return rows


def graph_records(docs: Iterable[RunbookDoc]) -> list[dict[str, Any]]:
    """Serialize complete graphs for future GNN/sequence models.

    Unlike transition extraction, this preserves literal nodes. They are part
    of the true canvas context even when they are excluded from operation-only
    supervised edge examples.
    """
    records: list[dict[str, Any]] = []
    for doc in docs:
        nodes = []
        for node in doc.nodes:
            nodes.append(
                {
                    "instance_id": node.id,
                    "type": node.semantic_type,
                    "label": node.label,
                    "kind": node.kind,
                    "ref": node.ref,
                    "origin": node.origin,
                    "is_constant": is_constant_node(node),
                    "inputs": [port_record(p) for p in node.inputs],
                    "outputs": [port_record(p) for p in node.outputs],
                }
            )
        edges = []
        node_map = doc.node_map
        for edge in doc.edges:
            src = node_map.get(edge.source_node)
            dst = node_map.get(edge.target_node)
            edges.append(
                {
                    "id": edge.id,
                    "source_instance": edge.source_node,
                    "source_port": edge.source_port,
                    "target_instance": edge.target_node,
                    "target_port": edge.target_port,
                    "source_type": src.semantic_type if src else None,
                    "target_type": dst.semantic_type if dst else None,
                }
            )
        records.append(
            {
                "runbook_path": doc.path,
                "runbook_id": doc.runbook_id,
                "runbook_name": doc.name,
                "nodes": nodes,
                "edges": edges,
            }
        )
    return records


def port_record(port: PortSpec) -> dict[str, Any]:
    return {
        "id": port.id,
        "name": port.name,
        "dtype": port.dtype,
        "description": port.description,
        "required": port.required,
        "multi": port.multi,
        "role": port.role,
    }


def compatible(out_dtype: str, inn_dtype: str) -> bool:
    """Python port of Studio's frontend dtype compatibility rule."""
    out = out_dtype or "any"
    inn = inn_dtype or "any"
    if out == "any" or inn == "any" or out == inn:
        return True
    if (out == "int" and inn == "float") or (out == "float" and inn == "int"):
        return True
    if out.startswith("file:") and inn in {"file", "string"}:
        return True
    if out == "file" and inn == "string":
        return True
    if out == "string" and (inn == "file" or inn.startswith("file:")):
        return True
    if out == "molecule" and inn == "string":
        return True
    if out == "string" and inn == "molecule":
        return True
    if out == "score" and inn == "dict":
        return True
    if out == "dict" and inn == "score":
        return True
    return False


def compatibility_score(out_dtype: str, inn_dtype: str) -> float:
    if not compatible(out_dtype, inn_dtype):
        return 0.0
    if out_dtype == inn_dtype:
        return 1.0
    if out_dtype.startswith("file:") and inn_dtype == out_dtype:
        return 1.0
    return 0.6


def build_registry(
    docs: Iterable[RunbookDoc],
    *,
    include_constants: bool = False,
) -> dict[str, dict[str, Any]]:
    """Infer a node registry from observed runbook instances.

    This is a bootstrap artifact, not a replacement for the eventual Sorcery
    Hub manifest. Once Hub export exists, this function should be replaced by
    the canonical registry rather than instance inference.
    """
    registry: dict[str, dict[str, Any]] = {}
    labels: dict[str, Counter[str]] = {}
    kinds: dict[str, Counter[str]] = {}
    refs: dict[str, Counter[str]] = {}

    for doc in docs:
        for node in doc.nodes:
            if not include_constants and is_constant_node(node):
                continue
            key = node.semantic_type
            if key not in registry:
                registry[key] = {
                    "type": key,
                    "label": node.label or key,
                    "kind": node.kind,
                    "ref": node.ref,
                    "origin": node.origin,
                    "inputs": {},
                    "outputs": {},
                    "instances": 0,
                    "description": "",
                    "purpose": "",
                    "when_to_use": "",
                    "when_not_to_use": "",
                    "workflow_role": "",
                    "domain_tags": [],
                    "text": "",
                    "embedding_text": "",
                }
                labels[key] = Counter()
                kinds[key] = Counter()
                refs[key] = Counter()
            entry = registry[key]
            entry["instances"] += 1
            labels[key][node.label or key] += 1
            kinds[key][node.kind] += 1
            refs[key][node.ref] += 1
            for field_name in ("description", "purpose", "when_to_use", "when_not_to_use", "workflow_role"):
                if not entry.get(field_name) and getattr(node, field_name):
                    entry[field_name] = getattr(node, field_name)
            if node.domain_tags:
                entry["domain_tags"] = sorted(set(entry.get("domain_tags") or []) | set(node.domain_tags))

            for direction, ports in (("inputs", node.inputs), ("outputs", node.outputs)):
                merged = entry[direction]
                for port in ports:
                    if port.id not in merged:
                        merged[port.id] = {
                            "id": port.id,
                            "name": port.name or port.id,
                            "dtype": port.dtype,
                            "description": port.description,
                            "required": port.required,
                            "multi": port.multi,
                            "role": port.role,
                            "instances": 1,
                        }
                    else:
                        merged[port.id]["instances"] += 1
                        if not merged[port.id].get("description") and port.description:
                            merged[port.id]["description"] = port.description

    for key, entry in registry.items():
        if labels[key]:
            entry["label"] = labels[key].most_common(1)[0][0]
        if kinds[key]:
            entry["kind"] = kinds[key].most_common(1)[0][0]
        if refs[key]:
            entry["ref"] = refs[key].most_common(1)[0][0]
        entry["input_ports"] = sorted(entry.pop("inputs").values(), key=lambda p: p["id"])
        entry["output_ports"] = sorted(entry.pop("outputs").values(), key=lambda p: p["id"])
        semantic_node_parts = [
            entry["label"],
            entry.get("description") or "",
            entry.get("purpose") or "",
            entry.get("when_to_use") or "",
            entry.get("when_not_to_use") or "",
            entry.get("workflow_role") or "",
            " ".join(entry.get("domain_tags") or []),
        ]
        text_parts = [entry["label"], key, *semantic_node_parts[1:]]
        semantic_parts = semantic_node_parts
        for port in entry["input_ports"] + entry["output_ports"]:
            port_parts = [port.get("id") or "", port.get("name") or "", port.get("description") or ""]
            text_parts.extend(port_parts)
            semantic_parts.extend(port_parts)
        entry["text"] = " ".join(part for part in text_parts if part)
        entry["embedding_text"] = " ".join(part for part in semantic_parts if part)
    return registry


def corpus_stats(docs: list[RunbookDoc], transitions: list[dict[str, Any]], registry: dict[str, Any]) -> dict[str, Any]:
    unique_pairs = {(r["source_type"], r["target_type"]) for r in transitions}
    return {
        "runbooks": len(docs),
        "nodes_total": sum(len(d.nodes) for d in docs),
        "edges_total": sum(len(d.edges) for d in docs),
        "operation_transitions": len(transitions),
        "unique_type_pairs": len(unique_pairs),
        "registry_nodes": len(registry),
        "runbook_files": [d.path for d in docs],
    }

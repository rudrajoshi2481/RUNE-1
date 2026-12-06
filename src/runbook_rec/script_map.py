"""Map inline script nodes back to the hub catalog nodes they copy.

Investigation of the imported corpus showed that many `sys:script:python` nodes
are verbatim copies of hub catalog node code embedded inline in the runbook.
Treating them as separate types fragments transition statistics and hides the
authored catalog metadata we actually have.

Matching evidence, in priority order:

1. exact source-code hash — certain
2. exact ``def`` function name matching a hub ``function_name`` — strong
3. node label matching a *unique* hub title — good

A script type is remapped only when every instance carrying that type agrees
on the same catalog target; conflicting evidence leaves the type unmapped.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from typing import Any

_DEF_RE = re.compile(r"def (\w+)\s*\(")


def _code_hash(code: str) -> str:
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


def _hub_indexes(hub_nodes: dict[str, dict[str, Any]]) -> tuple[dict, dict, dict]:
    by_hash: dict[str, str] = {}
    by_fn: dict[str, str] = {}
    titles = Counter(str(n.get("title") or "") for n in hub_nodes.values())
    by_title: dict[str, str] = {}
    for node_type, node in hub_nodes.items():
        code = str(node.get("source_code") or "").strip()
        if code:
            by_hash.setdefault(_code_hash(code), node_type)
        fn = str(node.get("function_name") or "")
        if fn:
            by_fn.setdefault(fn, node_type)
        title = str(node.get("title") or "")
        if title and titles[title] == 1:
            by_title[title] = node_type
    return by_hash, by_fn, by_title


def _port_names(ports: Any) -> set[str]:
    names = set()
    for port in ports or []:
        if isinstance(port, dict):
            for key in ("id", "name"):
                value = str(port.get(key) or "")
                if value:
                    names.add(value)
        else:
            value = str(getattr(port, "id", "") or getattr(port, "name", "") or "")
            if value:
                names.add(value)
    return names


def _hub_port_names(node: dict[str, Any], field: str) -> set[str]:
    return _port_names(node.get(field) or [])


def port_contract_overlap(node: Any, hub_node: dict[str, Any]) -> float:
    """Fraction of the hub node's declared ports also present on the script node.

    Name equality is not enough: investigation showed inline scripts sharing a
    function name with a catalog node often have disjoint port contracts —
    they are reimplementations, not copies. The port contract is the node's
    structural interface, so agreement is strong evidence of identity.
    """
    node_in = _port_names(getattr(node, "inputs", None) or (getattr(node, "raw", {}) or {}).get("in"))
    node_out = _port_names(getattr(node, "outputs", None) or (getattr(node, "raw", {}) or {}).get("out"))

    def _matched(hub_ports: Any, node_names: set[str]) -> tuple[int, int]:
        ports = [p for p in (hub_ports or []) if isinstance(p, dict)]
        hits = 0
        for port in ports:
            candidates = {str(port.get("id") or ""), str(port.get("name") or "")} - {""}
            if candidates & node_names:
                hits += 1
        return hits, len(ports)

    in_hits, in_total = _matched(hub_node.get("inputs"), node_in)
    out_hits, out_total = _matched(hub_node.get("outputs"), node_out)
    total = in_total + out_total
    if not total:
        return 0.0
    return (in_hits + out_hits) / total


def match_script_node(node: Any, by_hash: dict, by_fn: dict, by_title: dict, hub_nodes: dict | None = None) -> str | None:
    """Return the catalog node type a single script node copies, if verifiable."""
    params = getattr(node, "params", None) or {}
    code = str(params.get("code") or "").strip()
    if code:
        digest = _code_hash(code)
        if digest in by_hash:
            return by_hash[digest]
    hub_nodes = hub_nodes or {}

    def _contract_ok(node_type: str) -> bool:
        hub_node = hub_nodes.get(node_type)
        if hub_node is None:
            return False
        return port_contract_overlap(node, hub_node) >= 0.4

    if code:
        match = _DEF_RE.search(code)
        if match and match.group(1) in by_fn and _contract_ok(by_fn[match.group(1)]):
            return by_fn[match.group(1)]
    label = str(getattr(node, "label", "") or "")
    if label and label in by_title and _contract_ok(by_title[label]):
        return by_title[label]
    return None


def build_script_catalog_mapping(
    docs: list[Any],
    hub_nodes: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Build {script_type: catalog_type} for consistently-mapped script types."""
    by_hash, by_fn, by_title = _hub_indexes(hub_nodes)
    votes: dict[str, list[str | None]] = defaultdict(list)
    for doc in docs:
        for node in doc.nodes:
            node_type = node.semantic_type
            if not node_type.startswith("sys:script:"):
                continue
            votes[node_type].append(match_script_node(node, by_hash, by_fn, by_title, hub_nodes))
    mapping: dict[str, str] = {}
    for script_type, targets in votes.items():
        unique = set(targets)
        unique.discard(None)
        if len(unique) == 1 and len(set(targets)) == 1:
            mapping[script_type] = next(iter(unique))
    return mapping


def _merge_observed_entry(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Merge two runbook-observed registry entries for the same logical node."""
    merged = dict(base)
    merged["instances"] = int(base.get("instances") or 0) + int(extra.get("instances") or 0)
    for field in ("label", "description", "purpose", "when_to_use", "workflow_role"):
        if len(str(extra.get(field) or "")) > len(str(merged.get(field) or "")):
            merged[field] = extra[field]
    merged["domain_tags"] = sorted(set(base.get("domain_tags") or []) | set(extra.get("domain_tags") or []))
    for port_field in ("input_ports", "output_ports"):
        by_id: dict[str, dict] = {}
        for port in (base.get(port_field) or []) + (extra.get(port_field) or []):
            port_id = str(port.get("id") or "")
            if port_id in by_id:
                by_id[port_id]["instances"] = int(by_id[port_id].get("instances") or 0) + int(port.get("instances") or 0)
                if not by_id[port_id].get("description") and port.get("description"):
                    by_id[port_id]["description"] = port["description"]
            else:
                by_id[port_id] = dict(port)
        merged[port_field] = sorted(by_id.values(), key=lambda p: str(p.get("id") or ""))
    parts = [
        str(merged.get("label") or ""),
        str(merged.get("description") or ""),
        " ".join(merged.get("domain_tags") or []),
    ]
    merged["embedding_text"] = " ".join(part for part in parts if part)
    merged["text"] = merged["embedding_text"]
    return merged


def apply_type_mapping(
    transitions: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    graphs: list[dict[str, Any]],
    mapping: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Rewrite types everywhere and merge registry entries for mapped types."""
    if not mapping:
        return transitions, registry, graphs

    new_transitions = []
    for row in transitions:
        row = dict(row)
        row["source_type"] = mapping.get(row["source_type"], row["source_type"])
        row["target_type"] = mapping.get(row["target_type"], row["target_type"])
        new_transitions.append(row)

    new_registry: dict[str, dict[str, Any]] = {}
    for node_type, entry in registry.items():
        target = mapping.get(node_type, node_type)
        if target in new_registry:
            new_registry[target] = _merge_observed_entry(new_registry[target], entry)
        else:
            new_entry = dict(entry)
            new_entry["type"] = target
            new_registry[target] = new_entry

    new_graphs = []
    for graph in graphs:
        graph = dict(graph)
        graph["nodes"] = [
            {**node, "type": mapping.get(node.get("type"), node.get("type"))}
            for node in graph.get("nodes") or []
        ]
        graph["edges"] = [
            {
                **edge,
                "source_type": mapping.get(edge.get("source_type"), edge.get("source_type")),
                "target_type": mapping.get(edge.get("target_type"), edge.get("target_type")),
            }
            for edge in graph.get("edges") or []
        ]
        new_graphs.append(graph)
    return new_transitions, new_registry, new_graphs

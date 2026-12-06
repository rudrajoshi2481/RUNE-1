"""Import Sorcery Studio's installed custom-node catalog.

Studio stores installed node packs in the per-user SQLite settings table. This
module reads that catalog read-only and normalizes it into the registry shape
used by the recommender. It is separate from runbook extraction: runbooks tell
us how nodes are used; the catalog tells us what nodes exist.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def load_studio_custom_nodes(db_path: str | Path) -> dict[str, dict[str, Any]]:
    """Read installed custom node entries from a Studio user database."""
    path = Path(db_path)
    uri = f"file:{path}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        row = con.execute(
            "SELECT value FROM settings WHERE scope='user' AND key='custom_nodes'"
        ).fetchone()
    finally:
        con.close()
    if not row:
        return {}
    value = json.loads(row[0])
    return value if isinstance(value, dict) else {}


def studio_node_type(node: dict[str, Any]) -> str:
    node_id = str(node.get("node_id") or node.get("ref") or "")
    if not node_id:
        return ""
    return node_id if ":" in node_id else f"custom:{node_id}"


def studio_registry_entry(node: dict[str, Any]) -> dict[str, Any]:
    """Normalize one Studio hub/custom node into recommender registry shape."""
    node_type = studio_node_type(node)
    input_ports = [_port(port) for port in (node.get("in") or node.get("inputs") or [])]
    output_ports = [_port(port) for port in (node.get("out") or node.get("outputs") or [])]
    label = str(node.get("title") or node.get("function_name") or node_type)
    description = str(node.get("description") or "")
    tags = sorted(str(tag) for tag in (node.get("tags") or []))
    params = node.get("params") or {}
    param_text = " ".join(sorted(str(key) for key in params)) if isinstance(params, dict) else ""
    semantic_parts = [
        label,
        description,
        str(node.get("pack") or ""),
        str(node.get("category") or ""),
        " ".join(tags),
        param_text,
    ]
    for port in input_ports + output_ports:
        semantic_parts.extend([str(port.get("id") or ""), str(port.get("name") or ""), str(port.get("description") or "")])
    embedding_text = " ".join(part for part in semantic_parts if part)
    return {
        "type": node_type,
        "label": label,
        "kind": str(node.get("kind") or "custom"),
        "ref": str(node.get("ref") or node.get("node_id") or node_type),
        "origin": "studio_catalog",
        "input_ports": input_ports,
        "output_ports": output_ports,
        "instances": 0,
        "description": description,
        "purpose": description,
        "when_to_use": "",
        "when_not_to_use": "",
        "workflow_role": "",
        "domain_tags": tags,
        "pack": str(node.get("pack") or ""),
        "language": str(node.get("language") or ""),
        "function_name": str(node.get("function_name") or ""),
        "text": embedding_text,
        "embedding_text": embedding_text,
    }


def studio_registry(nodes: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    registry = {}
    for node in nodes.values():
        entry = studio_registry_entry(node)
        if entry["type"]:
            registry[entry["type"]] = entry
    return registry


def merge_registry(
    observed: dict[str, dict[str, Any]],
    catalog: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Merge runbook-observed nodes with catalog nodes.

    Catalog metadata wins for descriptive fields because it is authored;
    runbook extraction wins for usage counts and observed port instances.
    Nodes present only in the catalog are retained with `instances=0`, making
    them available for cold-start semantic ranking.
    """
    merged = {key: dict(value) for key, value in observed.items()}
    for key, catalog_entry in catalog.items():
        if key not in merged:
            merged[key] = catalog_entry
            continue
        current = merged[key]
        instances = current.get("instances", 0)
        for field in (
            "label", "kind", "ref", "description", "purpose", "when_to_use",
            "when_not_to_use", "workflow_role", "pack", "language", "function_name",
        ):
            if catalog_entry.get(field):
                current[field] = catalog_entry[field]
        current["domain_tags"] = sorted(set(current.get("domain_tags") or []) | set(catalog_entry.get("domain_tags") or []))
        current["input_ports"] = _merge_ports(current.get("input_ports") or [], catalog_entry.get("input_ports") or [])
        current["output_ports"] = _merge_ports(current.get("output_ports") or [], catalog_entry.get("output_ports") or [])
        current["instances"] = instances
        parts = [
            str(current.get("label") or key),
            str(current.get("description") or ""),
            str(current.get("purpose") or ""),
            str(current.get("pack") or ""),
            " ".join(current.get("domain_tags") or []),
        ]
        for port in current["input_ports"] + current["output_ports"]:
            parts.extend([str(port.get("id") or ""), str(port.get("name") or ""), str(port.get("description") or "")])
        current["embedding_text"] = " ".join(part for part in parts if part)
        current["text"] = current["embedding_text"]
    return merged


def load_studio_registry(db_path: str | Path) -> dict[str, dict[str, Any]]:
    return studio_registry(load_studio_custom_nodes(db_path))


def _port(port: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(port.get("id") or port.get("name") or ""),
        "name": str(port.get("name") or port.get("id") or ""),
        "dtype": str(port.get("dtype") or port.get("type") or "any"),
        "description": str(port.get("description") or ""),
        "required": bool(port.get("required", False)),
        "multi": bool(port.get("multi", False)),
        "role": str(port.get("role") or "data"),
        "instances": int(port.get("instances") or 0),
    }


def _merge_ports(observed: list[dict[str, Any]], authored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(port.get("id") or ""): dict(port) for port in observed}
    for authored_port in authored:
        port_id = str(authored_port.get("id") or "")
        if not port_id:
            continue
        if port_id not in by_id:
            by_id[port_id] = dict(authored_port)
            continue
        current = by_id[port_id]
        instances = current.get("instances", 0)
        for field in ("name", "dtype", "description", "role"):
            if authored_port.get(field):
                current[field] = authored_port[field]
        current["instances"] = instances
    return sorted(by_id.values(), key=lambda port: str(port.get("id") or ""))

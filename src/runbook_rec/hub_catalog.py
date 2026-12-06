"""Load a downloaded extension-hub package dump into a node registry.

`download_hub_catalog.py` writes one JSON per pack under a directory:

    <dir>/<owner>__<name>.json    {"pack": {...}, "nodes": [...]}

Hub nodes carry authored metadata — title, description, tags, typed inputs and
outputs — which is exactly what cold-start semantic ranking needs. Some hub
nodes have a null `node_id` (the registry assigns one at install time); those
get a deterministic synthetic id so they are still usable catalog entries.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .studio_catalog import studio_registry_entry


def _node_type(node: dict[str, Any], pack_id: str) -> str:
    node_id = node.get("node_id")
    if node_id:
        node_id = str(node_id)
        return node_id if ":" in node_id else f"custom:{node_id}"
    fn = str(node.get("function_name") or node.get("title") or "unnamed")
    digest = hashlib.sha1(f"{pack_id}/{fn}".encode()).hexdigest()[:8]
    return f"custom:hub_{digest}"


def load_hub_packages(packages_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Return {node_type: raw_hub_node} for every node in every pack dump."""
    directory = Path(packages_dir)
    nodes: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*__*.json")):
        payload = json.loads(path.read_text())
        pack_id = str((payload.get("pack") or {}).get("id") or path.stem)
        for node in payload.get("nodes") or []:
            node_type = _node_type(node, pack_id)
            node = dict(node)
            node["node_id"] = node_type.split(":", 1)[1] if ":" in node_type else node_type
            node["pack"] = pack_id
            nodes[node_type] = node
    return nodes


def hub_registry(packages_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Normalize all hub nodes into recommender registry shape."""
    registry: dict[str, dict[str, Any]] = {}
    for node_type, node in load_hub_packages(packages_dir).items():
        entry = studio_registry_entry(node)
        entry["type"] = node_type
        entry["origin"] = "hub_catalog"
        registry[node_type] = entry
    return registry


def hub_index(packages_dir: str | Path) -> dict[str, Any]:
    path = Path(packages_dir) / "index.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def filter_used_packages(
    catalog: dict[str, dict[str, Any]],
    observed_types: set[str],
) -> dict[str, dict[str, Any]]:
    """Keep only hub nodes whose pack has at least one node in `observed_types`.

    This simulates a realistic deployment: a scientist's Studio has the packs
    their domain requires installed, not the entire hub. Nodes in those packs
    that never appear in the data are retained — they are the legitimate
    cold-start candidates. Nodes from never-used packs are dropped as noise.
    """
    used_packs = {
        str(entry.get("pack") or "")
        for node_type, entry in catalog.items()
        if node_type in observed_types and entry.get("pack")
    }
    return {
        node_type: entry
        for node_type, entry in catalog.items()
        if str(entry.get("pack") or "") in used_packs
    }

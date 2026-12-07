#!/usr/bin/env python3
"""Generate validated RDKit workflow runbooks from a Sorcery node pack.

The generated corpus is synthetic training data: useful for scale/benchmark
work, not a substitute for real scientist-authored runbooks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_PACK = "/home/rudra/.sorcery/users/f3b8357e02c84390/workspace/rdkit.json"
DEFAULT_STUDIO = "/home/rudra/Desktop/sorcery/Bioinformatics-Studio/backend"

# Validated node ids from rdkit.json. The templates are deliberately
# chemistry-shaped rather than random type-compatible wiring.
TEMPLATES: list[dict[str, Any]] = [
    {
        "name": "read_similarity_write",
        "nodes": {"read": "node_0fbab288", "sim": "node_adae916c", "write": "node_8736ba60"},
        "edges": [
            ("read", "smiles_list", "sim", "smiles_list"),
            ("sim", "hits", "write", "records"),
        ],
        "constants": [
            ("read_file", "data/molecules.sdf", "read", "file_path"),
            ("query", "CCO", "sim", "query_smiles"),
            ("out", "out/similarity_hits.sdf", "write", "output_path"),
        ],
    },
    {
        "name": "read_cluster_matrix_grid",
        "nodes": {"read": "node_0fbab288", "cluster": "node_7b949314", "matrix": "node_04b1b6ca", "grid": "node_bd0d8fb9"},
        "edges": [
            ("read", "smiles_list", "cluster", "smiles_list"),
            ("read", "smiles_list", "matrix", "smiles_list"),
            ("read", "smiles_list", "grid", "smiles_list"),
        ],
        "constants": [
            ("read_file", "data/molecules.sdf", "read", "file_path"),
            ("out", "out/molecule_grid.png", "grid", "output_path"),
        ],
    },
    {
        "name": "read_substructure_write",
        "nodes": {"read": "node_0fbab288", "sub": "node_974d02f3", "write": "node_8736ba60"},
        "edges": [
            ("read", "smiles_list", "sub", "smiles_list"),
            ("sub", "matches", "write", "records"),
        ],
        "constants": [
            ("read_file", "data/molecules.sdf", "read", "file_path"),
            ("smarts", "c1ccccc1", "sub", "smarts"),
            ("out", "out/substructure_matches.sdf", "write", "output_path"),
        ],
    },
    {
        "name": "read_mcs_then_substructure",
        "nodes": {"read": "node_0fbab288", "mcs": "node_0245e941", "sub": "node_974d02f3", "write": "node_8736ba60"},
        "edges": [
            ("read", "smiles_list", "mcs", "smiles_list"),
            ("read", "smiles_list", "sub", "smiles_list"),
            ("mcs", "smarts", "sub", "smarts"),
            ("sub", "matches", "write", "records"),
        ],
        "constants": [
            ("read_file", "data/molecules.sdf", "read", "file_path"),
            ("out", "out/mcs_matches.sdf", "write", "output_path"),
        ],
    },
    {
        "name": "single_standardize_descriptors",
        "nodes": {"parse": "node_e8ca61f1", "standard": "node_50fc5483", "desc": "node_efee1fb2", "qed": "node_4636bf69", "hash": "node_7ede0ef6"},
        "edges": [
            ("parse", "smiles", "standard", "smiles"),
            ("standard", "smiles", "desc", "smiles"),
            ("standard", "smiles", "qed", "smiles"),
            ("standard", "smiles", "hash", "smiles"),
        ],
        "constants": [("smiles", "CCO", "parse", "smiles")],
    },
    {
        "name": "single_scaffold_fingerprint",
        "nodes": {"parse": "node_e8ca61f1", "standard": "node_50fc5483", "scaffold": "node_d674c455", "fp": "node_9a9b1159"},
        "edges": [
            ("parse", "smiles", "standard", "smiles"),
            ("standard", "smiles", "scaffold", "smiles"),
            ("standard", "smiles", "fp", "smiles"),
        ],
        "constants": [("smiles", "c1ccccc1", "parse", "smiles")],
    },
    {
        "name": "single_conformer_ngl",
        "nodes": {"parse": "node_e8ca61f1", "standard": "node_50fc5483", "conf": "node_ad1a2778", "ngl": "node_b4e7c2a1"},
        "edges": [
            ("parse", "smiles", "standard", "smiles"),
            ("standard", "smiles", "conf", "smiles"),
            ("conf", "molblock_3d", "ngl", "molblock_3d"),
        ],
        "constants": [
            ("smiles", "CCO", "parse", "smiles"),
            ("out", "out/conformer.sdf", "ngl", "output_path"),
        ],
    },
    {
        "name": "single_tautomer_descriptors",
        "nodes": {"parse": "node_e8ca61f1", "taut": "node_ace29388", "desc": "node_efee1fb2"},
        "edges": [
            ("parse", "smiles", "taut", "smiles"),
            ("taut", "canonical_tautomer", "desc", "smiles"),
        ],
        "constants": [("smiles", "CC(=O)C", "parse", "smiles")],
    },
    {
        "name": "single_fragment_brics_grid",
        "nodes": {"parse": "node_e8ca61f1", "frag": "node_e1616c3d", "brics": "node_60fdd9cf", "grid": "node_bd0d8fb9"},
        "edges": [
            ("parse", "smiles", "frag", "smiles"),
            ("frag", "fragments", "brics", "fragment_smiles"),
            ("brics", "products", "grid", "smiles_list"),
        ],
        "constants": [
            ("smiles", "c1ccccc1CCO", "parse", "smiles"),
            ("out", "out/brics_grid.png", "grid", "output_path"),
        ],
    },
    {
        "name": "single_filter_hydrogen_charge",
        "nodes": {"parse": "node_e8ca61f1", "standard": "node_50fc5483", "filter": "node_2c13c464", "hyd": "node_e3c0dae9", "charge": "node_120e29b7"},
        "edges": [
            ("parse", "smiles", "standard", "smiles"),
            ("standard", "smiles", "filter", "smiles"),
            ("standard", "smiles", "hyd", "smiles"),
            ("hyd", "smiles", "charge", "smiles"),
        ],
        "constants": [("smiles", "CCO", "parse", "smiles")],
    },
    {
        "name": "single_draw_and_features",
        "nodes": {"parse": "node_e8ca61f1", "draw": "node_fcadb939", "features": "node_a8f1fda0"},
        "edges": [
            ("parse", "smiles", "draw", "smiles"),
            ("parse", "smiles", "features", "smiles"),
        ],
        "constants": [
            ("smiles", "c1ccccc1O", "parse", "smiles"),
            ("out", "out/molecule.png", "draw", "output_path"),
        ],
    },    {
        "name": "single_convert_format_standardize",
        "nodes": {"parse": "node_e8ca61f1", "convert": "node_4f140115", "standard": "node_50fc5483", "desc": "node_efee1fb2"},
        "edges": [
            ("parse", "inchi", "convert", "molecule"),
            ("convert", "smiles", "standard", "smiles"),
            ("standard", "smiles", "desc", "smiles"),
        ],
        "constants": [("smiles", "CCO", "parse", "smiles")],
    },
    {
        "name": "single_stereoisomer_grid",
        "nodes": {"parse": "node_e8ca61f1", "stereo": "node_8e76523c", "grid": "node_bd0d8fb9"},
        "edges": [
            ("parse", "smiles", "stereo", "smiles"),
            ("stereo", "stereoisomers", "grid", "smiles_list"),
        ],
        "constants": [
            ("smiles", "CC(O)C", "parse", "smiles"),
            ("out", "out/stereoisomers.png", "grid", "output_path"),
        ],
    },
    {
        "name": "single_3d_descriptors_ngl",
        "nodes": {"parse": "node_e8ca61f1", "desc3d": "node_ef3ecab5", "ngl": "node_b4e7c2a1"},
        "edges": [
            ("parse", "smiles", "desc3d", "smiles"),
            ("desc3d", "molblock_3d", "ngl", "molblock_3d"),
        ],
        "constants": [
            ("smiles", "CCO", "parse", "smiles"),
            ("out", "out/descriptors_3d.sdf", "ngl", "output_path"),
        ],
    },
    {
        "name": "read_reaction_products_grid",
        "nodes": {"read": "node_0fbab288", "reaction": "node_37cec389", "grid": "node_bd0d8fb9", "write": "node_8736ba60"},
        "edges": [
            ("read", "smiles_list", "reaction", "reactant_smiles"),
            ("reaction", "products", "grid", "smiles_list"),
            ("reaction", "products", "write", "records"),
        ],
        "constants": [
            ("read_file", "data/reactants.smi", "read", "file_path"),
            ("reaction", "[C:1][OH:2]>>[C:1][O:2]", "reaction", "reaction_smarts"),
            ("out_grid", "out/reaction_products.png", "grid", "output_path"),
            ("out_file", "out/reaction_products.sdf", "write", "output_path"),
        ],
    },
    {
        "name": "single_align_two_conformers",
        "nodes": {"parse": "node_e8ca61f1", "conf_ref": "node_ad1a2778", "conf_probe": "node_ad1a2778", "align": "node_7902217f", "ngl": "node_b4e7c2a1"},
        "edges": [
            ("parse", "smiles", "conf_ref", "smiles"),
            ("parse", "smiles", "conf_probe", "smiles"),
            ("conf_ref", "molblock_3d", "align", "reference"),
            ("conf_probe", "molblock_3d", "align", "probe"),
            ("align", "aligned_molblock", "ngl", "molblock_3d"),
        ],
        "constants": [
            ("smiles", "c1ccccc1", "parse", "smiles"),
            ("out", "out/aligned.sdf", "ngl", "output_path"),
        ],
    },
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", default=DEFAULT_PACK)
    parser.add_argument("--studio-backend", default=DEFAULT_STUDIO)
    parser.add_argument("--out", default="generated/rdkit")
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.studio_backend).resolve()))
    from app.orchestrator.nodepacks import validate_pack  # noqa: PLC0415

    specs = json.loads(Path(args.pack).read_text(encoding="utf-8"))
    report = validate_pack(specs)
    if not report.get("ok"):
        raise SystemExit(f"pack validation failed: {report.get('nodes')}")
    nodes = {entry["node_id"]: entry["node"] for entry in report["nodes"] if entry.get("ok")}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for index in range(args.count):
        template = TEMPLATES[index % len(TEMPLATES)]
        doc = instantiate_template(template, nodes, index)
        (out / f"{index:04d}_{template['name']}.runbook").write_text(
            json.dumps(doc, indent=2),
            encoding="utf-8",
        )

    registry = {
        node_id: {
            "title": node.get("label") or node_id,
            "description": node.get("description") or "",
            "inputs": node.get("in") or [],
            "outputs": node.get("out") or [],
            "tags": node.get("tags") or [],
        }
        for node_id, node in nodes.items()
    }
    (out / "validated_rdkit_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"validated nodes: {len(nodes)}")
    print(f"generated runbooks: {args.count}")
    print(f"output: {out}")
    return 0


def instantiate_template(template: dict[str, Any], definitions: dict[str, dict[str, Any]], index: int) -> dict[str, Any]:
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    instance_ids: dict[str, str] = {}

    for position, (alias, node_id) in enumerate(template["nodes"].items()):
        definition = dict(definitions[node_id])
        instance = f"n_{alias}"
        instance_ids[alias] = instance
        definition["id"] = instance
        definition["origin"] = f"custom:{node_id}"
        definition["ui"] = {"x": 260 * position, "y": 120 * (position % 3)}
        nodes.append(definition)

    constant_nodes = []
    for c_index, (name, value, target_alias, target_port) in enumerate(template.get("constants") or []):
        constant_id = f"c_{name}"
        constant_nodes.append(
            {
                "id": constant_id,
                "kind": "tool",
                "ref": "sys:data:string",
                "label": str(value),
                "params": {"value": str(value)},
                "in": [],
                "out": [{"id": "value", "name": "value", "dtype": "string", "required": False, "multi": False}],
                "ui": {"x": -240, "y": c_index * 120},
            }
        )
        edges.append({"id": f"e_const_{c_index}", "from": f"{constant_id}.value", "to": f"{instance_ids[target_alias]}.{target_port}"})
    nodes.extend(constant_nodes)

    for edge_index, (src, src_port, dst, dst_port) in enumerate(template["edges"]):
        edges.append({"id": f"e_{edge_index}", "from": f"{instance_ids[src]}.{src_port}", "to": f"{instance_ids[dst]}.{dst_port}"})

    return {
        "format": "sorcery-runbook",
        "format_version": 2,
        "id": f"rb_rdkit_{index:04d}",
        "name": f"rdkit_{template['name']}_{index:04d}",
        "meta": {"created": now, "modified": now, "author": "synthetic-generator", "tags": ["synthetic", "rdkit", template["name"]]},
        "ports": "typed",
        "nodes": nodes,
        "edges": edges,
        "view": {"pan": {"x": 0, "y": 0}, "zoom": 1},
        "schema_hints": {"execution_mode": "dag"},
    }


if __name__ == "__main__":
    raise SystemExit(main())

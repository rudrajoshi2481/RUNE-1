from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from runbook_rec.embeddings import embeddings_available
from runbook_rec.graph_neural import GraphNeuralRecommender
from runbook_rec.hub_catalog import hub_registry, load_hub_packages
from runbook_rec.node_store import NodeVectorStore, build_node_store
from runbook_rec.recommenders import SemanticTransferRecommender
from runbook_rec.runbook import build_registry, load_corpus
from runbook_rec.studio_catalog import load_studio_registry, merge_registry


ROOT = Path(__file__).resolve().parents[1]
MANUAL_DATA = [ROOT / "data" / "main.runbook", ROOT / "data" / "docking.runbook"]


def entry(
    node_type: str,
    label: str,
    purpose: str,
    *,
    inputs: list[dict] | None = None,
    outputs: list[dict] | None = None,
    tags: list[str] | None = None,
) -> dict:
    text = f"{label} {purpose} {' '.join(tags or [])}"
    return {
        "type": node_type,
        "label": label,
        "kind": "custom",
        "ref": node_type,
        "origin": "test",
        "description": purpose,
        "purpose": purpose,
        "when_to_use": purpose,
        "when_not_to_use": "",
        "workflow_role": "",
        "domain_tags": tags or [],
        "input_ports": inputs or [],
        "output_ports": outputs or [],
        "instances": 0,
        "text": text,
        "embedding_text": text,
    }


def fixture_registry() -> dict[str, dict]:
    file_out = [{"id": "poses", "name": "docked poses", "dtype": "file:sdf", "description": "docked ligand poses", "required": False, "multi": False, "role": "data"}]
    file_in = [{"id": "receptor", "name": "prepared receptor", "dtype": "file:pdbqt", "description": "prepared protein receptor", "required": True, "multi": False, "role": "data"}]
    return {
        "custom:test_dock": entry(
            "custom:test_dock",
            "Vina: Dock Ligand",
            "Dock a small molecule ligand into a prepared protein receptor",
            inputs=file_in,
            outputs=file_out,
            tags=["docking", "ligand", "receptor"],
        ),
        "custom:test_prepare_receptor": entry(
            "custom:test_prepare_receptor",
            "Docking: Prepare Receptor",
            "Prepare a protein receptor structure for molecular docking",
            outputs=file_in,
            tags=["docking", "protein", "receptor"],
        ),
        "custom:test_unseen_rescore": entry(
            "custom:test_unseen_rescore",
            "Protein Ligand Rescore",
            "Rescore protein ligand binding poses using receptor interaction energy",
            inputs=file_out,
            outputs=[{"id": "scores", "name": "binding scores", "dtype": "table", "description": "ligand binding scores", "required": False, "multi": False, "role": "data"}],
            tags=["docking", "scoring"],
        ),
        "custom:test_rnaseq": entry(
            "custom:test_rnaseq",
            "RNA-seq: Quantify Transcripts",
            "Quantify gene and transcript expression from RNA sequencing reads",
            tags=["genomics", "transcriptomics"],
        ),
        "custom:test_writer": entry(
            "custom:test_writer",
            "Write Output",
            "Write final result files to disk",
            inputs=[{"id": "records", "name": "records", "dtype": "any", "description": "records to write", "required": True, "multi": False, "role": "data"}],
            tags=["output"],
        ),
    }


class StudioCatalogTests(unittest.TestCase):
    def test_studio_catalog_entries_merge_without_erasing_usage_counts(self) -> None:
        studio_node = {
            "node_id": "node_test",
            "title": "Catalog Only Node",
            "description": "Catalog-authored node description",
            "tags": ["docking"],
            "in": [{"id": "input_file", "dtype": "file", "description": "input structure", "role": "data"}],
            "out": [{"id": "output_file", "dtype": "file", "description": "output result"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "db.sqlite"
            con = sqlite3.connect(db_path)
            con.execute("CREATE TABLE settings (scope TEXT, key TEXT, value TEXT, PRIMARY KEY (scope, key))")
            con.execute(
                "INSERT INTO settings VALUES ('user', 'custom_nodes', ?)",
                (json.dumps({"node_test": studio_node}),),
            )
            con.commit()
            con.close()
            catalog = load_studio_registry(db_path)
        self.assertIn("custom:node_test", catalog)
        observed = {
            "custom:node_test": entry(
                "custom:node_test",
                "Observed Label",
                "Observed description",
                inputs=[{"id": "input_file", "dtype": "any", "description": "", "role": "data", "instances": 3}],
            )
        }
        observed["custom:node_test"]["instances"] = 7
        merged = merge_registry(observed, catalog)
        row = merged["custom:node_test"]
        self.assertEqual(row["label"], "Catalog Only Node")
        self.assertEqual(row["instances"], 7)
        self.assertEqual(row["input_ports"][0]["dtype"], "file")
        self.assertEqual(row["input_ports"][0]["instances"], 3)


class SemanticTransferTests(unittest.TestCase):
    def test_unseen_candidate_inherits_behavior_from_similar_observed_node(self) -> None:
        registry = {key: entry(key, key, f"test node {key}") for key in ("A", "B", "C", "D")}
        rows = [
            {
                "runbook_path": "rb",
                "edge_id": "e0",
                "source_instance": "n0",
                "target_instance": "n1",
                "source_type": "A",
                "target_type": "B",
                "source_label": "A",
                "target_label": "B",
                "source_port": "out",
                "target_port": "in",
                "source_dtype": "any",
                "target_dtype": "any",
            }
        ]
        model = SemanticTransferRecommender()
        model.use_minilm = False
        model.fit(rows, registry)
        keys = sorted(registry)
        vectors = {
            "A": [1.0, 0.0, 0.0],
            "B": [0.0, 1.0, 0.0],
            "C": [0.0, 0.995, 0.1],
            "D": [0.0, 0.0, 1.0],
        }
        model.embedding_matrix = np.asarray([vectors[key] for key in keys], dtype=np.float32)
        model.embedding_index = {key: index for index, key in enumerate(keys)}
        self.assertGreater(model.score("A", "C"), model.score("A", "D"))
        self.assertEqual(model.score("A", "A"), 0.0)


class HubCatalogTests(unittest.TestCase):
    def _write_pack(self, directory: Path, nodes: list[dict]) -> None:
        payload = {"pack": {"id": "testowner/testpack"}, "nodes": nodes}
        (directory / "testowner__testpack.json").write_text(json.dumps(payload))

    def test_hub_nodes_normalize_with_authored_ports(self) -> None:
        node = {
            "node_id": "node_abc123",
            "function_name": "dock_ligand",
            "title": "Vina: Dock Ligand",
            "description": "Dock a small molecule ligand into a receptor",
            "tags": ["docking"],
            "inputs": [{"name": "receptor", "type": "file", "description": "prepared receptor"}],
            "outputs": [{"name": "poses", "type": "file", "description": "docked poses"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            self._write_pack(Path(tmp), [node])
            registry = hub_registry(tmp)
        self.assertIn("custom:node_abc123", registry)
        row = registry["custom:node_abc123"]
        self.assertEqual(row["label"], "Vina: Dock Ligand")
        self.assertEqual(row["input_ports"][0]["dtype"], "file")
        self.assertEqual(row["pack"], "testowner/testpack")
        self.assertEqual(row["origin"], "hub_catalog")

    def test_null_node_id_gets_stable_synthetic_type(self) -> None:
        node = {
            "node_id": None,
            "function_name": "sra_download",
            "title": "SRA Download",
            "description": "download reads",
            "inputs": [],
            "outputs": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            self._write_pack(Path(tmp), [node])
            first = load_hub_packages(tmp)
            second = load_hub_packages(tmp)
        self.assertEqual(list(first), list(second))
        node_type = next(iter(first))
        self.assertTrue(node_type.startswith("custom:hub_"))


@unittest.skipUnless(embeddings_available(), "torch/transformers unavailable")
class ChromaStoreTests(unittest.TestCase):
    def test_chroma_matches_sqlite_top_result(self) -> None:
        try:
            from runbook_rec.chroma_store import ChromaNodeIndex
        except RuntimeError:
            self.skipTest("chromadb not installed")
        with tempfile.TemporaryDirectory() as tmp:
            sqlite_path = Path(tmp) / "nodes.sqlite3"
            store = build_node_store(fixture_registry(), sqlite_path)
            store.close()
            index = ChromaNodeIndex(sqlite_path, Path(tmp) / "chroma")
            stats = index.rebuild_from_sqlite()
            self.assertEqual(stats["nodes"], 5)
            rows = index.search_nodes("calculate binding score for docked ligand poses", top_k=3)
            self.assertEqual(rows[0]["type"], "custom:test_unseen_rescore")
            ports = index.search_ports("docked ligand poses", top_k=3)
            self.assertTrue(ports)
            self.assertEqual(ports[0]["direction"], "output")


@unittest.skipUnless(embeddings_available(), "torch/transformers unavailable")
class NodeVectorStoreTests(unittest.TestCase):
    def test_store_builds_node_and_port_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = build_node_store(fixture_registry(), Path(tmp) / "nodes.sqlite3")
            self.assertEqual(store.node_count(), 5)
            self.assertGreater(store.port_count(), 5)
            self.assertEqual(store.dimension(), 384)
            vector = store.node_vector("custom:test_dock")
            self.assertIsNotNone(vector)
            self.assertEqual(vector.shape, (384,))
            store.close()

    def test_semantic_search_finds_unseen_but_relevant_catalog_node(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = build_node_store(fixture_registry(), Path(tmp) / "nodes.sqlite3")
            rows = store.search_text("calculate binding score for docked ligand poses", top_k=3)
            self.assertEqual(rows[0]["type"], "custom:test_unseen_rescore")
            self.assertGreater(rows[0]["score"], rows[-1]["score"])
            store.close()

    def test_store_persists_and_reloads_registry_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nodes.sqlite3"
            store = build_node_store(fixture_registry(), path)
            store.close()
            reopened = NodeVectorStore(path)
            registry = reopened.load_registry()
            self.assertEqual(len(registry), 5)
            self.assertEqual(registry["custom:test_dock"]["label"], "Vina: Dock Ligand")
            self.assertEqual(reopened.node_count(), 5)
            reopened.close()

    @unittest.skipUnless(all(p.exists() for p in MANUAL_DATA), "original smoke fixtures data/main.runbook + data/docking.runbook are lost")
    def test_runbook_extracted_registry_can_be_written_to_store(self) -> None:
        docs = load_corpus(MANUAL_DATA)
        registry = build_registry(docs)
        with tempfile.TemporaryDirectory() as tmp:
            store = build_node_store(registry, Path(tmp) / "manual_nodes.sqlite3")
            self.assertEqual(store.node_count(), len(registry))
            self.assertEqual(store.node_count(), 6)
            self.assertGreater(store.port_count(), 0)
            store.close()


@unittest.skipUnless(embeddings_available(), "torch/transformers unavailable")
class SemanticGraphRepresentationTests(unittest.TestCase):
    def test_graph_collate_uses_distinct_vectors_for_nodes_without_positive_history(self) -> None:
        registry = fixture_registry()
        rows = [
            {
                "runbook_path": "rb",
                "edge_id": "e0",
                "source_instance": "n0",
                "target_instance": "n1",
                "source_type": "custom:test_prepare_receptor",
                "target_type": "custom:test_dock",
                "source_label": "Docking: Prepare Receptor",
                "target_label": "Vina: Dock Ligand",
                "source_port": "receptor",
                "target_port": "receptor",
                "source_dtype": "file:pdbqt",
                "target_dtype": "file:pdbqt",
            }
        ]
        model = GraphNeuralRecommender(epochs=1, negative_ratio=1, batch_size=8, semantic_node_vectors=True).fit(rows, registry)
        query_row = {
            **rows[0],
            "edge_id": "query_edge",
            "source_instance": "n1",
            "source_type": "custom:test_dock",
        }
        examples = [
            (query_row, "custom:test_unseen_rescore", 0.0),
            (query_row, "custom:test_rnaseq", 0.0),
        ]
        batch = model._collate(examples)
        # Collate now carries integer ids into the device-resident semantic
        # table; resolving them must yield the same distinct dense vectors.
        candidate_semantics = model.net.semantic_table[batch[6]].detach().cpu()
        self.assertGreater(float(candidate_semantics.norm()), 0.0)
        self.assertGreater(float((candidate_semantics[0] - candidate_semantics[1]).norm()), 0.1)
        ranking = model.rank_for_row(query_row, registry, top_k=None)
        ranked_types = {row["type"] for row in ranking}
        self.assertIn("custom:test_unseen_rescore", ranked_types)


if __name__ == "__main__":
    unittest.main()


class ScriptMapTests(unittest.TestCase):
    def _hub(self):
        return {
            "custom:hub_copy": {
                "node_id": "hub_copy",
                "function_name": "copy_fn",
                "title": "Unique Copy Title",
                "source_code": "def copy_fn(a):\n    return a\n",
                "inputs": [{"name": "in_file", "type": "file"}],
                "outputs": [{"name": "out_file", "type": "file"}],
            },
            "custom:hub_impostor": {
                "node_id": "hub_impostor",
                "function_name": "same_name",
                "title": "Impostor",
                "source_code": "def same_name(a):\n    return a\n",
                "inputs": [{"name": "totally_different", "type": "file"}],
                "outputs": [{"name": "nothing_alike", "type": "file"}],
            },
        }

    def _node(self, code, label, ins, outs, fn):
        from runbook_rec.runbook import NodeSpec, PortSpec
        return NodeSpec(
            id="n0", kind="script", ref="sys:script:python", origin="", label=label,
            params={"code": code, "function_name": fn},
            inputs=[PortSpec(id=i, name=i) for i in ins],
            outputs=[PortSpec(id=o, name=o) for o in outs],
        )

    def test_exact_code_hash_maps_even_with_wrong_ports(self):
        from runbook_rec.script_map import _hub_indexes, match_script_node
        hub = self._hub()
        by_hash, by_fn, by_title = _hub_indexes(hub)
        node = self._node("def copy_fn(a):\n    return a\n", "whatever", [], [], "copy_fn")
        self.assertEqual(match_script_node(node, by_hash, by_fn, by_title, hub), "custom:hub_copy")

    def test_same_fn_name_but_different_ports_rejected(self):
        from runbook_rec.script_map import _hub_indexes, match_script_node
        hub = self._hub()
        by_hash, by_fn, by_title = _hub_indexes(hub)
        code = "def same_name(a, b, c):\n    import os\n    return os.path.join(a, b)\n"
        node = self._node(code, "renamed", ["totally_different"], ["nothing_alike"], "same_name")
        self.assertEqual(match_script_node(node, by_hash, by_fn, by_title, hub), "custom:hub_impostor")
        # ports match the impostor here, so it IS accepted; now use disjoint ports
        node2 = self._node(code, "renamed", ["xyz"], ["abc"], "same_name")
        self.assertIsNone(match_script_node(node2, by_hash, by_fn, by_title, hub))

    def test_type_mapping_rewrites_transitions_and_merges_registry(self):
        from runbook_rec.script_map import apply_type_mapping
        transitions = [{"source_type": "sys:script:python:fn:x", "target_type": "B"}]
        registry = {
            "sys:script:python:fn:x": {"type": "sys:script:python:fn:x", "instances": 2, "input_ports": [], "output_ports": []},
            "custom:target": {"type": "custom:target", "instances": 3, "input_ports": [], "output_ports": []},
        }
        mapping = {"sys:script:python:fn:x": "custom:target"}
        t2, r2, _ = apply_type_mapping(transitions, registry, [], mapping)
        self.assertEqual(t2[0]["source_type"], "custom:target")
        self.assertNotIn("sys:script:python:fn:x", r2)
        self.assertEqual(r2["custom:target"]["instances"], 5)

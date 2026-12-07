import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import generate_semantic_dummy_corpus

from runbook_rec.experiment import preprocess_corpus
from runbook_rec.graph_neural import GraphNeuralRecommender, _negatives_for_row


class SemanticDummyCorpusTests(unittest.TestCase):
    def test_generator_writes_context_sensitive_semantic_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dummy"
            generate_semantic_dummy_corpus.write_corpus(root, copies_per_template=2)
            self.assertEqual(len(list(root.glob("*.runbook"))), 20)
            transitions, registry, stats, _graphs = preprocess_corpus([root])
            self.assertEqual(stats["runbooks"], 20)
            self.assertEqual(stats["registry_nodes"], 31)
            self.assertEqual(stats["operation_transitions"], 120)
            self.assertIn("custom:semantic_shared_quality_filter", registry)

    def test_generated_registry_contains_detailed_node_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dummy"
            generate_semantic_dummy_corpus.write_corpus(root, copies_per_template=1)
            _transitions, registry, _stats, _graphs = preprocess_corpus([root])
            entry = registry["custom:semantic_chem_compute_similarity"]
            self.assertIn("chemical similarity", entry["purpose"])
            self.assertIn("compare molecules", entry["when_to_use"])
            self.assertIn("chemistry", entry["domain_tags"])
            self.assertIn("chemical fingerprints", entry["embedding_text"])


class GraphContextTrainingTests(unittest.TestCase):
    def test_graph_context_is_upstream_only_and_excludes_future_nodes(self) -> None:
        model = GraphNeuralRecommender(epochs=1)
        model._train_graphs = {
            "rb": {
                "nodes": {"n0": "loader", "n1": "middle", "n2": "future"},
                "edges": [
                    {"id": "e0", "source_instance": "n0", "target_instance": "n1"},
                    {"id": "e1", "source_instance": "n1", "target_instance": "n2"},
                ],
            }
        }
        row = {
            "runbook_path": "rb",
            "edge_id": "e1",
            "source_instance": "n1",
            "source_type": "middle",
        }
        context = model._context(row)
        self.assertEqual(sorted(context["positions"]), ["n0", "n1"])
        self.assertNotIn("n2", context["positions"])

    def test_inference_graph_override_supplies_upstream_without_future_leakage(self) -> None:
        model = GraphNeuralRecommender(epochs=1)
        graph = {
            "nodes": {"n0": "loader", "n1": "middle", "n2": "future"},
            "edges": [
                {"id": "e0", "source_instance": "n0", "target_instance": "n1"},
                {"id": "e1", "source_instance": "n1", "target_instance": "n2"},
            ],
        }
        model.set_graph_context({"heldout_rb": graph})
        row = {
            "runbook_path": "heldout_rb",
            "edge_id": "e1",
            "source_instance": "n1",
            "source_type": "middle",
        }
        context = model._context(row)
        self.assertEqual(sorted(context["positions"]), ["n0", "n1"])
        self.assertNotIn("n2", context["positions"])

    def test_graph_hard_negatives_include_competing_historical_targets(self) -> None:
        row = {"source_type": "A", "target_type": "X"}
        keys = ["A", "X", "Y", "Z", "unrelated"]
        positive_pairs = {("A", "X"), ("A", "Y")}
        source_targets = {"A": {"X", "Y"}}
        negatives = _negatives_for_row(row, keys, positive_pairs, source_targets, 3, random.Random(7))
        self.assertIn("Y", negatives)
        self.assertNotIn("X", negatives)
        self.assertLessEqual(len(negatives), 3)


if __name__ == "__main__":
    unittest.main()

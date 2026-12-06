from __future__ import annotations

import json
import unittest
from pathlib import Path

from runbook_rec.embeddings import embeddings_available
from runbook_rec.semantic_lab import build_report
from runbook_rec.runbook import extract_transitions, load_corpus


ROOT = Path(__file__).resolve().parents[1]
SEMANTIC_ROOT = ROOT / "semantic_testing"


@unittest.skipUnless(embeddings_available(), "transformers/torch unavailable")
class SemanticLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = build_report(
            SEMANTIC_ROOT / "nodes.json",
            SEMANTIC_ROOT / "intents.json",
            SEMANTIC_ROOT / "graphs" / "molecule_clustering.json",
        )

    def test_semantic_testing_folder_contains_dummy_components_and_graph(self) -> None:
        nodes = json.loads((SEMANTIC_ROOT / "nodes.json").read_text(encoding="utf-8"))
        graph = json.loads((SEMANTIC_ROOT / "graphs" / "molecule_clustering.json").read_text(encoding="utf-8"))
        self.assertEqual(len(nodes), 12)
        self.assertTrue(all(node.get("purpose") and node.get("when_to_use") for node in nodes))
        self.assertTrue(all(node.get("parameters") for node in nodes))
        self.assertEqual(len(graph["edges"]), 4)
        self.assertEqual(len(graph["hard_negative_pairs"]), 3)

    def test_dummy_workflow_graph_is_studio_shaped_and_parseable(self) -> None:
        docs = load_corpus([SEMANTIC_ROOT / "graphs" / "molecule_clustering.runbook"])
        self.assertEqual(len(docs), 1)
        self.assertEqual(len(docs[0].nodes), 5)
        self.assertEqual(len(docs[0].edges), 4)
        transitions = extract_transitions(docs[0])
        self.assertEqual(len(transitions), 4)
        self.assertTrue(all(row["source_type"].startswith("custom:semantic_") for row in transitions))

    def test_rich_node_metadata_beats_label_only_intent_matching(self) -> None:
        rich = self.report["node_queries"]["rich"]
        label = self.report["node_queries"]["label"]
        self.assertEqual(rich["accuracy_at_1"], 1.0)
        self.assertEqual(rich["accuracy_at_3"], 1.0)
        self.assertGreater(rich["accuracy_at_1"], label["accuracy_at_1"])

    def test_hard_paraphrased_node_queries_remain_mostly_correct(self) -> None:
        hard = self.report["hard_node_queries"]["rich"]
        self.assertGreaterEqual(hard["accuracy_at_1"], 0.8)
        self.assertEqual(hard["accuracy_at_3"], 1.0)

    def test_parameter_semantics_identify_component_parameters(self) -> None:
        easy = self.report["parameter_queries"]
        hard = self.report["hard_parameter_queries"]
        self.assertEqual(easy["accuracy_at_1"], 1.0)
        self.assertGreaterEqual(hard["accuracy_at_1"], 0.8)
        self.assertEqual(hard["accuracy_at_3"], 1.0)

    def test_semantic_workflow_graph_edges_rank_correctly(self) -> None:
        graph = self.report["workflow_graph"]
        self.assertEqual(graph["accuracy_at_1"], 1.0)
        self.assertEqual(graph["accuracy_at_3"], 1.0)
        self.assertEqual(graph["negative_below_positive_mean"], graph["negative_total"])
        self.assertEqual(graph["hard_negative_reference_preferred"], graph["hard_negative_total"])
        self.assertGreater(graph["hard_negative_reference_gap_mean"], 0.0)

    def test_semantics_separate_unrelated_ports_more_strongly_than_same_domain_hard_negatives(self) -> None:
        graph = self.report["workflow_graph"]
        unrelated_mean = sum(row["semantic"] for row in graph["negative_pairs"]) / len(graph["negative_pairs"])
        hard_mean = sum(row["semantic"] for row in graph["hard_negative_pairs"]) / len(graph["hard_negative_pairs"])
        self.assertLess(unrelated_mean, 0.65)
        self.assertGreater(hard_mean, unrelated_mean)
        first = graph["hard_negative_pairs"][0]
        self.assertEqual(first["source"], "chem.read_molecules")
        self.assertEqual(first["target"], "chem.cluster_molecules")
        self.assertGreater(first["reference_gap"], 0.0)


if __name__ == "__main__":
    unittest.main()

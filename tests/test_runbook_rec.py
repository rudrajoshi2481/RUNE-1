from __future__ import annotations

import unittest
from pathlib import Path

from runbook_rec.experiment import evaluate_model, preprocess_corpus
from runbook_rec.recommenders import MODEL_NAMES, make_recommender
from runbook_rec.runbook import compatible, load_corpus


ROOT = Path(__file__).resolve().parents[1]
MANUAL_DATA = [ROOT / "data" / "main.runbook", ROOT / "data" / "docking.runbook"]


@unittest.skipUnless(all((ROOT / p).exists() for p in MANUAL_DATA), "original smoke fixtures data/main.runbook + data/docking.runbook are lost")
class RunbookParsingTests(unittest.TestCase):
    def test_parse_and_extract_operation_transitions(self) -> None:
        docs = load_corpus(MANUAL_DATA)
        self.assertEqual(len(docs), 2)
        transitions, registry, stats = preprocess_corpus(MANUAL_DATA)[:3]
        self.assertEqual(stats["runbooks"], 2)
        self.assertEqual(stats["operation_transitions"], 7)
        self.assertEqual(stats["unique_type_pairs"], 6)
        self.assertIn("custom:node_0492f960", registry)
        self.assertIn("sys:blueprint:runbook:new_world/docking/docking.runbook", registry)
        self.assertNotIn("sys:data:string", registry)

    def test_dtype_compatibility_matches_studio_rules(self) -> None:
        self.assertTrue(compatible("file:sdf", "file"))
        self.assertTrue(compatible("string", "file:pdb"))
        self.assertTrue(compatible("int", "float"))
        self.assertFalse(compatible("file:fastq", "file:cooler"))
        self.assertFalse(compatible("table", "figure"))


@unittest.skipUnless(all((ROOT / p).exists() for p in MANUAL_DATA), "original smoke fixtures data/main.runbook + data/docking.runbook are lost")
class RecommenderTests(unittest.TestCase):
    def test_models_produce_complete_rankings(self) -> None:
        transitions, registry, _stats = preprocess_corpus(MANUAL_DATA)[:3]
        source = transitions[0]["source_type"]
        for name in MODEL_NAMES:
            with self.subTest(name=name):
                model = make_recommender(name).fit(transitions, registry)
                ranking = model.rank(source, registry)
                self.assertEqual(len(ranking), len(registry))
                self.assertIn("type", ranking[0])
                self.assertIn("score", ranking[0])

    def test_leave_one_out_evaluation_shape(self) -> None:
        transitions, registry, _stats = preprocess_corpus(MANUAL_DATA)[:3]
        metrics, predictions = evaluate_model("type_markov", transitions, registry, split="loo-edge")
        self.assertEqual(metrics["examples"], len(transitions))
        self.assertEqual(len(predictions), len(transitions))
        self.assertGreaterEqual(metrics["mrr"], 0.0)
        self.assertLessEqual(metrics["mrr"], 1.0)


if __name__ == "__main__":
    unittest.main()

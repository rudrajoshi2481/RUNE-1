import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import generate_rdkit_corpus

from runbook_rec.embeddings import MiniLMEmbedder, embeddings_available
from runbook_rec.experiment import evaluate_model, preprocess_corpus
from runbook_rec.graph_neural import GraphNeuralRecommender
from runbook_rec.neural import NeuralPairRecommender
from runbook_rec.recommenders import LogisticPairRecommender, make_recommender, structurally_possible
from runbook_rec.insertion import InsertionRecommender, evaluate_insertion, insertion_examples, template_key


def write_synthetic_corpus(root: Path, *, runbooks: int = 500, node_types: int = 1000) -> None:
    templates = 100
    chain_length = 10
    assert templates * chain_length == node_types

    def node(instance: str, type_index: int) -> dict:
        return {
            "id": instance,
            "kind": "script",
            "ref": "sys:script:python",
            "label": f"Synthetic operation {type_index}",
            "origin": f"custom:synthetic_{type_index}",
            "params": {"code": "def run_%d(value):\n    return {'value': value}\n" % type_index, "function_name": f"run_{type_index}"},
            "in": [
                {
                    "id": "value",
                    "name": "value",
                    "dtype": "file" if type_index % 2 else "string",
                    "description": f"input value for synthetic operation {type_index}",
                }
            ],
            "out": [
                {
                    "id": "value",
                    "name": "value",
                    "dtype": "file" if type_index % 2 else "string",
                    "description": f"output value for synthetic operation {type_index}",
                }
            ],
            "ui": {"x": 0, "y": 0},
        }

    for runbook_index in range(runbooks):
        template_index = runbook_index % templates
        node_indices = [template_index * chain_length + offset for offset in range(chain_length)]
        instance_names = [f"n_{offset}" for offset in range(chain_length)]
        doc = {
            "format": "sorcery-runbook",
            "format_version": 2,
            "id": f"rb_synthetic_{runbook_index}",
            "name": f"synthetic_{runbook_index}",
            "meta": {"created": "2026-01-01T00:00:00.000Z", "modified": "2026-01-01T00:00:00.000Z", "author": "", "tags": []},
            "ports": "typed",
            "nodes": [node(instance, type_index) for instance, type_index in zip(instance_names, node_indices)],
            "edges": [
                {"id": f"e{offset}", "from": f"{instance_names[offset]}.value", "to": f"{instance_names[offset + 1]}.value"}
                for offset in range(chain_length - 1)
            ],
            "view": {"pan": {"x": 0, "y": 0}, "zoom": 1},
            "schema_hints": {"execution_mode": "dag"},
        }
        (root / f"synthetic_{runbook_index:04d}.runbook").write_text(json.dumps(doc), encoding="utf-8")


class MiniLMIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(embeddings_available(), "transformers/torch unavailable")
    def test_minilm_batch_shape_normalization_cache_and_device(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "embeddings.sqlite3"
            embedder = MiniLMEmbedder(cache_path=cache, batch_size=4)
            texts = [
                "prepare a ligand for molecular docking",
                "compute a docking search box",
                "align sequencing reads",
                "align sequencing reads",  # duplicate exercises cache reuse
            ]
            first = embedder.embed(texts)
            second = embedder.embed(texts)
            self.assertEqual(first.shape, (4, 384))
            self.assertEqual(second.shape, (4, 384))
            for row in first:
                self.assertAlmostEqual(float((row * row).sum()), 1.0, places=4)
            self.assertTrue((first == second).all())
            self.assertTrue(cache.exists())
            self.assertIn(embedder.device.type, {"cuda", "cpu"})
            embedder.close()

    @unittest.skipUnless(embeddings_available(), "transformers/torch unavailable")
    def test_registry_recommender_uses_minilm_embeddings(self) -> None:
        transitions, registry, _stats, _graphs = preprocess_corpus([Path("data")])
        model = make_recommender("type_markov").fit(transitions, registry)
        self.assertIsNotNone(model.embedding_matrix)
        self.assertEqual(model.embedding_matrix.shape, (len(registry), 384))
        similarity = model.semantic_similarity("custom:node_0492f960", "custom:node_7357ba3c")
        self.assertGreaterEqual(similarity, 0.0)
        self.assertLessEqual(similarity, 1.0)


class ScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        write_synthetic_corpus(cls.root, runbooks=500, node_types=1000)
        cls.transitions, cls.registry, cls.stats, cls.graphs = preprocess_corpus([cls.root])

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_preprocesses_500_runbooks_and_1000_node_types(self) -> None:
        self.assertEqual(self.stats["runbooks"], 500)
        self.assertEqual(self.stats["registry_nodes"], 1000)
        self.assertEqual(self.stats["operation_transitions"], 4500)
        self.assertEqual(self.stats["unique_type_pairs"], 900)
        self.assertEqual(len(self.graphs), 500)

    @unittest.skipUnless(embeddings_available(), "transformers/torch unavailable")
    def test_type_markov_embeds_and_ranks_1000_candidates(self) -> None:
        model = make_recommender("type_markov").fit(self.transitions, self.registry)
        self.assertIsNotNone(model.embedding_matrix)
        self.assertEqual(model.embedding_matrix.shape, (1000, 384))
        ranking = model.rank("custom:synthetic_0", self.registry, top_k=10)
        self.assertEqual(len(ranking), 10)
        self.assertGreater(ranking[0]["score"], ranking[-1]["score"])

    def test_logistic_pair_scales_with_sampled_negatives(self) -> None:
        model = LogisticPairRecommender(epochs=2, negative_ratio=1).fit(self.transitions, self.registry)
        self.assertTrue(any(abs(weight) > 0 for weight in model.weights))
        self.assertEqual(len(model.rank("custom:synthetic_0", self.registry, top_k=5)), 5)

    @unittest.skipUnless(embeddings_available(), "transformers/torch unavailable")
    def test_neural_pair_scale_smoke_and_batched_ranking(self) -> None:
        model = NeuralPairRecommender(epochs=1, negative_ratio=1, batch_size=512).fit(self.transitions, self.registry)
        ranking = model.rank("custom:synthetic_0", self.registry, top_k=5)
        self.assertEqual(len(ranking), 5)
        self.assertIn(str(model.device), {"cuda", "cpu"})

    @unittest.skipUnless(embeddings_available(), "transformers/torch unavailable")
    def test_graph_neural_batches_graph_context_and_ranks(self) -> None:
        rows = self.transitions[:24]
        model = GraphNeuralRecommender(epochs=1, negative_ratio=1, batch_size=8).fit(rows, self.registry)
        ranking = model.rank_for_row(rows[0], self.registry, top_k=5)
        self.assertEqual(len(ranking), 5)
        self.assertIn(str(model.device), {"cuda", "cpu"})

    def test_random_edge_split_is_single_fold_and_scalable(self) -> None:
        metrics, predictions = evaluate_model("popularity", self.transitions, self.registry, split="random-edge")
        self.assertEqual(metrics["examples"], 900)
        self.assertEqual(len(predictions), 900)


class ConstraintAndInsertionTests(unittest.TestCase):
    def test_sink_inputs_are_not_valid_pipeline_data_destinations(self) -> None:
        source = {"output_ports": [{"id": "smiles", "dtype": "string"}]}
        sink_only = {"input_ports": [{"id": "output_path", "dtype": "string", "role": "sink"}]}
        data_input = {
            "input_ports": [
                {"id": "output_path", "dtype": "string", "role": "sink"},
                {"id": "smiles", "dtype": "string", "role": "data"},
            ]
        }
        self.assertFalse(structurally_possible(source, sink_only))
        self.assertTrue(structurally_possible(source, data_input))

    def test_execution_validated_corpus_preserves_studio_port_roles(self) -> None:
        root = Path("generated/rdkit_validated")
        if not root.exists():
            self.skipTest("execution-validated reduced corpus not present")
        _transitions, registry, _stats, _graphs = preprocess_corpus([root])
        write_inputs = {p["id"]: p for p in registry["custom:node_8736ba60"]["input_ports"]}
        self.assertEqual(write_inputs["output_path"].get("role"), "sink")
        self.assertEqual(write_inputs["records"].get("role"), "data")

    def test_insertion_examples_and_recommender_smoke(self) -> None:
        root = Path("generated/rdkit_validated")
        if not root.exists():
            self.skipTest("execution-validated reduced corpus not present")
        transitions, registry, _stats, _graphs = preprocess_corpus([root])
        examples = insertion_examples(transitions)
        self.assertEqual(len(examples), 56)
        model = InsertionRecommender("type_markov").fit(transitions, registry)
        ranking = model.rank(examples[0]["upstream_type"], examples[0]["downstream_type"], top_k=5)
        self.assertTrue(ranking)
        self.assertLessEqual(len(ranking), 5)

    def test_insertion_template_holdout_is_strict_and_runs(self) -> None:
        root = Path("generated/rdkit_validated")
        if not root.exists():
            self.skipTest("execution-validated reduced corpus not present")
        transitions, registry, _stats, _graphs = preprocess_corpus([root])
        metrics, predictions = evaluate_insertion(transitions, registry, model_name="type_markov", split="template")
        self.assertEqual(metrics["split"], "template")
        self.assertEqual(len(predictions), 56)
        self.assertEqual(template_key("0004_single_standardize_descriptors.runbook"), "single_standardize_descriptors")

    def test_ngram_markov_uses_previous_node_context(self) -> None:
        root = Path("generated/rdkit_validated")
        if not root.exists():
            self.skipTest("execution-validated reduced corpus not present")
        transitions, registry, _stats, _graphs = preprocess_corpus([root])
        model = make_recommender("ngram_markov").fit(transitions, registry)
        row = next(row for row in transitions if (row["runbook_path"], row["source_instance"]) in model.incoming)
        ranking = model.rank_for_row(row, registry, top_k=5)
        self.assertTrue(ranking)
        self.assertLessEqual(len(ranking), 5)


class GeneratedRDKitCorpusTests(unittest.TestCase):
    def test_templates_cover_all_30_rdkit_nodes_and_reference_valid_aliases(self) -> None:
        used = {node_id for template in generate_rdkit_corpus.TEMPLATES for node_id in template["nodes"].values()}
        self.assertEqual(len(used), 30)
        for template in generate_rdkit_corpus.TEMPLATES:
            aliases = set(template["nodes"])
            for src, _src_port, dst, _dst_port in template["edges"]:
                self.assertIn(src, aliases)
                self.assertIn(dst, aliases)
            for _name, _value, target_alias, _target_port in template.get("constants") or []:
                self.assertIn(target_alias, aliases)

    def test_generated_runbooks_parse_with_studio_backend_and_have_valid_endpoints(self) -> None:
        root = Path("generated/rdkit")
        studio_backend = Path("/home/rudra/Desktop/sorcery/Bioinformatics-Studio/backend")
        if not root.exists() or not studio_backend.exists():
            self.skipTest("generated corpus or Studio backend not present")
        sys.path.insert(0, str(studio_backend))
        from app.orchestrator.runbook import parse_runbook  # noqa: PLC0415

        files = sorted(root.glob("*.runbook"))
        self.assertEqual(len(files), 500)
        for path in files:
            doc = parse_runbook(path.read_text(encoding="utf-8"), path=str(path))
            nodes = {node.id: node for node in doc.nodes}
            self.assertEqual(len(nodes), len(doc.nodes))
            for edge in doc.edges:
                src_id, src_port = edge.src
                dst_id, dst_port = edge.dst
                self.assertIn(src_id, nodes)
                self.assertIn(dst_id, nodes)
                self.assertIn(src_port, {port.id for port in nodes[src_id].outputs})
                self.assertIn(dst_port, {port.id for port in nodes[dst_id].inputs})

    def test_execution_validated_reduced_corpus_and_report(self) -> None:
        root = Path("generated/rdkit_validated")
        report_path = Path("trash/rdkit_execution_report.json")
        if not root.exists() or not report_path.exists():
            self.skipTest("execution-validated reduced corpus not present")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["total"], 32)
        self.assertEqual(report["ok"], 32)
        self.assertEqual(report["failed"], 0)
        self.assertEqual(len(sorted(root.glob("*.runbook"))), 32)

        transitions, registry, stats, graphs = preprocess_corpus([root])
        self.assertEqual(stats["runbooks"], 32)
        self.assertEqual(stats["registry_nodes"], 30)
        self.assertEqual(stats["operation_transitions"], 94)
        self.assertEqual(stats["unique_type_pairs"], 39)
        self.assertTrue(all(transition["dtypes_compatible"] for transition in transitions))
        self.assertEqual(len(graphs), 32)

    @unittest.skipUnless(embeddings_available(), "transformers/torch unavailable")
    def test_graph_neural_evaluates_on_execution_validated_corpus(self) -> None:
        root = Path("generated/rdkit_validated")
        if not root.exists():
            self.skipTest("execution-validated reduced corpus not present")
        transitions, registry, stats, _graphs = preprocess_corpus([root])
        metrics, predictions = evaluate_model("graph_neural", transitions, registry, split="random-edge")
        self.assertEqual(metrics["examples"], 18)
        self.assertEqual(len(predictions), 18)
        self.assertIn("accuracy_at_1", metrics)
        self.assertTrue(metrics["devices"])

    def test_generated_rdkit_corpus_is_validated_and_preprocesses(self) -> None:
        root = Path("generated/rdkit")
        if not root.exists():
            self.skipTest("generated RDKit corpus not present")
        transitions, registry, stats, graphs = preprocess_corpus([root])
        self.assertEqual(stats["runbooks"], 500)
        self.assertEqual(stats["registry_nodes"], 30)
        self.assertEqual(stats["operation_transitions"], 1468)
        self.assertEqual(stats["unique_type_pairs"], 39)
        self.assertEqual(len(graphs), 500)

        incompatible = {
            (transition["source_type"], transition["source_port"], transition["target_type"], transition["target_port"])
            for transition in transitions
            if not transition["dtypes_compatible"]
        }
        self.assertEqual(incompatible, set())


if __name__ == "__main__":
    unittest.main()

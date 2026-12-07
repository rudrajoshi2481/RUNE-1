"""Model-bundle tests: the production shipping artifact.

The bundle is the production serving input — the server loads fitted state
instead of fitting. These tests pin the contract: bundle-loaded serving is
byte-identical to fit-at-boot serving, corrupt artifacts fail loudly at
boot, and serving works with torch/transformers absent entirely (the slim
production image carries neither).
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from runbook_rec.insertion import InsertionRecommender
from runbook_rec.model_bundle import load_bundle, save_bundle
from runbook_rec.recommenders import SemanticTransferRecommender
from runbook_rec.server.config import ServerConfig
from runbook_rec.server.service import RecommendationService

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = PROJECT_ROOT / "data" / "rune1"


def _load_dataset():
    registry = {}
    with (DATASET / "catalog.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            entry = json.loads(line)
            node_type = entry.pop("type", None)
            if node_type:
                registry[node_type] = entry
    transitions = []
    with (DATASET / "transitions.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            transitions.append(json.loads(line))
    return transitions, registry


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        transitions, registry = _load_dataset()
        cls.bundle_dir = tmp / "bundle"
        base = SemanticTransferRecommender().fit(transitions, registry)
        insertion = InsertionRecommender("type_markov").fit(transitions, registry)
        save_bundle(cls.bundle_dir, base, insertion, registry, source_meta={"test": True})

        def boot(**kw):
            cfg = ServerConfig(store_path=str(tmp / "fb.sqlite3"), cache_dir=str(tmp / "cache"), **kw)
            svc = RecommendationService(cfg)
            svc.start()
            return svc

        cls.fit_svc = boot(dataset_dir=str(DATASET))
        cls.bundle_svc = boot(model_bundle=str(cls.bundle_dir))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.fit_svc.close()
        cls.bundle_svc.close()
        cls._tmp.cleanup()

    def test_identical_serving_across_endpoints(self) -> None:
        sources = sorted(self.fit_svc.base.source_counts)[:4] + sorted(self.fit_svc.base.source_counts)[-2:]
        self.assertTrue(sources)
        for src in sources:
            tgt = sorted(self.fit_svc.base.target_counts)[0]
            for a, b in (
                (self.fit_svc.suggest_next("p", src, top_k=10)["suggestions"],
                 self.bundle_svc.suggest_next("p", src, top_k=10)["suggestions"]),
                (self.fit_svc.suggest_prev("p", src, top_k=10)["suggestions"],
                 self.bundle_svc.suggest_prev("p", src, top_k=10)["suggestions"]),
                (self.fit_svc.suggest_insertion("p", src, tgt, top_k=5)["suggestions"],
                 self.bundle_svc.suggest_insertion("p", src, tgt, top_k=5)["suggestions"]),
            ):
                self.assertEqual(
                    [(r["type"], r["score"]) for r in a],
                    [(r["type"], r["score"]) for r in b],
                    f"bundle serving diverges from fit-at-boot for {src}",
                )

    def test_port_predictions_identical(self) -> None:
        src = sorted(self.fit_svc.base.source_counts)[0]
        tgt = sorted(self.fit_svc.base.target_counts)[0]
        self.assertEqual(
            self.fit_svc.base.predict_port_pair(src, tgt),
            self.bundle_svc.base.predict_port_pair(src, tgt),
        )

    def test_checksum_tampering_fails_loudly(self) -> None:
        target = self.bundle_dir / "base.json"
        original = target.read_bytes()
        try:
            target.write_bytes(original[:-4] + b"XXXX")
            with self.assertRaises(ValueError):
                load_bundle(self.bundle_dir)
        finally:
            target.write_bytes(original)

    def test_format_version_mismatch_fails_loudly(self) -> None:
        manifest_path = self.bundle_dir / "manifest.json"
        original = manifest_path.read_text()
        try:
            manifest = json.loads(original)
            manifest["format_version"] = 999
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_bundle(self.bundle_dir, verify_checksums=False)
        finally:
            manifest_path.write_text(original)

    def test_torch_free_serving(self) -> None:
        """Slim-image proof: boot + serve with torch/transformers absent.

        Runs in a subprocess because this test process may already have
        torch imported by other tests."""
        script = r'''
import sys

class BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "transformers", "sentence_transformers"):
            import importlib.machinery
            return importlib.machinery.ModuleSpec(name, self)
    def create_module(self, spec):
        raise ImportError("blocked in simulated slim image")
    def exec_module(self, module):
        raise ImportError("blocked in simulated slim image")

sys.meta_path.insert(0, BlockTorch())
sys.path.insert(0, "src")
import tempfile
from pathlib import Path
from runbook_rec.server.config import ServerConfig
from runbook_rec.server.service import RecommendationService

tmp = tempfile.mkdtemp()
cfg = ServerConfig(model_bundle=sys.argv[1], store_path=str(Path(tmp) / "fb.sqlite3"),
                   cache_dir=str(Path(tmp) / "cache"))
svc = RecommendationService(cfg)
svc.start()
src = sorted(svc.base.source_counts)[2]
n = len(svc.suggest_next("u", src, top_k=5)["suggestions"])
svc.record_transition("u", src, sorted(svc.base.target_counts)[0], source_port="a", target_port="b")
p = len(svc.suggest_next("u", src, top_k=5)["suggestions"])
print(f"TORCH_FREE_OK next={n} personalized={p}")
svc.close()
'''
        result = subprocess.run(
            [sys.executable, "-c", script, str(self.bundle_dir)],
            capture_output=True, text=True, cwd=str(PROJECT_ROOT), timeout=300,
        )
        self.assertIn("TORCH_FREE_OK", result.stdout, f"torch-free boot failed:\n{result.stdout}\n{result.stderr}")


if __name__ == "__main__":
    unittest.main()

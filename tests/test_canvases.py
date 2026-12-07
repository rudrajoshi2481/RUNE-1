"""Canvas-snapshot tests: the full-canvas capture flywheel.

Covers the upsert contract (create/update/unchanged over the same canvas
identity), checksum dedupe of debounced no-op saves, per-user isolation,
payload validation, and the retraining bridge — exported snapshots must
round-trip through the same runbook parser the training pipeline uses.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from fastapi.testclient import TestClient

from runbook_rec.server.app import create_app
from runbook_rec.server.config import ServerConfig
from export_canvases import export as export_canvases

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sample_graph(tag: str = "6LU7") -> dict:
    return {
        "id": "rb-test",
        "name": "kinase test",
        "nodes": [
            {"id": "n1", "kind": "tool", "ref": "sys:data:string", "label": "pdb_id_in",
             "params": {"value": tag},
             "in": [], "out": [{"id": "value", "dtype": "string"}]},
            {"id": "n2", "kind": "script", "ref": "sys:script:python", "origin": "custom:node_x",
             "label": "fetch structure", "params": {},
             "in": [{"id": "pdb_id", "dtype": "string"}], "out": [{"id": "result", "dtype": "any"}]},
        ],
        "edges": [{"id": "e1", "from": "n1.value", "to": "n2.pdb_id"}],
    }


class CanvasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = cls._tmp.name
        config = ServerConfig(
            dataset_dir=str(PROJECT_ROOT / "data" / "rune1"),
            hub_packages=None,
            store_path=str(Path(tmp) / "feedback.sqlite3"),
            cache_dir=str(Path(tmp) / "cache"),
            user_cache_ttl_s=0.0,
        )
        cls.client = TestClient(create_app(config))
        cls.client.__enter__()
        cls.store_path = config.store_path

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)
        cls._tmp.cleanup()

    def _post(self, user: str, canvas: str, graph: dict, title: str | None = "t") -> dict:
        return self.client.post("/v1/canvas/snapshot", json={
            "user_id": user, "canvas_id": canvas, "title": title, "graph": graph,
        }).json()

    def test_create_then_identical_resave_is_deduped(self) -> None:
        first = self._post("u_cv1", "cv-1", sample_graph())
        self.assertTrue(first["ok"])
        self.assertEqual(first["status"], "created")
        self.assertEqual(first["version"], 1)
        self.assertEqual(first["node_count"], 2)
        self.assertEqual(first["edge_count"], 1)

        again = self._post("u_cv1", "cv-1", sample_graph())
        self.assertEqual(again["status"], "unchanged")
        self.assertEqual(again["version"], 1, "no-op re-save must not bump the version")

    def test_key_ordering_does_not_defeat_dedupe(self) -> None:
        g = sample_graph()
        self._post("u_cv2", "cv-2", g)
        shuffled = json.loads(json.dumps(g))  # same content
        shuffled["nodes"] = [dict(reversed(list(n.items()))) for n in g["nodes"]]
        res = self._post("u_cv2", "cv-2", shuffled)
        self.assertEqual(res["status"], "unchanged")

    def test_modified_graph_updates_in_place(self) -> None:
        self._post("u_cv3", "cv-3", sample_graph("6LU7"))
        changed = sample_graph("1ABC")
        res = self._post("u_cv3", "cv-3", changed)
        self.assertEqual(res["status"], "updated")
        self.assertEqual(res["version"], 2)
        # still exactly one row for this canvas — no copy accretion
        service = self.client.app.state.service
        rows = service.store.list_canvases("u_cv3")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["version"], 2)

    def test_title_only_change_does_not_bump_version(self) -> None:
        self._post("u_cv4", "cv-4", sample_graph(), title="old name")
        res = self._post("u_cv4", "cv-4", sample_graph(), title="new name")
        self.assertEqual(res["status"], "unchanged")
        self.assertEqual(res["version"], 1)
        got = self.client.get("/v1/canvas/u_cv4/cv-4").json()
        self.assertEqual(got["title"], "new name")

    def test_per_user_isolation(self) -> None:
        self._post("u_cv5a", "shared-id", sample_graph("AAA"))
        self._post("u_cv5b", "shared-id", sample_graph("BBB"))
        a = self.client.get("/v1/canvas/u_cv5a/shared-id").json()
        b = self.client.get("/v1/canvas/u_cv5b/shared-id").json()
        self.assertEqual(a["graph"]["nodes"][0]["params"]["value"], "AAA")
        self.assertEqual(b["graph"]["nodes"][0]["params"]["value"], "BBB")
        self.assertEqual(a["version"], 1)
        self.assertEqual(b["version"], 1)

    def test_get_roundtrip_returns_parsed_graph(self) -> None:
        self._post("u_cv6", "cv-6", sample_graph())
        got = self.client.get("/v1/canvas/u_cv6/cv-6").json()
        self.assertIn("graph", got)
        self.assertEqual(len(got["graph"]["nodes"]), 2)
        self.assertEqual(got["checksum"], got.get("checksum"))
        missing = self.client.get("/v1/canvas/u_cv6/nope").json()
        self.assertEqual(missing.get("error"), "not_found")

    def test_validation_rejects_bad_payloads(self) -> None:
        r = self._post("u_cv7", "", sample_graph())
        self.assertEqual(r.get("error"), "missing_canvas_id")
        r = self._post("u_cv7", "cv-7", {"nodes": "not-a-list", "edges": []})
        self.assertEqual(r.get("error"), "invalid_graph")
        r = self._post("u_cv7", "cv-7", {"nodes": [], "edges": []})
        self.assertTrue(r.get("ok"), "empty canvas is legitimate — user just created the file")

    def test_oversize_rejected(self) -> None:
        service = self.client.app.state.service
        cap = service.config.max_canvas_bytes
        big = {"nodes": [], "edges": [], "padding": "x" * (cap + 100)}
        r = self._post("u_cv8", "cv-8", big)
        self.assertEqual(r.get("error"), "canvas_too_large")

    def test_stats_reports_canvas_count(self) -> None:
        self._post("u_cv9", "cv-9", sample_graph())
        stats = self.client.get("/v1/stats").json()
        self.assertGreaterEqual(stats.get("canvases_stored") or 0, 1)

    def test_export_roundtrips_through_training_parser(self) -> None:
        self._post("u_cv10", "cv-10", sample_graph())
        out = Path(self._tmp.name) / "canvas_out"
        index = export_canvases([self.store_path], str(out))
        self.assertGreaterEqual(index["totals"]["canvases"], 1)
        self.assertEqual(index["totals"]["parse_failures"], 0)
        # sample graph: one constant node feeding one operation input
        self.assertGreaterEqual(index["totals"]["constant_edges"], 1)
        files = list(out.rglob("*.runbook"))
        self.assertTrue(files)
        written = json.loads(files[0].read_text())
        self.assertIn("id", written, "export injects canvas id so the parser names the doc")
        manifest = json.loads((out / "index.json").read_text())
        self.assertEqual(manifest["totals"]["canvases"], index["totals"]["canvases"])

    # ------------------------------------------------ linkage + executions
    def test_feedback_carries_canvas_id_into_meta(self) -> None:
        service = self.client.app.state.service
        self.client.post("/v1/feedback", json={
            "user_id": "u_link", "kind": "accept",
            "source_type": "a", "candidate_type": "b", "canvas_id": "cv-link-1",
        })
        row = service.store.db.execute(
            "SELECT meta_json FROM events WHERE user_id='u_link' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual(json.loads(row[0]).get("canvas_id"), "cv-link-1")

    def test_transition_carries_canvas_id_into_meta(self) -> None:
        service = self.client.app.state.service
        self.client.post("/v1/transition", json={
            "user_id": "u_link2", "source_type": "a", "target_type": "b",
            "source_port": "out", "target_port": "in", "canvas_id": "cv-link-2",
        })
        row = service.store.db.execute(
            "SELECT meta_json FROM events WHERE user_id='u_link2' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        meta = json.loads(row[0])
        self.assertEqual(meta.get("canvas_id"), "cv-link-2")
        self.assertEqual(meta.get("source_port"), "out")

    def test_execution_log_append_and_validate(self) -> None:
        r = self.client.post("/v1/execution", json={
            "user_id": "u_ex", "canvas_id": "cv-ex", "status": "failed",
            "runtime_s": 12.5, "error": "node n3 exited 1",
        }).json()
        self.assertTrue(r["ok"])
        r = self.client.post("/v1/execution", json={
            "user_id": "u_ex", "canvas_id": "cv-ex", "status": "success", "runtime_s": 9.1,
        }).json()
        self.assertTrue(r["ok"])
        service = self.client.app.state.service
        rows = service.store.list_executions("u_ex", "cv-ex")
        self.assertEqual(len(rows), 2, "executions are an append log — history of outcomes")
        self.assertEqual({row["status"] for row in rows}, {"failed", "success"})
        bad = self.client.post("/v1/execution", json={
            "user_id": "u_ex", "canvas_id": "cv-ex", "status": "exploded",
        }).json()
        self.assertEqual(bad.get("error"), "unknown_status")
        rows = service.store.list_executions("u_ex", "cv-ex")
        self.assertEqual(len(rows), 2, "invalid status must not be written")

    def test_executions_isolated_per_user_and_canvas(self) -> None:
        self.client.post("/v1/execution", json={
            "user_id": "u_exA", "canvas_id": "shared", "status": "success"})
        self.client.post("/v1/execution", json={
            "user_id": "u_exB", "canvas_id": "shared", "status": "failed"})
        service = self.client.app.state.service
        self.assertEqual(len(service.store.list_executions("u_exA", "shared")), 1)
        self.assertEqual(len(service.store.list_executions("u_exB", "shared")), 1)
        self.assertEqual(len(service.store.list_executions("u_exA")), 1)


if __name__ == "__main__":
    unittest.main()

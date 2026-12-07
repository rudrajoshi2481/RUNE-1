"""Admin analytics endpoint: real-time metrics over the feedback store."""
import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import tempfile
from fastapi.testclient import TestClient
from runbook_rec.server.app import create_app
from runbook_rec.server.config import ServerConfig


class AdminAnalyticsTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.mkdtemp()
        cfg = ServerConfig(dataset_dir=str(Path(__file__).resolve().parent.parent / "data" / "rune1"),
                           store_path=str(Path(tmp) / "fb.sqlite3"), cache_dir=str(Path(tmp) / "cache"))
        self.client = TestClient(create_app(cfg))

    def test_analytics_shape_and_live_data(self) -> None:
        self.client.post("/v1/feedback", json={"user_id": "analyst_u", "kind": "impression",
                                               "source_type": "custom:a", "candidate_type": "custom:b", "rank_shown": 1})
        self.client.post("/v1/feedback", json={"user_id": "analyst_u", "kind": "accept",
                                               "source_type": "custom:a", "candidate_type": "custom:b", "rank_shown": 1})
        self.client.post("/v1/transition", json={"user_id": "analyst_u", "source_type": "custom:a", "target_type": "custom:b"})
        r = self.client.get("/v1/admin/analytics")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        for key in ("store", "kpis", "funnel", "scorecard", "coverage_gaps", "canvases", "executions"):
            self.assertIn(key, data)
        self.assertEqual(data["store"]["backend"], "sqlite")
        self.assertIn("fb.sqlite3", data["store"]["location"])
        self.assertGreaterEqual(data["kpis"]["events"], 2)
        self.assertEqual(data["funnel"].get("accept"), 1)
        self.assertGreaterEqual(data["funnel"].get("impression", 0), 1)
        self.assertEqual(data["rank_acceptance"].get("1"), 1)
        self.assertTrue(any(r.get("rank") == "1" for r in data.get("rank_acceptance_rates") or []))
        self.assertIn("hourly_volume_by_kind", data)
        self.assertIn("learning_curve", data)
        self.assertIn("usage", data)
        self.assertIn("by_domain_tag", data["usage"])
        self.assertIn("by_pack", data["usage"])
        self.assertGreaterEqual(data["kpis"]["learned_transition_pairs"], 1)

    def test_store_describe_redacts_nothing_for_sqlite_and_reports_backend(self) -> None:
        data = self.client.get("/v1/admin/analytics").json()
        self.assertNotIn("***", data["store"]["location"])  # sqlite path needs no redaction


if __name__ == "__main__":
    unittest.main()

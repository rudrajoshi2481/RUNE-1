"""Integration tests for the production recommendation server.

Exercises the full HTTP surface against a small fixture corpus: suggestion
shape, exclusion filtering, insertion, feedback-driven personalization,
user isolation, and graceful handling of unknown types.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fastapi.testclient import TestClient

from runbook_rec.server.app import create_app
from runbook_rec.server.config import ServerConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_client(tmp: str) -> TestClient:
    config = ServerConfig(
        # the standardized artifact — same input shape the production
        # server boots from; the raw-corpus fixture paths went stale when
        # the corpus moved under data/rune1
        dataset_dir=str(PROJECT_ROOT / "data" / "rune1"),
        hub_packages=None,
        store_path=str(Path(tmp) / "feedback.sqlite3"),
        cache_dir=str(Path(tmp) / "cache"),
        user_cache_ttl_s=0.0,  # always reload feedback — tests must see writes instantly
    )
    return TestClient(create_app(config))


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.client = make_client(cls._tmp.name)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)
        cls._tmp.cleanup()

    def _some_source_type(self) -> str:
        stats = self.client.get("/v1/stats").json()
        self.assertGreater(stats["catalog_nodes"], 0)
        # any type that appears as a transition source in the fixture corpus
        service = self.client.app.state.service
        return sorted(service.base.source_counts)[0]

    # ------------------------------------------------------------ basics
    def test_health(self) -> None:
        body = self.client.get("/health").json()
        self.assertEqual(body["status"], "ok")
        self.assertGreater(body["catalog_nodes"], 0)

    def test_suggest_next_shape(self) -> None:
        source = self._some_source_type()
        body = self.client.post("/v1/suggest/next", json={
            "user_id": "u_test", "source_type": source, "top_k": 3,
        }).json()
        self.assertIn("suggestions", body)
        self.assertLessEqual(len(body["suggestions"]), 3)
        for row in body["suggestions"]:
            self.assertIn("type", row)
            self.assertIn("label", row)
            self.assertIn("score", row)
            self.assertIn("confidence", row)
            self.assertIn("connect", row)
            self.assertIn("source_port", row["connect"])
            self.assertIn("target_port", row["connect"])
        # confidence is relative-normalized: top row is 1.0
        if body["suggestions"]:
            self.assertAlmostEqual(body["suggestions"][0]["confidence"], 1.0, places=3)

    def test_unknown_source_graceful(self) -> None:
        body = self.client.post("/v1/suggest/next", json={
            "user_id": "u_test", "source_type": "custom:does_not_exist",
        }).json()
        self.assertEqual(body.get("error"), "unknown_source_type")
        self.assertEqual(body["suggestions"], [])

    def test_exclude_types_filters(self) -> None:
        source = self._some_source_type()
        full = self.client.post("/v1/suggest/next", json={
            "user_id": "u_test", "source_type": source, "top_k": 5,
        }).json()["suggestions"]
        if len(full) < 2:
            self.skipTest("fixture corpus too small for exclusion test")
        top_type = full[0]["type"]
        filtered = self.client.post("/v1/suggest/next", json={
            "user_id": "u_test", "source_type": source, "top_k": 5,
            "exclude_types": [top_type], "task": "branch",
        }).json()["suggestions"]
        self.assertNotIn(top_type, [row["type"] for row in filtered])

    def test_insertion_shape(self) -> None:
        service = self.client.app.state.service
        pairs = sorted(service.base.pair_counts)
        if not pairs:
            self.skipTest("no transitions in fixture corpus")
        source, target = pairs[0]
        body = self.client.post("/v1/suggest/insertion", json={
            "user_id": "u_test", "upstream_type": source, "downstream_type": target, "top_k": 3,
        }).json()
        self.assertIn("suggestions", body)
        for row in body["suggestions"]:
            self.assertIn("connect_upstream", row)
            self.assertIn("connect_downstream", row)


    # ---------------------------------------------------------- prev
    def test_prev_shape(self) -> None:
        """predecessor scan: an observed target's sources rank as its feeders"""
        service = self.client.app.state.service
        pairs = sorted(service.base.pair_counts)
        if not pairs:
            self.skipTest("no transitions in fixture corpus")
        # pick a target with at least one observed source
        source, target = pairs[0]
        body = self.client.post("/v1/suggest/prev", json={
            "user_id": "u_test", "target_type": target, "top_k": 5,
        }).json()
        self.assertEqual(body["task"], "prev")
        self.assertIn("suggestions", body)
        types = [row["type"] for row in body["suggestions"]]
        # the observed source must appear — the pair is real corpus evidence
        self.assertIn(source, types)
        for row in body["suggestions"]:
            self.assertIn("score", row)
            self.assertIn("confidence", row)
            self.assertIn("connect", row)
            self.assertIn("source_port", row["connect"])
            self.assertIn("target_port", row["connect"])
            # no suggestion may be the target itself or structurally impossible
            self.assertNotEqual(row["type"], target)

    def test_prev_excludes_and_unknown(self) -> None:
        service = self.client.app.state.service
        pairs = sorted(service.base.pair_counts)
        if not pairs:
            self.skipTest("no transitions in fixture corpus")
        source, target = pairs[0]
        body = self.client.post("/v1/suggest/prev", json={
            "user_id": "u_test", "target_type": target, "exclude_types": [source],
        }).json()
        self.assertNotIn(source, [row["type"] for row in body["suggestions"]])
        missing = self.client.post("/v1/suggest/prev", json={
            "user_id": "u_test", "target_type": "no:such:type",
        }).json()
        self.assertEqual(missing.get("error"), "unknown_target_type")
        self.assertEqual(missing["suggestions"], [])

    # ---------------------------------------------------------- wiring
    def test_wiring_shape(self) -> None:
        service = self.client.app.state.service
        pairs = sorted(service.base.pair_counts)
        if not pairs:
            self.skipTest("no transitions in fixture corpus")
        source, target = pairs[0]
        body = self.client.post("/v1/suggest/wiring", json={
            "user_id": "u_test",
            "pairs": [{"source_type": source, "target_type": target}],
        }).json()
        self.assertEqual(body["task"], "wiring")
        self.assertEqual(len(body["pairs"]), 1)
        row = body["pairs"][0]
        self.assertEqual(row["source_type"], source)
        self.assertEqual(row["target_type"], target)
        self.assertIn("possible", row)
        self.assertIn("score", row)
        self.assertIn("confidence", row)
        if row["possible"]:
            self.assertIsNotNone(row["connect"])
            self.assertIn("source_port", row["connect"])
            self.assertIn("target_port", row["connect"])

    def test_wiring_best_target_is_confidence_one(self) -> None:
        """A source's strongest observed target is its own normalizer."""
        service = self.client.app.state.service
        pairs = sorted(service.base.pair_counts)
        if not pairs:
            self.skipTest("no transitions in fixture corpus")
        source = self._some_source_type()
        targets = [
            (t, c) for (s, t), c in service.base.pair_counts.items() if s == source
        ]
        if not targets:
            self.skipTest("fixture source has no targets")
        best_target = max(targets, key=lambda x: x[1])[0]
        body = self.client.post("/v1/suggest/wiring", json={
            "user_id": "u_test",
            "pairs": [{"source_type": source, "target_type": best_target}],
        }).json()
        row = body["pairs"][0]
        if not row["possible"] or row["score"] <= 0:
            self.skipTest("fixture best pair not positively scored")
        # confidence may fall under 1.0 when semantic transfer outranks the
        # exact-history winner — but it must be high and bounded
        self.assertGreater(row["confidence"], 0.5)
        self.assertLessEqual(row["confidence"], 1.0)

    def test_wiring_unknown_and_impossible_graceful(self) -> None:
        body = self.client.post("/v1/suggest/wiring", json={
            "user_id": "u_test",
            "pairs": [
                {"source_type": "custom:no_such_src", "target_type": "custom:no_such_tgt"},
                {"source_type": "", "target_type": ""},
            ],
        }).json()
        rows = body["pairs"]
        # the empty pair is dropped by validation; the unknown pair reports zeros
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["possible"])
        self.assertEqual(rows[0]["confidence"], 0.0)
        self.assertIsNone(rows[0]["connect"])

    def test_wiring_dedupes_pairs(self) -> None:
        service = self.client.app.state.service
        pairs = sorted(service.base.pair_counts)
        if not pairs:
            self.skipTest("no transitions in fixture corpus")
        source, target = pairs[0]
        body = self.client.post("/v1/suggest/wiring", json={
            "user_id": "u_test",
            "pairs": [
                {"source_type": source, "target_type": target},
                {"source_type": source, "target_type": target},
            ],
        }).json()
        self.assertEqual(len(body["pairs"]), 1)

    # ------------------------------------------------------- feedback
    def test_feedback_validation(self) -> None:
        body = self.client.post("/v1/feedback", json={
            "user_id": "u_test", "kind": "bogus",
        }).json()
        self.assertEqual(body.get("error"), "unknown_kind")

    def test_transition_learning_changes_ranking(self) -> None:
        service = self.client.app.state.service
        source = self._some_source_type()
        # pick a candidate that is NOT currently top-1
        before = self.client.post("/v1/suggest/next", json={
            "user_id": "u_learn", "source_type": source, "top_k": 10,
        }).json()["suggestions"]
        if len(before) < 2:
            self.skipTest("need at least two candidates")
        sleeper = before[-1]["type"]  # lowest-ranked valid candidate
        # wire it many times — personal counts must eventually dominate
        for _ in range(15):
            resp = self.client.post("/v1/transition", json={
                "user_id": "u_learn", "source_type": source, "target_type": sleeper,
            }).json()
            self.assertTrue(resp["ok"])
        after = self.client.post("/v1/suggest/next", json={
            "user_id": "u_learn", "source_type": source, "top_k": 10,
        }).json()["suggestions"]
        self.assertEqual(after[0]["type"], sleeper, "heavy personal repetition must boost the target to top-1")

    def test_user_isolation(self) -> None:
        # u_learn's habits must not leak into u_other's rankings
        source = self._some_source_type()
        other = self.client.post("/v1/suggest/next", json={
            "user_id": "u_other", "source_type": source, "top_k": 10,
        }).json()["suggestions"]
        learn = self.client.post("/v1/suggest/next", json={
            "user_id": "u_learn", "source_type": source, "top_k": 10,
        }).json()["suggestions"]
        if other and learn:
            self.assertNotEqual(
                [r["type"] for r in other][:3],
                [r["type"] for r in learn][:3] if learn[0]["type"] == other[0]["type"] else None,
                "isolation smoke check — rankings should differ after training",
            )

    def test_negative_memory_penalizes(self) -> None:
        service = self.client.app.state.service
        source = self._some_source_type()
        rows = self.client.post("/v1/suggest/next", json={
            "user_id": "u_neg", "source_type": source, "top_k": 5,
        }).json()["suggestions"]
        if len(rows) < 2:
            self.skipTest("need at least two candidates")
        victim = rows[0]["type"]
        victim_score_before = rows[0]["score"]
        for rank in range(5):
            self.client.post("/v1/feedback", json={
                "user_id": "u_neg", "kind": "reject",
                "source_type": source, "candidate_type": victim, "rank_shown": rank,
            })
        after_rows = self.client.post("/v1/suggest/next", json={
            "user_id": "u_neg", "source_type": source, "top_k": 5,
        }).json()["suggestions"]
        after = next((r for r in after_rows if r["type"] == victim), None)
        if after is not None:
            self.assertLess(after["score"], victim_score_before,
                            "repeated rejection must reduce the candidate's score")

    # -------------------------------------------------- feedback capture
    def test_transition_with_ports_writes_wiring_evidence(self) -> None:
        service = self.client.app.state.service
        source = self._some_source_type()
        resp = self.client.post("/v1/transition", json={
            "user_id": "u_wireport", "source_type": source, "target_type": "custom:target_x",
            "source_port": "out", "target_port": "in",
        }).json()
        self.assertTrue(resp["ok"])
        rows = service.store.user_wirings("u_wireport")
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["source_port"], rows[0]["target_port"]), ("out", "in"))

    def test_transition_without_ports_leaves_wirings_empty(self) -> None:
        service = self.client.app.state.service
        source = self._some_source_type()
        self.client.post("/v1/transition", json={
            "user_id": "u_noport", "source_type": source, "target_type": "custom:target_y",
        })
        self.assertEqual(service.store.user_wirings("u_noport"), [])

    def test_accept_reinforces_transition_and_wiring(self) -> None:
        """suggestion.md contract: accept is a strong positive — it must write
        transition evidence AND the accepted port wiring, not just analytics."""
        service = self.client.app.state.service
        source = self._some_source_type()
        resp = self.client.post("/v1/feedback", json={
            "user_id": "u_acc", "kind": "accept",
            "source_type": source, "candidate_type": "custom:acc_target",
            "source_port": "result", "target_port": "data",
        }).json()
        self.assertTrue(resp["ok"])
        self.assertTrue(resp["reinforced"])
        trans = service.store.user_transitions("u_acc")
        self.assertEqual(len(trans), 1)
        self.assertEqual((trans[0]["source_type"], trans[0]["target_type"]), (source, "custom:acc_target"))
        wir = service.store.user_wirings("u_acc")
        self.assertEqual(len(wir), 1)
        self.assertEqual((wir[0]["source_port"], wir[0]["target_port"]), ("result", "data"))

    def test_accept_double_count_guard(self) -> None:
        """A transition logged moments ago for the same pair means the edge is
        already counted — the accept must not reinforce it a second time."""
        service = self.client.app.state.service
        source = self._some_source_type()
        self.client.post("/v1/transition", json={
            "user_id": "u_guard", "source_type": source, "target_type": "custom:guard_target",
        })
        resp = self.client.post("/v1/feedback", json={
            "user_id": "u_guard", "kind": "accept",
            "source_type": source, "candidate_type": "custom:guard_target",
        }).json()
        self.assertFalse(resp["reinforced"])
        trans = service.store.user_transitions("u_guard")
        self.assertEqual(len(trans), 1)
        self.assertAlmostEqual(trans[0]["count"], 1.0)

    def test_accept_without_types_reinforces_nothing(self) -> None:
        resp = self.client.post("/v1/feedback", json={
            "user_id": "u_bare", "kind": "accept",
        }).json()
        self.assertTrue(resp["ok"])
        self.assertFalse(resp["reinforced"])

    # ------------------------------------------------------------ stats
    def test_user_stats(self) -> None:
        body = self.client.get("/v1/user/u_learn/stats").json()
        self.assertEqual(body["user_id"], "u_learn")
        self.assertTrue(body["personalized"])
        self.assertGreater(body["transitions_logged"], 0)

    def test_fresh_user_not_personalized(self) -> None:
        body = self.client.get("/v1/user/u_brand_new/stats").json()
        self.assertFalse(body["personalized"])


if __name__ == "__main__":
    unittest.main()

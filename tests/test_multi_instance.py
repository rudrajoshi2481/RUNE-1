"""Multi-instance + feedback-integrity tests.

Two RecommendationService objects sharing one feedback store stand in for two
server replicas (or two uvicorn workers): a write handled by one must become
visible to the other without waiting out the full cache TTL, the user-model
cache must stay bounded, and one edge reported through both feedback channels
must be counted once in either order.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from runbook_rec.server.config import ServerConfig
from runbook_rec.server.service import RecommendationService

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_service(tmp: str, store: str, **overrides) -> RecommendationService:
    cfg = ServerConfig(
        dataset_dir=str(PROJECT_ROOT / "data" / "rune1"),
        hub_packages=None,
        store_path=store,
        cache_dir=str(Path(tmp) / "cache"),
        user_cache_ttl_s=60.0,
        **overrides,
    )
    svc = RecommendationService(cfg)
    svc.start()
    return svc


class MultiInstanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.store = str(Path(cls._tmp.name) / "shared.sqlite3")
        cls.a = make_service(cls._tmp.name, cls.store, freshness_probe_s=0.0)
        cls.b = make_service(cls._tmp.name, cls.store, freshness_probe_s=0.0)
        cls.stale = make_service(cls._tmp.name, cls.store, freshness_probe_s=1e9)
        cls.source = sorted(cls.a.base.source_counts)[0]

    @classmethod
    def tearDownClass(cls) -> None:
        for svc in (cls.a, cls.b, cls.stale):
            svc.close()
        cls._tmp.cleanup()

    def _rank_of(self, svc, user, target) -> int | None:
        types = [r["type"] for r in svc.suggest_next(user, self.source, top_k=20)["suggestions"]]
        return types.index(target) + 1 if target in types else None

    def test_write_on_one_instance_visible_on_other(self) -> None:
        rows = self.b.suggest_next("u_mi", self.source, top_k=20)["suggestions"]
        if len(rows) < 3:
            self.skipTest("need several candidates")
        sleeper = rows[-1]["type"]
        before = self._rank_of(self.b, "u_mi", sleeper)  # B now caches u_mi's model
        for _ in range(8):
            self.a.record_transition("u_mi", self.source, sleeper)
        self.assertLess(self._rank_of(self.a, "u_mi", sleeper), before)
        self.assertEqual(self._rank_of(self.b, "u_mi", sleeper), self._rank_of(self.a, "u_mi", sleeper),
                         "instance B must observe instance A's write without waiting out the TTL")

    def test_without_probe_other_instance_is_stale(self) -> None:
        """Negative control: with the probe off, the old TTL-only behavior returns."""
        rows = self.stale.suggest_next("u_stale", self.source, top_k=20)["suggestions"]
        if len(rows) < 3:
            self.skipTest("need several candidates")
        sleeper = rows[-1]["type"]
        before = self._rank_of(self.stale, "u_stale", sleeper)
        for _ in range(8):
            self.a.record_transition("u_stale", self.source, sleeper)
        self.assertEqual(self._rank_of(self.stale, "u_stale", sleeper), before)

    def test_user_model_cache_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = make_service(tmp, str(Path(tmp) / "lru.sqlite3"), max_cached_users=3)
            try:
                for i in range(10):
                    svc.suggest_next(f"lru_{i}", self.source, top_k=3)
                self.assertLessEqual(len(svc._user_models), 3)
                self.assertLessEqual(len(svc._probed_at), 3)
                self.assertIn("lru_9", svc._user_models)  # most recent survives
                self.assertNotIn("lru_0", svc._user_models)
            finally:
                svc.close()


class FeedbackDedupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.svc = make_service(cls._tmp.name, str(Path(cls._tmp.name) / "d.sqlite3"))
        cls.source = sorted(cls.svc.base.source_counts)[0]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.svc.close()
        cls._tmp.cleanup()

    def _count(self, user) -> float:
        rows = self.svc.store.user_transitions(user)
        return sum(r["count"] for r in rows)

    def test_accept_then_transition_counts_once(self) -> None:
        acc = self.svc.record_feedback("u_at", "accept", source_type=self.source, candidate_type="custom:x",
                                       source_port="o", target_port="i")
        self.assertTrue(acc["reinforced"])
        tr = self.svc.record_transition("u_at", self.source, "custom:x", source_port="o", target_port="i")
        self.assertTrue(tr.get("deduped"))
        self.assertEqual(self._count("u_at"), 1.0)
        self.assertEqual(self.svc.store.user_wirings("u_at")[0]["count"], 1.0)

    def test_transition_then_accept_counts_once(self) -> None:
        self.svc.record_transition("u_ta", self.source, "custom:y")
        acc = self.svc.record_feedback("u_ta", "accept", source_type=self.source, candidate_type="custom:y")
        self.assertFalse(acc["reinforced"])
        self.assertEqual(self._count("u_ta"), 1.0)

    def test_manual_transitions_never_deduped_against_each_other(self) -> None:
        """Only the accept<->transition channel overlap is absorbed; two real
        manual wirings of the same pair (legitimate fan-out) both count."""
        self.svc.record_transition("u_mm", self.source, "custom:z")
        tr = self.svc.record_transition("u_mm", self.source, "custom:z")
        self.assertFalse(tr.get("deduped", False))
        self.assertEqual(self._count("u_mm"), 2.0)

    def test_accept_outside_window_counts_again(self) -> None:
        original = self.svc.config.accept_reinforce_window_s
        self.svc.config.accept_reinforce_window_s = 0.0
        try:
            self.svc.record_feedback("u_win", "accept", source_type=self.source, candidate_type="custom:w")
            tr = self.svc.record_transition("u_win", self.source, "custom:w")
        finally:
            self.svc.config.accept_reinforce_window_s = original
        self.assertFalse(tr.get("deduped", False))
        self.assertEqual(self._count("u_win"), 2.0)

    def test_reinforced_tag_persisted_on_event(self) -> None:
        self.svc.record_feedback("u_tag", "accept", source_type=self.source, candidate_type="custom:t")
        row = self.svc.store.db.execute(
            "SELECT meta_json FROM events WHERE user_id='u_tag' AND kind='accept'").fetchone()
        self.assertIn('"reinforced": true', row[0])


if __name__ == "__main__":
    unittest.main()

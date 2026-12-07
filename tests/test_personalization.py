"""Synthetic tests for the personalization + feedback foundation."""
import math
import tempfile
import time
import unittest
from pathlib import Path

from runbook_rec.personalization import FeedbackStore, PersonalizedSemanticTransfer, HALF_LIFE_DAYS

NOW = time.time()
DAY = 86400.0


def fresh_store():
    tmp = tempfile.mkdtemp()
    return FeedbackStore(Path(tmp) / "fb.sqlite3")


class FeedbackStoreTest(unittest.TestCase):
    def test_event_logging_and_acceptance_rate(self):
        s = fresh_store()
        for _ in range(3):
            s.log_event("u1", "accept", source_type="A", candidate_type="B")
        s.log_event("u1", "reject", source_type="A", candidate_type="C")
        self.assertAlmostEqual(s.acceptance_rate("u1"), 0.75)
        self.assertIsNone(s.acceptance_rate("u2"))  # unseen user
        s.close()

    def test_negative_memory_counts_rejects(self):
        s = fresh_store()
        s.log_event("u1", "reject", source_type="A", candidate_type="X")
        s.log_event("u1", "ignore", source_type="A", candidate_type="X")
        s.log_event("u1", "accept", source_type="A", candidate_type="Y")
        neg = s.negative_memory("u1")
        self.assertEqual(neg[("A", "X")], 2)
        self.assertEqual(neg[("A", "Y")], 0)
        s.close()

    def test_recency_weighting_decays_half_per_month(self):
        s = fresh_store()
        s.log_transition("u1", "A", "B", ts=NOW)                      # fresh
        s.log_transition("u1", "A", "C", ts=NOW - HALF_LIFE_DAYS*DAY) # one half-life old
        rows = {r["target_type"]: r for r in s.user_transitions("u1", now=NOW)}
        ratio = rows["B"]["weight"] / rows["C"]["weight"]
        self.assertAlmostEqual(ratio, 2.0, places=5)
        s.close()

    def test_global_aggregation_across_users(self):
        s = fresh_store()
        s.log_transition("u1", "A", "B", ts=NOW)
        s.log_transition("u2", "A", "B", ts=NOW)
        s.log_transition("u2", "A", "C", ts=NOW)
        g = s.global_transitions(now=NOW)
        self.assertAlmostEqual(g[("A", "B")], 2.0, places=5)
        self.assertAlmostEqual(g[("A", "C")], 1.0, places=5)
        s.close()

    def test_multi_user_isolation(self):
        s = fresh_store()
        s.log_transition("u1", "A", "B", ts=NOW)
        rows2 = s.user_transitions("u2", now=NOW)
        self.assertEqual(rows2, [])
        s.close()


class PersonalizedScoringTest(unittest.TestCase):
    """End-to-end: does feedback actually shift ranking in the right direction?"""

    def _registry(self):
        # minimal registry: A connects structurally to everything
        entry = {"output_ports": [{"id": "out", "dtype": "any"}], "input_ports": [{"id": "in", "dtype": "any"}]}
        return {t: dict(entry, label=t) for t in ("A", "B", "C", "D")}

    def _train_rows(self):
        return [{
            "source_type": "A", "target_type": "B",
            "source_port": "out", "target_port": "in",
            "source_dtype": "any", "target_dtype": "any",
        }]

    def test_personal_repeat_boosts_repeated_target(self):
        s = fresh_store()
        # user habitually wires A->C even though corpus says A->B
        for _ in range(4):
            s.log_transition("u1", "A", "C", ts=NOW)
        model = PersonalizedSemanticTransfer(store=s, user_id="u1")
        model.fit(self._train_rows(), self._registry())
        model.registry = self._registry()
        model.load_feedback()
        s_c = model.score("A", "C")
        s_d = model.score("A", "D")  # neutral candidate
        self.assertGreater(s_c, s_d)
        s.close()

    def test_negative_memory_penalizes_rejected(self):
        s = fresh_store()
        for _ in range(3):
            s.log_event("u1", "reject", source_type="A", candidate_type="B")
        model = PersonalizedSemanticTransfer(store=s, user_id="u1")
        model.fit(self._train_rows(), self._registry())
        model.registry = self._registry()
        model.load_feedback()
        s_b = model.score("A", "B")
        s_d = model.score("A", "D")
        # corpus says A->B but user thrice rejected it: gap must shrink
        base_model = PersonalizedSemanticTransfer()  # no feedback
        base_model.fit(self._train_rows(), self._registry())
        base_model.registry = self._registry()
        gap_personal = s_b - s_d
        gap_base = base_model.score("A", "B") - base_model.score("A", "D")
        self.assertLess(gap_personal, gap_base)
        s.close()

    def test_global_learning_adds_cross_user_evidence(self):
        s = fresh_store()
        for _ in range(5):
            s.log_transition("other_user", "A", "D", ts=NOW)  # crowd behavior
        model = PersonalizedSemanticTransfer(store=s, user_id="u1")
        model.fit(self._train_rows(), self._registry())
        model.registry = self._registry()
        model.load_feedback()
        s_d = model.score("A", "D")
        base = PersonalizedSemanticTransfer()
        base.fit(self._train_rows(), self._registry())
        base.registry = self._registry()
        self.assertGreater(s_d, base.score("A", "D"))
        s.close()

    def test_new_user_gracefully_degrades(self):
        """A user with zero history must get identical scores to the base model."""
        s = fresh_store()
        model = PersonalizedSemanticTransfer(store=s, user_id="brand_new_user")
        model.fit(self._train_rows(), self._registry())
        model.registry = self._registry()
        model.load_feedback()
        base = PersonalizedSemanticTransfer()
        base.fit(self._train_rows(), self._registry())
        base.registry = self._registry()
        for cand in ("B", "C", "D"):
            self.assertAlmostEqual(model.score("A", cand), base.score("A", cand), places=6)
        s.close()

    def test_feedback_never_breaks_self_exclusion(self):
        """Personalization cannot resurrect structurally-excluded candidates."""
        s = fresh_store()
        for _ in range(10):
            s.log_transition("u1", "A", "A", ts=NOW)  # noise: self-transition
        model = PersonalizedSemanticTransfer(store=s, user_id="u1")
        model.fit(self._train_rows(), self._registry())
        model.registry = self._registry()
        model.load_feedback()
        self.assertEqual(model.score("A", "A"), 0.0)  # self-loop stays forbidden
        s.close()

    def test_acceptance_metrics_empty_store(self):
        s = fresh_store()
        self.assertIsNone(s.acceptance_rate("nobody"))
        self.assertEqual(dict(s.global_transitions()), {})
        s.close()


class WiringEvidenceTest(unittest.TestCase):
    """Port-level wiring capture — the data retraining mines for port prediction."""

    def test_ports_recorded_in_wirings(self):
        s = fresh_store()
        s.log_transition("u1", "A", "B", ts=NOW, source_port="out", target_port="in")
        rows = s.user_wirings("u1", now=NOW)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["source_port"], rows[0]["target_port"]), ("out", "in"))
        self.assertAlmostEqual(rows[0]["count"], 1.0)
        s.close()

    def test_portless_transition_creates_no_wiring(self):
        s = fresh_store()
        s.log_transition("u1", "A", "B", ts=NOW)
        self.assertEqual(s.user_wirings("u1", now=NOW), [])
        s.close()

    def test_partial_ports_create_no_wiring(self):
        s = fresh_store()
        s.log_transition("u1", "A", "B", ts=NOW, source_port="out")  # target missing
        self.assertEqual(s.user_wirings("u1", now=NOW), [])
        s.close()

    def test_port_diversity_preserved_per_type_pair(self):
        """One type pair carried by different port pairs must keep both."""
        s = fresh_store()
        s.log_transition("u1", "A", "B", ts=NOW, source_port="out", target_port="in")
        s.log_transition("u1", "A", "B", ts=NOW, source_port="aux", target_port="cfg")
        rows = s.user_wirings("u1", now=NOW)
        self.assertEqual(len(rows), 2)
        pairs = {(r["source_port"], r["target_port"]) for r in rows}
        self.assertEqual(pairs, {("out", "in"), ("aux", "cfg")})
        # the type-pair row itself still aggregates to 2
        trans = s.user_transitions("u1", now=NOW)
        self.assertEqual(len(trans), 1)
        self.assertAlmostEqual(trans[0]["count"], 2.0)
        s.close()

    def test_global_wirings_aggregates_across_users(self):
        s = fresh_store()
        s.log_transition("u1", "A", "B", ts=NOW, source_port="out", target_port="in")
        s.log_transition("u2", "A", "B", ts=NOW, source_port="out", target_port="in")
        s.log_transition("u2", "A", "B", ts=NOW, source_port="aux", target_port="cfg")
        rows = {(r["source_port"], r["target_port"]): r for r in s.global_wirings(now=NOW)}
        self.assertAlmostEqual(rows[("out", "in")]["count"], 2.0)
        self.assertEqual(rows[("out", "in")]["users"], 2)
        self.assertAlmostEqual(rows[("aux", "cfg")]["count"], 1.0)
        self.assertEqual(rows[("aux", "cfg")]["users"], 1)
        s.close()

    def test_last_transition_ts(self):
        s = fresh_store()
        self.assertIsNone(s.last_transition_ts("u1", "A", "B"))
        s.log_transition("u1", "A", "B", ts=NOW)
        self.assertAlmostEqual(s.last_transition_ts("u1", "A", "B"), NOW, places=3)
        s.close()


if __name__ == "__main__":
    unittest.main()

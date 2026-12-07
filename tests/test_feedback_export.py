"""Tests for the feedback -> training-row export pipeline."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from export_feedback_transitions import export
from runbook_rec.personalization import FeedbackStore

NOW = time.time()


def build_store() -> str:
    tmp = tempfile.mkdtemp()
    path = str(Path(tmp) / "fb.sqlite3")
    s = FeedbackStore(path)
    # u1 wires A->B three times: twice as out->in, once with no ports recorded
    s.log_transition("u1", "A", "B", ts=NOW, source_port="out", target_port="in")
    s.log_transition("u1", "A", "B", ts=NOW, source_port="out", target_port="in")
    s.log_transition("u1", "A", "B", ts=NOW)
    # u1 wires A->C once portless
    s.log_transition("u1", "A", "C", ts=NOW)
    # u2 reinforces the same wiring once
    s.log_transition("u2", "A", "B", ts=NOW, source_port="out", target_port="in")
    # negative evidence: one reject with ports in meta, one bare reject
    s.log_event("u1", "reject", source_type="A", candidate_type="B",
                meta={"source_port": "aux", "target_port": "cfg"})
    s.log_event("u1", "reject", source_type="A", candidate_type="D")
    s.close()
    return path


class FeedbackExportTest(unittest.TestCase):
    def test_distribution_accounting_no_double_count(self):
        rows, _wir, _rep = export(build_store(), {}, cap=5)
        ab = [r for r in rows if (r["source_type"], r["target_type"]) == ("A", "B")]
        ported = [r for r in ab if r["source_port"] == "out"]
        portless = [r for r in ab if not r["source_port"]]
        # ported evidence: u1 twice + u2 once = 3 copies; remainder: u1's one
        # portless wiring = 1 copy. Total equals true evidence, nothing twice.
        self.assertEqual(len(ported), 3)
        self.assertEqual(len(portless), 1)
        self.assertEqual(len(ab), 4)

    def test_cap_bounds_frequency_expansion(self):
        tmp = tempfile.mkdtemp()
        path = str(Path(tmp) / "fb.sqlite3")
        s = FeedbackStore(path)
        for _ in range(20):
            s.log_transition("u1", "A", "B", ts=NOW)
        s.close()
        rows, _wir, _rep = export(path, {}, cap=5)
        self.assertEqual(len(rows), 5)

    def test_negative_wiring_evidence_mined(self):
        _rows, wir, _rep = export(build_store(), {}, cap=5)
        neg = [w for w in wir if w["evidence"] == "negative"]
        ported_neg = [w for w in neg if w["source_port"] == "aux"]
        bare_neg = [w for w in neg if not w["source_port"]]
        self.assertEqual(len(ported_neg), 1)
        self.assertEqual(ported_neg[0]["target_port"], "cfg")
        self.assertEqual(len(bare_neg), 1)
        pos = [w for w in wir if w["evidence"] == "positive"]
        self.assertTrue(any(w["count"] == 3.0 and w["users"] == 2 for w in pos))

    def test_rows_are_training_schema_compatible(self):
        rows, _wir, _rep = export(build_store(), {}, cap=5)
        required = {
            "runbook_path", "runbook_id", "edge_id", "source_type", "target_type",
            "source_port", "target_port", "source_dtype", "target_dtype", "dtypes_compatible",
        }
        for row in rows:
            self.assertTrue(required <= set(row), f"missing keys in {sorted(row)}")
            self.assertEqual(row["origin"], "feedback")
            self.assertNotIn("user_id", row)  # anonymized — no raw user ids
            self.assertTrue(row["runbook_path"].startswith("feedback://u/"))

    def test_report_coverage_fields(self):
        _r, _w, rep = export(build_store(), {}, cap=5)
        self.assertIn("types_not_in_corpus", rep)
        self.assertIn("wiring_evidence_positive", rep)
        self.assertGreaterEqual(rep["wiring_evidence_positive"], 1)
        self.assertGreaterEqual(rep["wiring_evidence_negative"], 2)


if __name__ == "__main__":
    unittest.main()

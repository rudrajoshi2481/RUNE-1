"""Canvas S3 backup unit tests — no real AWS."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from runbook_rec.s3_backup import CanvasS3Backup


class S3BackupTests(unittest.TestCase):
    def test_disabled_when_no_bucket(self):
        b = CanvasS3Backup(bucket="")
        self.assertFalse(b.enabled)
        b.put_snapshot("u1", "c1", version=1, checksum="abc", graph={"nodes": []})

    def test_key_layout(self):
        b = CanvasS3Backup(bucket="bucket", prefix="users")
        self.assertEqual(
            b.key("uid", "cid", "latest.runbook.json"),
            "users/uid/canvases/cid/latest.runbook.json",
        )

    def test_put_writes_latest_and_versioned(self):
        b = CanvasS3Backup(bucket="bucket", prefix="users")
        client = MagicMock()
        with patch.object(b, "_get_client", return_value=client):
            b.put_snapshot(
                "alice",
                "canvas-1",
                version=3,
                checksum="deadbeefcafebabe",
                graph={"id": "canvas-1", "nodes": [], "edges": []},
                title="Demo",
                status="updated",
            )
        self.assertEqual(client.put_object.call_count, 2)
        keys = {c.kwargs["Key"] for c in client.put_object.call_args_list}
        self.assertIn("users/alice/canvases/canvas-1/latest.runbook.json", keys)
        self.assertIn("users/alice/canvases/canvas-1/v3-deadbeefcafe.runbook.json", keys)
        body = json.loads(client.put_object.call_args_list[0].kwargs["Body"])
        self.assertEqual(body["user_id"], "alice")
        self.assertEqual(body["version"], 3)
        self.assertEqual(body["id"], "canvas-1")

    def test_unchanged_skips_write(self):
        b = CanvasS3Backup(bucket="bucket")
        client = MagicMock()
        with patch.object(b, "_get_client", return_value=client):
            b.put_snapshot(
                "alice", "c1", version=1, checksum="x", graph={}, status="unchanged",
            )
        client.put_object.assert_not_called()


if __name__ == "__main__":
    unittest.main()

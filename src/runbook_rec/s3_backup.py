"""Best-effort per-user canvas snapshot archive to S3.

Hot path remains Postgres (RUNBOOK_STORE). After a successful upsert this
module writes training-ready .runbook JSON under:

  s3://{bucket}/{prefix}/{uid}/canvases/{canvas_id}/latest.runbook.json
  s3://{bucket}/{prefix}/{uid}/canvases/{canvas_id}/v{version}-{checksum12}.runbook.json

Failures are logged and never raised into the request path — a blip on S3
must not break the canvas UX. Env:

  RUNBOOK_S3_BUCKET   required to enable (empty = no-op)
  RUNBOOK_S3_PREFIX   default "users"
  RUNBOOK_S3_REGION   optional; falls through to AWS default chain
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any

log = logging.getLogger(__name__)


class CanvasS3Backup:
    def __init__(
        self,
        bucket: str | None = None,
        prefix: str = "users",
        region: str | None = None,
    ) -> None:
        self.bucket = (bucket or os.environ.get("RUNBOOK_S3_BUCKET") or "").strip()
        self.prefix = (prefix or os.environ.get("RUNBOOK_S3_PREFIX") or "users").strip().strip("/")
        self.region = region or os.environ.get("RUNBOOK_S3_REGION") or None
        self._client = None
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.bucket)

    def _get_client(self):
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is not None:
                return self._client
            try:
                import boto3
            except ImportError as e:
                raise RuntimeError(
                    "RUNBOOK_S3_BUCKET set but boto3 is not installed "
                    "(add boto3 to the serve image)"
                ) from e
            kwargs = {}
            if self.region:
                kwargs["region_name"] = self.region
            self._client = boto3.client("s3", **kwargs)
            return self._client

    def key(self, user_id: str, canvas_id: str, name: str) -> str:
        return f"{self.prefix}/{user_id}/canvases/{canvas_id}/{name}"

    def put_snapshot(
        self,
        user_id: str,
        canvas_id: str,
        *,
        version: int,
        checksum: str,
        graph: Any,
        title: str | None = None,
        status: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        if status == "unchanged":
            # checksum-identical re-save — skip S3 write
            return
        payload = {
            "id": canvas_id,
            "name": title,
            "user_id": user_id,
            "version": version,
            "checksum": checksum,
        }
        if isinstance(graph, dict):
            payload.update({k: v for k, v in graph.items() if k not in payload})
        else:
            payload["graph"] = graph
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        short = (checksum or "none")[:12]
        keys = [
            self.key(user_id, canvas_id, "latest.runbook.json"),
            self.key(user_id, canvas_id, f"v{version}-{short}.runbook.json"),
        ]
        try:
            client = self._get_client()
            for key in keys:
                client.put_object(
                    Bucket=self.bucket,
                    Key=key,
                    Body=body,
                    ContentType="application/json",
                )
        except Exception:
            log.exception(
                "s3 canvas backup failed user=%s canvas=%s version=%s",
                user_id, canvas_id, version,
            )

    def put_snapshot_async(self, *args: Any, **kwargs: Any) -> None:
        if not self.enabled:
            return
        threading.Thread(
            target=self.put_snapshot,
            args=args,
            kwargs=kwargs,
            daemon=True,
            name="rune-s3-backup",
        ).start()

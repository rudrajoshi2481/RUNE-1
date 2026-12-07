# RUNE-1 production distribution

Ship the **precomputed model**, never fit in production.

## What's here

| file | purpose |
|---|---|
| `Dockerfile.slim` | torch-free production image with the model bundle baked in |
| `requirements-serve-slim.txt` | numpy + fastapi + uvicorn + psycopg only — no torch/transformers |
| `docker-compose.yml` | postgres + server replicas + nginx gateway; doubles as the Postgres verification rig |
| `env.production.example` | every config knob, documented |
| `nginx.conf` | least-config round-robin across replicas |

## The production contract

```
offline (laptop/CI):                production:
  export_model_bundle.py   ──►        RUNBOOK_MODEL_BUNDLE → load (~0.06s boot)
  dist/model_bundle/                  no torch, no fitting, no embeddings compute
```

- Boot measured: **1.84s fit-at-boot → 0.06s bundle** (warm cache; cold-start fit is ~100s)
- Bundle serving is **byte-identical** to fit-at-boot (pinned in `test_model_bundle.py`)
- Torch-free serving proven in a blocked-import subprocess test — the slim image carries neither torch nor transformers (~700MB smaller)
- Bundle integrity: sha256 per file in `manifest.json`, verified at load — corrupt artifacts fail loudly at boot
- Rebuild the bundle whenever training data or model code changes: `.venv/bin/python scripts/export_model_bundle.py`

## Run it

```bash
cd deploy
docker compose up --build --scale server=2   # postgres + 2 replicas + nginx on :8300
curl localhost:8300/health
```

On AWS: drop the `db` service, point `RUNBOOK_STORE` at RDS instead —
`postgres://user:pass@<rds-host>:5432/rune1`. Inject the password from
Secrets Manager at container start; never bake it into the image.

## Postgres backend — verified against postgres:16 (2026-12-07)

- full interface functional: events, transitions, wirings, canvases (upsert
  semantics), executions
- **transaction poisoning fixed**: a failed write now rolls back instead of
  wedging the connection (`InFailedSqlTransaction` on everything after)
- **failover resilience**: connection-level errors reconnect + retry once
  transparently (verified against `docker restart` mid-stream); logic errors
  are never retried. Accepted risk documented in `storage.py`: a write whose
  ack was lost may double-count on retry — strictly better than losing feedback

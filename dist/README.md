# RUNE-1 — production distribution (self-contained)

Ships the precomputed model. Production never fits or recomputes.

## Contents
- `model_bundle/` — the model. Point `RUNBOOK_MODEL_BUNDLE` at it (or bake into the image).
- `deploy/` — `Dockerfile.slim` (torch-free, bundle baked in), `docker-compose.yml`,
  `nginx.conf`, `env.production.example`, `README.md` with verified numbers.

## Deploy in 3 steps
```bash
cp deploy/env.production.example .env   # set RUNBOOK_STORE=postgres://... and tuning
cd deploy && docker compose up --build --scale server=2
curl localhost:8300/health
```
On AWS: drop the compose `db` service, point `RUNBOOK_STORE` at RDS, inject the
password from Secrets Manager at container start.

## Retrain/update cycle
In the source repo: `python scripts/export_model_bundle.py` → replace `model_bundle/` here →
roll replicas. The feedback database is untouched by model updates.

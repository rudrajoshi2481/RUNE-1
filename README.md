# RUNE-1 — Runbook Understanding & Next-node Engine

A workflow copilot for [Sorcery Studio]: recommends the next node, suggests
insertions and branches, wires ports, and personalizes to each scientist's
habits in real time — with zero training infrastructure, no GPU, and a
feedback flywheel that makes every user's copilot their own.

*Runes are symbols cast in sequence — literally what the model predicts.*

## Measured performance (strict holdout, full 962-node catalog)

| capability | accuracy |
|---|---|
| next node | 69-71% top-1 / **90-92% top-3** |
| insertion (A→?→C) | 69% top-1 / 90% top-3 |
| branch suggestion | 54% top-1 / 77% top-3 |
| port wiring | 88-97% |
| cold-start (never-used catalog node) | 28% top-1 / 53% top-3 — the only component that can do this at all |
| serving latency | p50 ≈ 7ms single-user; 0% errors at 4,000 concurrent simulated users |
| memory | ~650MB per worker |

## Why no neural network?

Every architecture was benchmarked — GCNs, GAT variants, pair classifiers —
against counting + frozen embeddings. At real-world workflow-corpus scale the
neural models statistically tie the simple system (0.70 vs 0.69 acc@1) while
being architecturally incapable of cold-start (0.00 vs 0.28), requiring 2GB of
torch in production, and updating in retraining cycles instead of milliseconds.
The full ablation record is in `Project.md` — 30+ controlled experiments,
architecture sweeps, transfer validation, load testing. RUNE-1 ships the
system that won on evidence, not on fashion.

## Architecture

```
semantic_transfer (next-node/branch)  — counting + MiniLM cosine arithmetic
type_markov composition (insertion)   — structure beats meaning in the middle
port rules + memorized wiring         — 97% memorized / 81% generalized
FeedbackStore                         — per-user events, recency-weighted,
                                        negative memory, global learning
```

## Run it

The dataset (`data/rune1/`) is distributed separately — download it from
the project Google Drive and place it at `data/rune1/` (it is gitignored;
this repo is code-only). All research corpora and hub dumps are likewise
local artifacts, not part of this repository.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements-serve.txt

# production: boot from the standardized dataset artifact
RUNBOOK_DATASET=data/rune1 \
RUNBOOK_STORE=postgres://user:pass@host:5432/rune \   # or a sqlite path
RUNBOOK_HUB_URL=http://your-hub:8091 \                # optional live catalog
RUNBOOK_CACHE_DIR=/var/cache/rune1 \
.venv/bin/python src/serve.py                         # :8300
```

Endpoints: `POST /v1/suggest/next` · `POST /v1/suggest/insertion` ·
`POST /v1/feedback` · `POST /v1/transition` · `GET /v1/stats` ·
`GET /v1/user/{id}/stats` · `GET /v1/metrics` · `GET /health`

Multi-instance: point every replica at the same `postgres://` store —
feedback written against one instance shapes recommendations on all.
`tools/start_server.sh <port> <workers>` for multi-worker single-host.

## The dataset (`data/rune1/`)

Self-contained, checksummed, versioned: `catalog.jsonl` (962 nodes with ports
and metadata), `transitions.jsonl` (3,346 prior wirings), `manifest.json`.
The server boots from this artifact alone; regenerable via
`src/build_rune1_dataset.py`.

## Development

```bash
uv pip install --python .venv/bin/python -r requirements-ml.txt
.venv/bin/python -m unittest discover -s src -p 'test_*.py'   # 69 tests
```

`AGENTS.md` — reproduction commands · `Project.md` — the full scientific
record · `tools/` — load-test harnesses and server runners.

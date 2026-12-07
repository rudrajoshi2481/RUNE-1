# Runbook recommender experiments

## Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-ml.txt
```

`requirements-ml.txt` installs CUDA-enabled PyTorch 2.5.1, NumPy, Transformers, RDKit, and Pillow. On this machine PyTorch detects a GTX 1050 Ti (compute capability 6.1) and `torch.cuda.is_available()` is true. Text embeddings use `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) with SQLite caching in `runbook_rec/embeddings.py`. If MiniLM extraction fails, recommenders fall back to lexical similarity.

## Verification

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
```

The scale tests synthesize 500 runbooks over 1000 node types and also validate the generated RDKit corpus when `generated/rdkit` exists.

## Main commands

```bash
# Build inspectable preprocessing artifacts for the two hand-written smoke-test runbooks
.venv/bin/python scripts/build_dataset.py --data data/main.runbook data/docking.runbook --out trash/dataset_manual

# Build artifacts and evaluate the imported Sorcery workspace corpus
.venv/bin/python scripts/build_dataset.py --data data/sorcery_workspace/runbook --out trash/dataset_sorcery_imported
.venv/bin/python scripts/run_experiments.py --data data/sorcery_workspace/runbook --trash trash --split random-runbook --run-tag sorcery_imported
.venv/bin/python scripts/run_experiments.py --data data/sorcery_workspace/runbook --trash trash --split random-edge --run-tag sorcery_imported
.venv/bin/python scripts/evaluate_insertion.py --data data/sorcery_workspace/runbook --trash trash --split runbook --models type_markov logistic_pair

# Build the SQLite semantic node-vector catalog from runbook-extracted nodes.
# Optionally merge Studio's installed custom-node catalog (read-only) as
# cold-start/catalog-only nodes. The example query should rank docking nodes first.
.venv/bin/python scripts/build_node_db.py \
  --data data/sorcery_workspace/runbook \
  --studio-db /home/rudra/.sorcery/users/9d61a5ea70d4c663/db.sqlite \
  --out trash/node_db/sorcery_merged_nodes.sqlite3 \
  --query "dock a small molecule ligand into a protein receptor" \
  --port-query "docked ligand poses" \
  --top-k 5

# Evaluate semantic cold-start transfer against the merged runbook+Studio catalog
.venv/bin/python scripts/run_experiments.py \
  --data data/sorcery_workspace/runbook \
  --studio-db /home/rudra/.sorcery/users/9d61a5ea70d4c663/db.sqlite \
  --trash trash --split random-runbook --models semantic_transfer --run-tag merged_catalog

# Generate 500 validated synthetic RDKit workflow runbooks using Studio's nodepack validator
.venv/bin/python scripts/generate_rdkit_corpus.py --count 500 --out generated/rdkit

# Build artifacts for the generated RDKit corpus
.venv/bin/python scripts/build_dataset.py --data generated/rdkit --out trash/dataset_rdkit

# Generate a reduced corpus and execution-validate it through Studio's orchestrator.
# The interpreter must have rdkit installed; this project .venv does.
.venv/bin/python scripts/generate_rdkit_corpus.py --count 32 --out generated/rdkit_reduced
.venv/bin/python scripts/validate_rdkit_execution.py \
  --corpus generated/rdkit_reduced \
  --validated-out generated/rdkit_validated \
  --report trash/rdkit_execution_report.json

# Evaluate the execution-validated reduced corpus; available models include
# type_markov, semantic_transfer, ngram_markov, logistic_pair, neural_pair,
# graph_neural, and semantic_graph_neural
.venv/bin/python scripts/run_experiments.py --data generated/rdkit_validated --trash trash --split random-edge
.venv/bin/python scripts/run_experiments.py --data generated/rdkit_validated --trash trash --split random-edge --models graph_neural
.venv/bin/python scripts/run_experiments.py --data generated/rdkit_validated --trash trash --split random-runbook
.venv/bin/python scripts/run_experiments.py --data generated/rdkit_validated --trash trash --split loo-type-pair

# Evaluate node-insertion recommendation. `--split edge` is pattern recall;
# `--split runbook` and especially `--split template` are stricter holdouts.
.venv/bin/python scripts/evaluate_insertion.py --data generated/rdkit_validated --trash trash --split edge
.venv/bin/python scripts/evaluate_insertion.py --data generated/rdkit_validated --trash trash --split template

# Run the separate node-level semantic component/parameter probe. The dummy
# nodes in semantic_testing are not executable production nodes; they test
# whether MiniLM metadata embeddings capture intent, port, and parameter relationships.
.venv/bin/python src/run_semantic_lab.py

# Generate and compare the context-sensitive semantic dummy corpus. This corpus
# deliberately shares middle nodes across domains so graph context matters.
.venv/bin/python src/generate_semantic_dummy_corpus.py --out generated/semantic_dummy --copies-per-template 8
.venv/bin/python src/compare_semantic_dummy.py --data generated/semantic_dummy --split random-edge
.venv/bin/python src/compare_semantic_dummy.py --data generated/semantic_dummy --split random-runbook --out trash/semantic_dummy_comparison_random_runbook.json

# Run all recommender baselines; each model gets a separate folder under trash/
.venv/bin/python scripts/run_experiments.py --data generated/rdkit --trash trash --split random-edge
.venv/bin/python scripts/run_experiments.py --data generated/rdkit --trash trash --split loo-type-pair
.venv/bin/python scripts/run_experiments.py --data data --trash trash --split loo-edge

# Inspect recommendations for one source node type or unique label substring
.venv/bin/python scripts/recommend.py --data generated/rdkit --source custom:node_0fbab288 --model neural_pair --top-k 5
```

`trash/results.tsv` is the experiment ledger. `transitions.jsonl` is the edge-level supervised dataset, `graphs.jsonl` preserves complete graph context for future GNN/sequence models, `registry.json` is the inferred node registry, and `vocab.json` contains initial index mappings.

## Data caveat

`data/main.runbook` and `data/docking.runbook` are the two original hand-written smoke-test runbooks. `data/sorcery_workspace/` is a copied Sorcery workspace with `runbook/`, `data/`, and `results/` subdirectories; its runbook corpus currently contains 133 runbooks, 241 registry node types, 391 operation transitions, and 198 unique type pairs. Because `data/` now includes that import, do not treat all of `data/` as the small smoke-test corpus. Merging the installed Studio custom-node catalog currently adds 58 catalog nodes, 44 of which overlap the runbook corpus, producing a 255-node merged catalog with 14 catalog-only cold-start nodes.

`generated/rdkit/` is larger scale-infrastructure data: 500 synthetic runbooks generated from 30 validated RDKit node definitions using 16 chemistry-shaped templates. It is useful for testing preprocessing, MiniLM integration, ranking, GPU training, and evaluation scale, but it is still template-generated synthetic data — not evidence of real-world generalization. The imported Sorcery corpus is more diverse, but it has not yet been execution-validated in this project, so metrics on it measure workflow-pattern learning rather than execution correctness.


## Hub catalog and node-vector database

```bash
# Download every published node pack from the extension hub (paginated /v1/packages).
# Writes one JSON per pack plus index.json under data/hub_packages/.
.venv/bin/python scripts/download_hub_catalog.py --hub http://10.0.0.135:8091 --out data/hub_packages

# Build the merged semantic node-vector database (runbook-observed + hub catalog).
# MiniLM runs on CUDA here. Optionally also builds a ChromaDB index.
.venv/bin/python scripts/build_node_db.py \
  --data data/sorcery_workspace/runbook \
  --hub-packages data/hub_packages \
  --out trash/node_db/hub_full_nodes.sqlite3 \
  --chroma-dir trash/chroma_db \
  --query "dock a small molecule ligand into a protein receptor"

# Evaluate against the full 857-node catalog. semantic_transfer is the current
# best model; it lets catalog-only nodes inherit behavior from similar observed nodes.
.venv/bin/python scripts/run_experiments.py --data data/sorcery_workspace/runbook \
  --hub-packages data/hub_packages --trash trash --split random-runbook \
  --models type_markov semantic_transfer --run-tag hubfull
```

`data/hub_packages/` is a raw dump of the testing hub at 10.0.0.135:8091: 95 packs,
660 nodes with ids (683 total node entries, some with null ids that get stable
synthetic `custom:hub_*` types). Re-run the downloader when packs change.
ChromaDB is an optional ANN layer in `runbook_rec/chroma_store.py`; SQLite remains
the canonical store. At <10k nodes brute force is equally fast — Chroma matters
only for scale.


## Plots

```bash
# Regenerate the visualization suite (reads trash/ run artifacts, trains one
# graph_neural probe for the loss curve — takes a few minutes on GPU)
.venv/bin/python scripts/make_plots.py
```

Outputs land in `trash/plots/`: model comparison, cold-start breakdown,
accuracy@k, catalog scaling, corpus composition, embedding-space PCA,
frequency-vs-accuracy, training loss. `matplotlib` is required.

## Personalization layer

`runbook_rec/personalization.py` provides FeedbackStore (SQLite event log + recency-weighted per-user transition stats) and PersonalizedSemanticTransfer (semantic_transfer + bounded per-user/global feedback terms). Run tests: `.venv/bin/python -m unittest src.test_personalization`. Key invariants: new users must score identically to the base model; personalization terms are additive/bounded and never override structural exclusions.

## Project status

See `Project.md` for the current architecture, experiment results, implemented heads, and roadmap.

## Production server

```bash
# Run the recommendation service (env-driven config, see runbook_rec/server/config.py)
RUNBOOK_CORPUS=data/share_runbooks/share_data_runbook \
RUNBOOK_HUB_PACKAGES=data/hub_packages \
.venv/bin/python scripts/serve.py     # :8300, /health + /v1/...
```

Serving stack: fastapi==0.115.6, uvicorn==0.32.1, httpx==0.28.1 (tests).
Production image: `deploy/Dockerfile.slim` (torch-free, bundle baked in); dev serving deps in deploy/requirements-serve-slim.txt.

## Ops tooling (tools/)

Load-testing and serving helpers, run from the repo root:
- `tools/start_server.sh <port> <workers>` — multi-worker production runner
- `tools/serve_multi.py` — uvicorn factory runner (RUNBOOK_WORKERS env)
- `tools/stress_test.py` — concurrency-sweep harness (hammer mode)
- `tools/stress_scale.py` — thousands-of-users async harness (paced mode)
- `tools/run_wave.sh <tag> <models...>` — parallel experiment waves

## Feedback export (retraining flywheel)

```bash
# Mine the live feedback store into training-compatible rows + wiring evidence.
# Writes <out>.transitions.jsonl / .wirings.jsonl / .report.json
.venv/bin/python src/export_feedback_transitions.py \
  --store trash/feedback.sqlite3 \
  --catalog data/rune1/catalog.jsonl \
  --out trash/feedback_export
```

Feedback contract for clients: exactly ONE channel per materialized edge — `kind=accept` feedback (with types + ports) for suggestion-driven edges, `POST /v1/transition` (with ports) for manual wiring. The server reinforces accepts itself; firing both double-counts. Always send `source_port`/`target_port` when known — type pairs alone cannot retrain port prediction.

## Repository layout (2026-12-07 reorganization)

- `data/sorcery_workspace/` — the imported Sorcery workspace corpus (renamed from `imported_9d61a5ea70d4c663`)
- `data/rune1/` — the standardized catalog/transitions dataset; `data/hub_packages/` hub dump; `data/share_runbooks/` share-corpus; `data/main.runbook` + `data/docking.runbook` smoke fixtures (recreated)
- `trash` — symlink to `genome_studio/trash/rune1/` (all experiment/test outputs land there, incl. embedding cache and the older feedback db)
- `dist/` — self-contained production ship package: `model_bundle/` + `deploy/` + README + VERSION.json

## Production serving

```bash
RUNBOOK_MODEL_BUNDLE=dist/model_bundle .venv/bin/python scripts/serve.py   # boots in ~0.06s, no fitting
```
Postgres: set RUNBOOK_STORE=postgres://user:pass@host:5432/db — backend verified: transaction rollback on error, advisory-lock schema bootstrap, transparent reconnect+single retry on connection failure.

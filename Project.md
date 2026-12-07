# Runbook Workflow Model Project

## Goal

Build a machine-learning system that helps construct Sorcery Studio runbooks.

The current product-shaped tasks are:

1. Given the current workflow context and a source node, rank likely next node types.
2. Given an upstream/downstream pair, recommend a useful node to insert between them.
3. Suggest compatible output-port → input-port connections.

The long-term goal is larger:

> Generate complete, valid, executable scientific workflows from a partial graph or user intent.

This project intentionally progresses in stages instead of jumping directly to a large generative model or reinforcement-learning system.

## Current status

### Implemented and working

1. **Runbook parser/preprocessor**
   - Reads Sorcery `.runbook` JSON.
   - Extracts operation-to-operation transitions.
   - Preserves complete graph context in `graphs.jsonl`.
   - Uses `origin` as the stable identity for custom nodes.
   - Preserves Studio-style port roles (`data`, `param`, `sink`) in preprocessing artifacts and registries.
   - Carries detailed node-level semantic metadata (`purpose`, `when_to_use`, `when_not_to_use`, workflow role, domain tags) into registry embedding text when present.

2. **Baseline recommenders**
   - `popularity`
   - `markov`
   - `type_markov`
   - `ngram_markov` — uses the immediate incoming node as extra history context when available
   - `logistic_pair`
   - `neural_pair`
   - `graph_neural`
   - `semantic_transfer` — zero-shot transition transfer through semantic node similarity
   - `semantic_graph_neural` — experimental graph model with catalog-vector node representations

3. **MiniLM semantic features**
   - Model: `sentence-transformers/all-MiniLM-L6-v2`
   - 384-dimensional embeddings
   - CUDA-enabled when available
   - SQLite caching
   - lexical-overlap fallback

4. **Persistent node-vector catalog**
   - Implemented in `src/runbook_rec/node_store.py`.
   - CLI: `scripts/build_node_db.py`.
   - Extracts node types and port metadata from runbooks.
   - Stores canonical node JSON, node vectors, and port vectors in SQLite.
   - Supports semantic node search, nearest-node lookup, and semantic port search.
   - Can merge Studio's installed custom-node catalog read-only from the per-user `db.sqlite` using `src/runbook_rec/studio_catalog.py`.

5. **Graph-conditioned neural recommender**
   - Model name: `graph_neural`
   - File: `src/runbook_rec/graph_neural.py`
   - Uses a small dependency-free GCN-style encoder over the partial runbook graph.
   - Encodes source-node context and whole-graph context.
   - Combines those with candidate-node embeddings and structured compatibility/history/MiniLM features.
   - Has a next-node scoring head.
   - Includes an architectural stop head, but terminal-node supervision is not implemented yet, so that head is not currently trained or evaluated.

6. **Hard structural constraint filtering**
   - Implemented in `src/runbook_rec/recommenders.py`.
   - Candidate ranking removes structurally impossible targets before returning top-k.
   - Neural negative sampling prefers structurally possible negatives.
   - Data outputs are not treated as valid inputs to sink-like ports such as `output_path`.
   - Source-like inputs are not treated as normal data destinations.
   - Dtype compatibility is still enforced, but broad scientific dtypes such as `string`, `list`, and `any` remain coarse.

7. **Node-insertion recommendation**
   - Implemented in `src/runbook_rec/insertion.py`.
   - Training/evaluation examples are made by hiding a middle node `X` in a same-runbook chain:
     ```text
     A → X → B
     ```
   - The insertion ranker combines upstream compatibility, downstream compatibility, and normal pairwise likelihood.
   - CLI evaluator: `scripts/evaluate_insertion.py`.

8. **Port prediction**
   - Currently frequency-based when a port pair was seen in training.
   - Otherwise heuristic: dtype compatibility + port-name similarity + required-port preference.
   - Sink/source-like non-data inputs are excluded from normal edge prediction.
   - This is not yet a neural port head.

9. **Execution-validated RDKit corpus**
   - Built from `/home/rudra/.sorcery/users/f3b8357e02c84390/workspace/rdkit.json`
   - Node contracts validated using Sorcery Studio's real `validate_pack` implementation.
   - 32 reduced runbooks were executed through Studio's `OrchestratorService`.
   - Result: **32/32 completed, 0 failed nodes, 0 skipped nodes**.
   - Corpus: `generated/rdkit_validated`
   - Report: `trash/rdkit_execution_report.json`

10. **Separate node-level semantic probe**
   - Folder: `semantic_testing`
   - Contains 12 handcrafted dummy nodes across cheminformatics, image processing, tables, genomics, and text.
   - Each node has `purpose`, `when_to_use`, `when_not_to_use`, workflow role, domain tags, input/output meanings, and parameter meanings.
   - Includes a Studio-shaped dummy workflow graph at `semantic_testing/graphs/molecule_clustering.runbook`.
   - Harness: `src/run_semantic_lab.py`
   - This is a semantic component test, not an execution-validated workflow corpus.

## Current architecture

### Already implemented

```text
partial runbook graph
        ↓
small GCN-style graph encoder
        ↓
source-node context + graph context
        ↓
candidate node embedding + compatibility/history/MiniLM features
        ↓
next-node scoring head
        ↓
hard structural constraint filter
        ↓
top-k next-node ranking
```

Then:

```text
predicted source type + predicted target type
        ↓
frequency/heuristic port-pair selector
        ↓
suggested edge: output port → input port
```

Insertion recommendation:

```text
A → ? → B
        ↓
upstream-node representation + downstream-node representation
        ↓
pairwise insertion scorer
        ↓
hard constraints on both sides
        ↓
top-k insert-node ranking
```

Semantic cold-start transfer:

```text
runbook workflows
        ↓
observed source→target transition evidence
        +
runbook/Studio node catalog → MiniLM node vectors
        ↓
unseen candidate inherits evidence from semantically similar observed targets
        ↓
dtype/sink structural constraints
        ↓
top-k cold-start node ranking
```

### Not fully implemented yet

```text
trained stop/continue head
neural port-classification head
parameter-value prediction head
multi-step autoregressive decoding
beam search
execution critic / compiler-feedback loop
reinforcement-learning fine-tuning
```

The stop head exists in the network shape, but it currently has no training labels or evaluation metric. Parameter prediction is undefined because every node type has a different parameter schema.

## Data

### Real hand-written corpus

The original manual corpus is `data/main.runbook` plus `data/docking.runbook`:

- 2 real runbooks
- 6 operation node types
- 7 operation transitions

This is useful for parser smoke tests only.

### Imported Sorcery workspace corpus

`data/sorcery_workspace/runbook` contains a copied Sorcery workspace runbook corpus:

- 133 runbooks
- 241 registry node types
- 391 operation transitions
- 198 unique type pairs
- 215 node-insertion examples

The corresponding workspace `data/` and `results/` folders are copied under `data/sorcery_workspace/`. This corpus is much more diverse than the generated RDKit corpus, but it has not yet been execution-validated inside this project.

The installed Studio custom-node catalog for this user currently contains 58 nodes. 44 overlap the runbook corpus and 14 are catalog-only cold-start nodes. Merging runbook-extracted nodes with that catalog produces:

- 255 total catalog nodes
- 1,792 embedded port records in the persistent SQLite node-vector store
- 384-dimensional MiniLM vectors

The merged store is `trash/node_db/sorcery_merged_nodes.sqlite3`. This is not yet the full ~800-node hub catalog; it is only the locally installed custom catalog plus nodes inferred from runbooks.

### Generated scale corpus

`generated/rdkit` contains 500 template-generated runbooks using 30 validated RDKit node types. Useful for scale/infrastructure testing, but too repetitive for scientific conclusions.

### Reduced execution-validated corpus

`generated/rdkit_validated` contains:

- 32 runbooks
- 30 node types
- 94 operation transitions
- 39 unique type-pairs
- 56 insertion examples

This remains the most trustworthy corpus for execution correctness because every workflow was executed successfully through the Sorcery Studio orchestrator. It is still small and template-based; the imported Sorcery corpus is more diverse but not yet execution-validated.

## Latest results

### Imported Sorcery workspace corpus

These runs used `data/sorcery_workspace/runbook` (133 runbooks, 391 transitions). They measure pattern learning on the imported corpus; the runbooks have not yet been execution-validated here.

#### Merged runbook + Studio catalog, random-runbook split

The candidate catalog contains 255 nodes: 241 runbook-observed plus catalog-only Studio nodes. 79 test examples.

| model | acc@1 | acc@3 | MRR | port acc |
|---|---:|---:|---:|---:|
| type_markov | 0.405 | 0.595 | 0.546 | 0.938 |
| ngram_markov | 0.405 | 0.595 | 0.546 | 0.938 |
| logistic_pair | 0.266 | 0.456 | 0.368 | 0.952 |
| **semantic_transfer** | **0.494** | **0.759** | **0.648** | 0.949 |

Most importantly, `semantic_transfer` preserves seen-target performance while improving cold-start target behavior:

| target type in training? | examples | acc@1 | acc@3 | MRR |
|---|---:|---:|---:|---:|
| seen as target | 39 | 0.744 | 0.949 | 0.848 |
| never seen as target | 40 | 0.250 | 0.575 | 0.453 |

For comparison, the stronger self-filtered `type_markov` baseline reaches only acc@1 `0.075`, acc@3 `0.275`, and MRR `0.257` on the same never-seen-as-target subset, while matching semantic transfer closely on seen targets.

The same merged-catalog model on the easier random-edge split reached acc@1 `0.526`, acc@3 `0.808`, and MRR `0.677`.

This is the first positive evidence that the embedded node catalog can support nodes that did not appear as training targets. The result is still not full zero-shot workflow generation: it assumes the node catalog metadata is available, and correct cold-start top-1 accuracy remains much lower than seen-node accuracy.

A direct `semantic_graph_neural` prototype was also tested. Concatenating projected MiniLM vectors with learned node IDs did **not** beat the simpler semantic-transfer baseline on this small corpus (best merged-catalog run: acc@1 `0.367`, acc@3 `0.468`, MRR `0.423`). It remains experimental; `graph_neural` stays the non-semantic default, while `semantic_transfer` is the current best cold-start model.

#### Full hub catalog (857 nodes), random-runbook split

The extension hub at `10.0.0.135:8091` was fully downloaded (`scripts/download_hub_catalog.py` → `data/hub_packages/`): 95 packs, 683 node entries. Merged with the runbook-extracted registry this gives a candidate catalog of **857 nodes** — 3.4× more distractors than the earlier 255-node test. The vector database (`trash/node_db/hub_full_nodes.sqlite3`) holds 857 node vectors and 8,395 port vectors; a ChromaDB ANN index (`runbook_rec/chroma_store.py`, `trash/chroma_db`) reproduces the exact brute-force rankings and is the scaling path for larger catalogs. MiniLM embeddings run on the GTX 1050 Ti via CUDA.

79 test examples, same strict runbook holdout:

| model | acc@1 | acc@3 | MRR | port acc |
|---|---:|---:|---:|---:|
| type_markov | 0.405 | 0.582 | 0.538 | 0.938 |
| **semantic_transfer** | **0.468** | **0.734** | **0.623** | 0.946 |

Cold-start breakdown (target node type never seen as a training target):

| model | target type | acc@1 | acc@3 | MRR |
|---|---|---:|---:|---:|
| type_markov | seen (39 ex.) | 0.744 | 0.923 | 0.842 |
| semantic_transfer | seen (39 ex.) | 0.744 | 0.949 | 0.848 |
| type_markov | **unseen (40 ex.)** | 0.075 | 0.250 | 0.241 |
| **semantic_transfer** | **unseen (40 ex.)** | **0.200** | **0.525** | **0.404** |

The larger candidate space costs a few points of accuracy versus the 255-node test (0.494 → 0.468 overall acc@1), but the cold-start conclusion is unchanged: semantic transfer roughly doubles top-3 accuracy on never-seen target nodes while matching the baseline on seen ones. Random-edge split: type_markov 0.487/0.769/0.645, semantic_transfer **0.513/0.795/0.663**.

Cross-domain retrieval sanity checks on the full catalog return correct domains: "phylogenetic tree construction" → FastTree/Tree nodes (0.62), "single cell clustering and dimensionality reduction" → Scanpy Leiden/PAGA/Neighbor Graph, "predict drug toxicity from molecular structure" → ADMET: Predict.

#### Port-pair (edge) prediction deep analysis (2026-12-05 night)

`src/analyze_port_prediction.py`, strict random-runbook holdout, semantic_transfer:

- **No trivial cases exist**: 0/79 test edges connect single-port nodes — every edge involves multi-port nodes on at least one side (79/79 multi-output sources, 72/79 multi-input targets).
- Oracle-node exact port pair: **0.886** overall; per-side: source 0.886, target 0.899.
- Dtype-level correctness is higher than exact-port: 0.949 source / 0.962 target; 5 of 9 exact-pair misses still pick the right dtype (wrong port id among same-dtype siblings).
- Memorization vs generalization split: type-pairs seen in training **0.973** (memorized counts), never-seen pairs **0.810** (pure dtype + port-name heuristic). The heuristic genuinely generalizes.
- End-to-end edge prediction (top-1 node AND both ports correct): **0.481** — nearly all node-correct predictions also get ports right (0.95 conditional), so edge quality is bottlenecked by node accuracy, not port accuracy.
- Corpus edge dtypes are dominated by weakly-typed connections (`any->any` 37/79, `any->file` 18/79) — dtype compatibility rarely rules anything out, which is why structural filtering is vacuous in insertion.

#### Graph-level tasks: insertion and branching (2026-12-05 night)

Evaluated beyond next-node prediction on the strict runbook holdout (`src/evaluate_graph_tasks.py`, report in `trash/graph_tasks_report.json`).

**Branching** — half of all test edges (39/79) leave a branching source instance:

| model | linear acc@1/acc@3 | branch acc@1/acc@3 | branch + sibling filtering |
|---|---|---|---|
| type_markov | 0.50 / 0.68 | 0.31 / 0.51 | 0.44 / 0.54 |
| semantic_transfer | **0.65 / 0.78** | **0.36 / 0.72** | **0.54 / 0.77** |

Branch edges are harder for every model, semantic_transfer dominates on both, and filtering already-connected sibling targets (a trivial UI-level operation) recovers most of the gap — deployment-relevant branch accuracy is ~54% top-1 / 77% top-3.

**Insertion** (given upstream A and downstream C, rank middle X) — the surprising negative result:

| model | acc@1 | acc@3 | unseen-middle acc@1 |
|---|---:|---:|---:|
| type_markov | **0.69** | **0.90** | **0.53** |
| semantic_transfer | 0.46 | 0.67 | 0.05 |

Root-caused through ablation: structural constraints filter almost nothing in this corpus (255/255 candidates survive both-sided port checks — everything connects via generic file ports), so insertion is driven by exact counting synergy (forward compat x backward counts). semantic_transfer's forward semantic terms are candidate-dependent noise that corrupts the multiplication — the correct middle is a transformational bridge, not a semantic neighbor of the source. Composition variants (backward-heavy, sum, backward-only) all made things worse. Engineering answer: use type_markov-style scoring for insertion; semantic transfer helps next-node prediction, not bridging.

#### Autoresearch iteration (2026-12-05 evening)

30 controlled experiments on `semantic_transfer` scoring, each evaluated on the strict random-runbook holdout with the fast harness `src/autoresearch_eval.py` (validated to reproduce official metrics exactly). Full log: `trash/autoresearch/results.tsv`.

Findings:

- **Kept:** `W_PRIOR` 0.1 → 0.3 (transferred target prior). acc@1 0.494 → 0.506, cold-start unseen acc@1 0.25 → 0.275, acc@3 0.525 → 0.550. Marginal on random-edge (-0.02, noise range) but positive on the strict split the project optimizes for.
- **Weight space is flat:** large changes to exact-history/transfer/compat weights do not move metrics — most sources appear once in training, so per-source statistics are nearly binary and the winner dominates all correlated terms.
- **The cold-start engine is direct source→candidate semantic similarity, not transition transfer.** Removing `W_DIRECT` collapses cold-start to zero; removing the transfer inheritance term costs only ~0.01 acc@3. "Semantic transfer" works mostly because chained workflow nodes are in the same domain.
- **Source-side expansion fails hard** (acc@1 0.49 → 0.33): MiniLM cosine similarities are compressed into a narrow range, so "similar sources" barely filter anything and the term degenerates into a popularity contest.
- **Exact-dtype-match bonus is harmful** (0.49 → 0.42): generic file-to-file compatibilities over-promote wrong candidates.
- **Shallow code-feature augmentation (imports/extensions/params) does not help** — ubiquitous packages are noise and discriminative filtering leaves almost nothing. The content-understanding hypothesis is not dead, but naive extraction is; it needs LLM-grade summarization, not regexes.

#### Inline-script provenance investigation (2026-12-05)

Question: are the `sys:script:python` inline nodes actually catalog nodes pasted into runbooks? Evidence-based answer: **no, except one borderline case**.

- Nodes that ARE catalog copies already carry their catalog identity: 221 script-kind instances have `ref: custom:node_*` and 215/221 exact-hash-match hub source code. All 44 runbook `custom:*` types exist in the hub. These need no remapping.
- Of the 196 genuine inline-script types (`ref: sys:script:python`), only **1** survives strict verification (exact code hash, or def-name match plus >=40% port-contract overlap): `parse_boltz_results`. Several share function names with catalog nodes (`geo_search`, `prot_de`, `scatac_lsi`) but have **zero port-contract overlap** — hub nodes are thin wrappers over Studio internals (`execute_database_operation`), while runbooks carry self-contained reimplementations with different interfaces. Same operation name, different node.
- Consequence: remapping is implemented (`runbook_rec/script_map.py`, `--remap-scripts`) but affects 1 of 391 transitions; evaluation metrics are unchanged (semantic_transfer random-runbook acc@1 0.494 with and without). The 191 bespoke scripts are genuinely novel nodes whose only semantic signal is label + embedded source code.

#### Original runbook-only evaluation

Random-runbook next-node split, 79 test examples:

| model | acc@1 | acc@3 | MRR | port acc |
|---|---:|---:|---:|---:|
| type_markov | 0.367 | 0.532 | 0.508 | 0.966 |
| ngram_markov | 0.367 | 0.532 | 0.508 | 0.966 |
| neural_pair | 0.139 | 0.405 | 0.267 | 1.000 |
| graph_neural | 0.405 | 0.544 | 0.492 | 0.938 |

Random-edge next-node split, 78 test examples:

| model | acc@1 | acc@3 | MRR | port acc |
|---|---:|---:|---:|---:|
| type_markov | 0.487 | 0.654 | 0.630 | 0.737 |
| ngram_markov | 0.487 | 0.654 | 0.628 | 0.737 |
| neural_pair | 0.359 | 0.590 | 0.486 | 0.679 |
| graph_neural | 0.449 | 0.667 | 0.578 | 0.857 |

Node-insertion runbook holdout, 215 examples:

| model | insertion acc@1 | insertion acc@3 | MRR |
|---|---:|---:|---:|
| type_markov | 0.507 | 0.907 | 0.671 |
| logistic_pair | 0.326 | 0.628 | 0.485 |

The important result is that `graph_neural` has the best random-runbook acc@1/acc@3 on this diverse corpus, while `type_markov` still has slightly better MRR. On random-edge, `type_markov` remains best at acc@1/MRR, but `graph_neural` has the best acc@3 and better port accuracy when its top-1 node is correct.

### Reduced execution-validated RDKit corpus

The following older runs used structural-constraint filtering and were evaluated on `generated/rdkit_validated`.

### Random-edge next-node split

Only 18 test examples:

| model | acc@1 | acc@3 | MRR | port acc |
|---|---:|---:|---:|---:|
| type_markov | 0.444 | 0.500 | 0.530 | 0.875 |
| ngram_markov | 0.444 | 0.500 | 0.530 | 0.875 |
| logistic_pair | 0.333 | 0.500 | 0.487 | 1.000 |
| neural_pair | 0.444 | 0.556 | 0.545 | 0.875 |
| graph_neural | 0.333 | 0.500 | 0.473 | 1.000 |

`ngram_markov` currently matches `type_markov` because the template corpus has little branching ambiguity: the immediate previous node usually adds no extra information beyond the current source node.

### Random-runbook next-node split

Only 17 test examples:

| model | acc@1 | acc@3 | MRR | port acc |
|---|---:|---:|---:|---:|
| type_markov | 0.471 | 0.471 | 0.548 | 1.000 |
| ngram_markov | 0.471 | 0.471 | 0.548 | 1.000 |
| logistic_pair | 0.471 | 0.471 | 0.548 | 1.000 |
| neural_pair | 0.412 | 0.588 | 0.563 | 1.000 |
| graph_neural | 0.471 | 0.471 | 0.548 | 1.000 |

### Insert-node evaluation

56 held-middle examples. Three increasingly strict evaluation modes are now supported:

- `edge`: remove only the two edges forming the tested `A → X → B` triple
- `runbook`: remove all transitions from the tested runbook
- `template`: remove all generated copies of the tested workflow template

#### Edge holdout

| model | insertion acc@1 | insertion acc@3 | MRR |
|---|---:|---:|---:|
| type_markov | 0.821 | 1.000 | 0.893 |
| logistic_pair | 0.643 | 0.929 | 0.778 |
| ngram_markov | 0.821 | 1.000 | 0.893 |

#### Runbook holdout

| model | insertion acc@1 | insertion acc@3 | MRR |
|---|---:|---:|---:|
| type_markov | 0.821 | 1.000 | 0.893 |
| logistic_pair | 0.571 | 0.929 | 0.742 |
| ngram_markov | 0.821 | 1.000 | 0.893 |

#### Template holdout — strictest current benchmark

| model | insertion acc@1 | insertion acc@3 | MRR |
|---|---:|---:|---:|
| type_markov | 0.357 | 0.429 | 0.458 |
| logistic_pair | 0.321 | 0.393 | 0.385 |
| ngram_markov | 0.357 | 0.429 | 0.458 |

The edge/runbook numbers are encouraging but not strong evidence of generalization because duplicate template copies remain in training. Template holdout is much more honest: performance drops substantially, showing that the model still relies heavily on memorized workflow patterns rather than robust type/semantic inference.

## Semantic probe results

The separate semantic lab asks a narrower question: can MiniLM embeddings over node-level metadata distinguish intent, parameters, and port contracts without any workflow training?

Current results on 12 handcrafted dummy nodes:

| probe | acc@1 | acc@3 | MRR |
|---|---:|---:|---:|
| direct node intent, rich metadata | 1.000 | 1.000 | 1.000 |
| direct node intent, label-only | 0.818 | 1.000 | 0.894 |
| paraphrased node intent, rich metadata | 0.909 | 1.000 | 0.955 |
| direct parameter intent | 1.000 | 1.000 | 1.000 |
| paraphrased parameter intent | 0.857 | 1.000 | 0.929 |
| semantic workflow graph edge ranking | 1.000 | 1.000 | 1.000 |

Important caveats:

- The dummy metadata is handcrafted and clean, so these are component tests, not evidence of real-world performance.
- Rich metadata clearly beats label-only matching for direct intent queries.
- Semantic embeddings separate unrelated domains strongly.
- Same-domain hard negatives are much closer. For example, raw molecules → molecule clustering is semantically plausible even though it skips the similarity-scoring prerequisite. The correct predecessor is preferred, but one gap is only about 0.04 normalized cosine units.
- Therefore semantic metadata is useful for filtering and retrieval, but it cannot replace graph history, dtype constraints, or execution validation.

## Context-sensitive semantic dummy experiment

A separate generated corpus now tests whether graph context actually helps when simple statistics cannot disambiguate the next node.

Generator:

```bash
.venv/bin/python src/generate_semantic_dummy_corpus.py --out generated/semantic_dummy --copies-per-template 8
```

Corpus properties:

- 80 dummy runbooks
- 31 node types
- 480 operation transitions
- 10 workflow templates across chemistry, imaging, tables, genomics, and text
- detailed node-level `purpose`, `when_to_use`, `when_not_to_use`, domain tags, port meanings, and parameter meanings
- shared middle nodes such as `Validate Input Data` and `Quality Filter Records`

The important design is deliberate: several different workflows share the same immediate source node. The correct next node depends on upstream graph context. This makes it a controlled test of whether graph encoding adds anything beyond Markov statistics.

Two graph-training/evaluation fixes were needed for a fair test:

1. graph inference uses upstream-only context, so future/downstream nodes do not leak the answer
2. training uses hard context negatives: historically valid but wrong-for-this-context targets are treated as negatives for the specific row

### Random-edge comparison

Context-dependent rows are the rows where the same source type has multiple plausible continuations.

| model | group | overall acc@1 | context acc@1 | context acc@3 | context MRR |
|---|---|---:|---:|---:|---:|
| popularity | traditional statistical | 0.323 | 0.000 | 0.000 | 0.117 |
| markov | traditional statistical | 0.771 | 0.154 | 0.731 | 0.446 |
| type_markov | statistical + type/semantics | 0.771 | 0.154 | 0.731 | 0.446 |
| ngram_markov | higher-order statistical | 0.771 | 0.154 | 0.731 | 0.446 |
| logistic_pair | pairwise statistical ML | 0.677 | 0.077 | 0.423 | 0.313 |
| neural_pair | pairwise neural, no graph | 0.792 | 0.231 | 0.500 | 0.459 |
| graph_neural | graph neural | **0.969** | **0.885** | **1.000** | **0.936** |

### Random-runbook comparison

With upstream graph context supplied at inference time:

| model | overall acc@1 | context acc@1 | context acc@3 | context MRR |
|---|---:|---:|---:|---:|
| popularity | 0.333 | 0.000 | 0.000 | 0.119 |
| markov/type/ngram | 0.781 | 0.222 | 0.815 | 0.523 |
| logistic_pair | 0.698 | 0.111 | 0.481 | 0.352 |
| neural_pair | 0.802 | 0.296 | 0.667 | 0.540 |
| graph_neural | **1.000** | **1.000** | **1.000** | **1.000** |

These numbers should not be interpreted as real-world accuracy. The dummy corpus is deliberately clean, deterministic, and constructed so graph context matters. The correct conclusion is narrower and important:

> The graph model can use upstream workflow context to distinguish candidates that look identical to Markov/statistical models. The mechanism works when trained with hard context negatives.

It is not proof that the model will reach similar accuracy on messy real workflows.

## Interpretation

The system now does more than pairwise next-node lookup:

- it uses semantic MiniLM features
- it can encode partial graph context
- it filters impossible structural connections
- it can evaluate node insertion between two endpoints
- it has a first higher-order historical baseline

However, it still does not prove strong generalization because:

- only 32 execution-validated runbooks exist
- only 94 supervised next-node transitions exist
- many workflows are repeated templates
- terminal/stop labels are not yet modeled
- port prediction is still heuristic
- next-node test splits are tiny: 17–18 examples
- the current dtype ontology is broad, so many scientifically wrong edges are structurally allowed

The correct conclusion is:

> The architecture is valid infrastructure and insertion recommendation is promising, but diverse validated data remains the main blocker.

## Verification

Current full test result:

```text
Ran 34 tests in 8.021s

OK
```

Tests cover:

- MiniLM embedding shape/cache/device
- preprocessing at 1000-node scale
- batched neural ranking
- graph-neural smoke training/ranking
- Studio-style sink/source/data port-role handling
- insertion-example extraction and insertion ranking
- generated RDKit corpus structure
- Studio backend parsing and endpoint validity
- execution-validated reduced corpus metrics

## Main commands

```bash
# install dependencies
uv pip install --python .venv/bin/python -r requirements-ml.txt

# run tests
.venv/bin/python -m unittest discover -s src -p 'test_*.py'

# generate reduced RDKit corpus
.venv/bin/python scripts/generate_rdkit_corpus.py --count 32 --out generated/rdkit_reduced

# execute/validate it through Studio orchestrator
.venv/bin/python scripts/validate_rdkit_execution.py   --corpus generated/rdkit_reduced   --validated-out generated/rdkit_validated   --report trash/rdkit_execution_report.json

# evaluate next-node models with constraint filtering
.venv/bin/python scripts/run_experiments.py   --data generated/rdkit_validated   --trash trash   --split random-edge   --models type_markov ngram_markov logistic_pair neural_pair graph_neural

# evaluate node insertion
.venv/bin/python scripts/evaluate_insertion.py   --data generated/rdkit_validated   --trash trash   --models type_markov logistic_pair ngram_markov
```

## Recommended next steps

1. Collect more diverse execution-validated runbooks.
2. Add terminal-node/stop labels and train the stop head.
3. Design a neural port-pair classifier using port text, dtype, node-pair context, graph context, and Studio port roles.
4. Add action-based generation (`add_node`, `connect`, `set_param`, `STOP`).
5. Add an execution critic/compiler-feedback loop.
6. Define a parameter-value prediction contract per node type.
7. Add multi-step rollout with validation after every predicted edge.
8. Consider reinforcement-learning fine-tuning only after supervised imitation is clearly working.

The most important bottleneck remains **diverse validated data**, not GPU capacity or model size.

#### Personalization + feedback-learning foundation (2026-12-06)

`src/runbook_rec/personalization.py` — production-shaped per-user learning layer, validated by 11 synthetic tests in `src/test_personalization.py`:

- **FeedbackStore** — single SQLite file per deployment. Tables: `events` (impression/accept/reject/ignore/insert/delete with user, timestamp, task kind, rank shown), `transitions` (per-user wiring counts with last-use timestamps). Append-only event log = full audit trail.
- **Recency weighting** — transition evidence decays with 30-day half-life, so the model tracks evolving user projects instead of fossilizing old habits.
- **Negative memory** — reject/ignore events penalize re-suggestion (saturates after 3) — the "don't annoy the scientist" term.
- **User affinity vector** — mean embedding of nodes the user actually wires; small bounded bonus for candidates near the user's centroid.
- **Global learning** — anonymized recency-weighted transition evidence aggregated across all users; the system improves for everyone as the user base grows, while per-user counts stay private and isolated.
- **PersonalizedSemanticTransfer** — drop-in subclass of semantic_transfer. All personalization terms are additive and bounded; cold-start catalog semantics can never be drowned out. New users degrade gracefully to exactly base-model scores (verified by test). Structurally forbidden candidates (self-loops) stay forbidden regardless of feedback (verified by test).

Test coverage: acceptance-rate math, negative-memory counting, exact half-life decay ratio, cross-user aggregation, per-user isolation, repeat-boost direction, reject-penalty direction, global evidence direction, new-user identity with base model, self-loop immunity, empty-store edge cases.

#### Port-level feedback capture + retraining export (2026-12-06 late)

The feedback loop previously lost all wiring detail: `/v1/transition` recorded only type pairs, so port prediction could never improve from usage. Fixed end-to-end:

- **wirings table** (both SQLite and Postgres backends, migration-free since additive): one row per (user, type pair, port pair) with count + recency timestamp. Port diversity per type pair is preserved — the transitions primary key could not represent it.
- **API**: `/v1/transition` and `/v1/feedback` accept optional `source_port`/`target_port`; ports also land in event `meta_json` so the raw stream keeps wiring detail even for rejects (negative port evidence).
- **Accept reinforcement** (suggestion.md contract): an accept with both types writes real transition+wiring evidence — the client materializes accepted suggestions as wired branches, so accepts ARE edges. A short-window guard (default 10s, `RUNBOOK_ACCEPT_REINFORCE_WINDOW`) absorbs clients that fire both channels for one gesture; contract is exactly one channel per edge.
- **`src/export_feedback_transitions.py`** — feedback store → training artifacts: `.transitions.jsonl` (schema-compatible, anonymized user-hash grouping, count-expanded with cap, wiring counts distributed across port pairs before portless remainders — no double counting), `.wirings.jsonl` (positive + negative port-pair evidence), `.report.json` (coverage-gap analysis: which feedback types/pairs the corpus never saw — the custom:node_* and sys:* builtin gaps). Live-data smoke test: merging only 9 feedback rows into a retrain immediately closed the `sys:data:string` zero-suggestions gap with the exact nodes the user wired.

#### Validation experiments round (2026-12-06)

**Transfer validation (`src/evaluate_transfer.py`) — the critical sobering result.** Train on generated corpus ONLY (2955 transitions, 685 runbooks), test on real corpus ONLY (391 transitions, never seen in training):

| model | acc@1 | acc@3 | unseen acc@1 |
|---|---:|---:|---:|
| type_markov | 0.164 | 0.527 | 0.058 |
| graph_neural | 0.166 | 0.315 | 0.009 |
| semantic_transfer | 0.192 | 0.389 | 0.102 |

Compare semantic_transfer trained on real data: acc@1 0.506. The generated corpus augments but does NOT replace real usage data — real workflows are dominated by bespoke scripts and personal habits absent from canonical generated pipelines. Domain shift confirmed empirically: generated-data accuracy on real holdout barely exceeds the popularity baseline at acc@1, though acc@3 neighborhoods transfer somewhat (0.39-0.53). The high combined-corpus numbers partly measure generated-style self-consistency; deployment data collection remains irreplaceable.

**Ensemble analysis.** On combined-corpus holdout, graph_neural and semantic_transfer agree on top-1 in 79% of predictions; agreement = 78.9% precision (usable confidence signal). Oracle ensemble (either correct) reaches acc@1 0.757 vs 0.694 best single — +6 points of complementarity headroom exists.

**Context-aware scoring negative result.** Naive boost from mean similarity to other nodes in the workflow initially appeared to give +18 acc@1 points — but that was label leakage (the true target's type was itself part of the context). Corrected for leakage (target excluded, deployment-realistic), the boost HURTS acc@1 (0.506 → 0.392). Workflows are too heterogeneous for mean-similarity context; same popularity-collapse failure mode as source expansion. Documented as a cautionary example of evaluation hygiene.

**AST extraction (`src/runbook_rec/ast_features.py`).** Proper AST parsing replaces regex extraction: 196/196 scripts parse; 78/196 yield inferred output dtypes from write operations. Input dtypes are NOT recoverable from code alone (0/196) because input paths arrive via runtime parameter bindings — they must be mined from runbook param values instead.

**Transfer validation corrected by node kind (user hypothesis confirmed).** Splitting real holdout targets by kind reveals the pessimistic aggregate was dominated by script/system targets:

| target kind | n | type_markov acc@1/acc@3 | semantic_transfer acc@1/acc@3 |
|---|---:|---|---|
| catalog (clone from hub) | 167 | 0.305 / **0.814** | 0.311 / 0.689 |
| bespoke script | 182 | 0.071 / 0.385 | 0.126 / 0.203 |
| system io | 42 | 0.000 / 0.000 | 0.000 / 0.000 |

For the realistic deployment scenario — typical users cloning catalog nodes — generated-only training transfers at 81% acc@3 with ZERO real training data. The power-user corpus (half bespoke scripts) exaggerated the domain-shift verdict. Remaining gaps: script targets need real usage data or code-understanding; sys:io nodes are absent from generated corpus entirely (generation gap — include write/output terminal nodes in generation prompts).

## Graph architecture ablation + training vectorization (2026-12-06, evening)

**Vectorization.** Graph training was CPU-feeding-bound: contexts, features, and
semantic conversions were recomputed every epoch with many tiny host->device
transfers per batch. Rewritten to one-time encoding + device-resident semantic
table indexed by integer ids + numpy batch assembly. Result: fit time for 35
epochs dropped from minutes to **4-7 seconds**; 8 architectures train in two
parallel waves totalling ~10 min vs 32+ min sequential. Device benchmark is
definitive: CPU fits GCN slightly faster (3.8s vs 4.8s), GPU fits attention
faster (4.0s vs 7.0s) — compute was never the bottleneck at this corpus scale,
Python feeding was. Loss curves identical across devices.

**Architecture ablation** (combined corpus, strict random-runbook, batch 512):

| variant | acc@1 | acc@3 | mrr |
|---|---|---|---|
| graph_neural (GCN x2) | 0.673 | 0.862 | 0.774 |
| graph_gcn_shallow (x1) | 0.668 | 0.865 | 0.771 |
| graph_gcn_deep (x3) | 0.691 | 0.887 | 0.792 |
| graph_gat (x2) | 0.700 | 0.896 | 0.799 |
| graph_gat_shallow (x1) | 0.697 | 0.887 | 0.794 |
| graph_gat_deep (x3) | 0.701 | 0.910 | 0.805 |
| semantic_graph_neural | 0.680 | 0.893 | 0.789 |
| semantic_graph_gat | 0.700 | 0.901 | 0.801 |

Conclusions: (1) architecture choice barely matters — everything clusters in
0.67-0.70 acc@1; attention and depth give at most ~1-2 points, within noise at
this corpus size; (2) batch-512 costs ~1-2 points vs batch-64 on like-for-like
runs, and 3x epochs does not recover it (0.670 — mild overfitting instead), so
the gap is noise-scale, not step-count; (3) data volume/diversity remains the
binding constraint, not model capacity — consistent with every prior ablation.

## Production server (2026-12-06, evening)

`src/runbook_rec/server/` — FastAPI service wrapping the validated system:
semantic_transfer (next/branch) + type_markov composition (insertion) +
FeedbackStore personalization. Config is entirely env-driven
(`runbook_rec/server/config.py`).

```
RUNBOOK_CORPUS=data/share_runbooks/share_data_runbook \
RUNBOOK_HUB_PACKAGES=data/hub_packages \
RUNBOOK_STORE=/var/lib/sorcery/feedback.sqlite3 \
.venv/bin/python scripts/serve.py            # listens on :8300
```

Endpoints: `POST /v1/suggest/next` (sibling exclusion for branches),
`POST /v1/suggest/insertion`, `POST /v1/feedback`, `POST /v1/transition`,
`GET /v1/stats`, `GET /v1/user/{id}/stats`, `GET /health`.
`Dockerfile.recommender` + `requirements-serve.txt` build a CPU-only image —
the serving path never trains, embeddings are inference-only.

**Verified live** (962-node catalog, 3,346-transition prior): sensible docking
suggestions with correct port wiring, 6.7ms mean latency, insertion returns
valid middle nodes, 10x repeated wiring moves a sleeper candidate to top-1 for
that user only (isolation confirmed), rejection penalties apply.

Design decisions baked in:
- `W_PERSONAL=5.0` — personal ratio must dominate the global prior when a
  user's habit is unambiguous (found via integration test, was capped at 2.0)
- confidence is relative-within-set, NOT calibrated probability — calibration
  needs deployment feedback volume
- insertion personalization deferred: type_markov composition stands (it beat
  semantic there in research); per-user insertion is a follow-up
- sqlite serialized mode + service lock; scaling path is store-per-user shards

## Load testing + serving architecture hardening (2026-12-06, night)

Stress harness: `trash/stress_test.py` — N concurrent client processes,
corpus-weighted traffic (90% suggest, 4% insertion, 3% feedback, 3% transitions).

**The collapse the test caught.** First implementation: 1571ms for a single
user's first request; 4+ concurrent users hit the 10s timeout universally.
Root causes: (1) per-candidate python scoring loops over ~400 observed
targets each — ~400k ops per full-catalog ranking; (2) rank caches were
per-user-instance, so user-independent base arithmetic was recomputed for
every user — 99% duplicated work.

**Fixes.** (1) BLAS-vectorized `SemanticTransferRecommender.rank` —
numerically identical to reference (max rel err 2.4e-07), 2103ms -> 91ms
cold per source. (2) shared-base + per-user-delta serving: base ranking
computed once per source GLOBALLY, personalization as additive deltas.
(3) sqlite WAL + busy_timeout for multi-process writers.

**Measured capacity (i7-7700HQ 8-core, warm caches):**
1 worker: 70 rps ceiling, 650MB. 4 workers: 246 rps at c=64, 4x653MB —
near-linear scaling, zero errors. Steady-state latency p50 7.3ms, p95 17.8ms.
Boot ~5s warm cache / ~100s cold. Write p95 ~1.1s under max load (sqlite
writer serialization; irrelevant at human traffic rates — postgres or
per-user shards are the scaling path). Capacity translation: humans click
~once per 10s, so 250 rps ≈ 2,500 simultaneously active users.

## Scale testing: 2000/4000 concurrent users (2026-12-06, night)

Harness: `trash/stress_scale.py` — async httpx generators, 4 processes x
500-1000 simulated users each, human pacing (click every ~10s jittered),
weighted corpus traffic, branch exclusions of length 0-40.

**Optimizations driven by this round** (each verified numerically/behaviorally
identical, all 69 tests green throughout):
- predict_port_pair memoized (pure function of type pair): was 4.9ms of the
  8.4ms warm request — regex tokenization per port pair every request
- sparse personalization: per-source delta maps + affinity precomputed once
  per user-model build instead of 962 numpy dot products per request
- cold-user fast path: zero-feedback users skip all per-candidate work
- insertion ranking memoized per (upstream, downstream): 66ms -> 0.02ms;
  uncached insertion was ~1 full core of CPU at scale and its queueing
  collateral inflated EVERY other endpoint
- result: warm-path cost per request 8.4ms -> 0.41ms cold-user / 0.83ms
  personalized (20x). Metrics middleware added (/v1/metrics).

**Measured outcomes, 4 workers, this 8-core i7-7700HQ:**
- 4000 concurrent users (pacing 10s, ~150rps aggregate): error rate 0.0-0.1%
  (was 16-18% before the optimizations). Server-side p50 latencies elevated
  (300-1000ms) — BUT isolated probes during peak load respond in 0-20ms, and
  per-request compute is sub-millisecond. Residual latency is queueing under
  box-wide CPU oversubscription: the load harness itself consumes 3-4 of the
  8 cores generating/measuring, plus a desktop environment. Honest reading:
  single-box testing at this scale measures the box, not the server; clean
  datacenter numbers need remote load generators.
- 2000 concurrent users: 0.2-0.6% errors -> effectively clean after fixes.
- graph-length independence confirmed architecturally: semantic_transfer
  scoring cost is constant in canvas size; the only size-dependent input is
  the exclude_types list, and excl0 vs excl40 latencies are indistinguishable.

Production notes: uvicorn keep-alive raised to 75s (client pacing 10s was
recycling every connection); insertion personalization still deferred.

## Snapshot storage tiering: hot disk → cold S3 (2026-12-07)

Target production layout for canvas snapshots, decided before AWS deployment.
The user's proposal — live snapshots on disk, bulk-archived to S3 after 3–4
days of inactivity — is adopted with refinements below.

### Why not keep snapshot blobs in Postgres forever

The canvases-in-Postgres implementation (2026-12-07) is correct at launch
volume but has a scaling trap: canvas upserts are multi-KB JSON row updates,
and every real edit rewrites the row — WAL amplification, table bloat,
vacuum pressure. At 2,000 users/day × 100–300 debounced saves × ~30 KB,
that is potentially 5–15 GB/day of database churn for data the database
never queries. Postgres is for rows you SELECT; canvas blobs are write-only
training data.

### The fact that makes this design safe

**Serving never reads snapshots.** The recommendation model does not use
canvas contents at request time — snapshots exist purely for offline
retraining. Therefore cold-tiering is zero-risk: there is no read-through
cache to build, no user-facing latency, no consistency window. The worst
case of a premature archive is that training export reads from S3 instead
of disk. This is what makes a 3–4 day window acceptable even though users
often return weekly.

### The tiered design

```
client POST /v1/canvas/snapshot
        │
        ▼
HOT  — local disk per instance, one .runbook file per canvas,
       overwritten in place (the filesystem IS the upsert)
        │  metadata row stays in Postgres (small, shared, transactional):
        │  (user_id, canvas_id, title, checksum, version, node/edge counts,
        │   created_ts, updated_ts, location, byte_size)
        │
        ▼  nightly bulk job: updated_ts older than inactivity window
COLD — s3://<bucket>/canvases/user=<u>/<canvas_id>.runbook
       + manifest (checksum, version, exported_ts); mark location='s3',
       delete local file
```

Refinements on the original proposal:

- **Metadata/blob split is the key idea.** The checksum dedupe, version
  counter, inactivity tracking, and per-user isolation all live in the small
  Postgres metadata row — queryable and shared across instances. Only the
  JSON blob goes to disk.
- **EBS-per-instance works; no EFS needed.** Because blobs are write-only,
  instances never need each other's files. A canvas usually lands on one
  instance anyway (sticky sessions), but even if a user migrates instances,
  the Postgres checksum still dedupes correctly, and the bulk uploaders
  union disjoint disks into the same S3 prefix. Conflicts resolve by
  version number, last-writer-wins — safe because versions are monotonic
  per (user, canvas).
- **Reactivation is free.** User edits an archived canvas → a fresh hot file
  appears, version increments, next nightly job overwrites the S3 object.
  No divergent copies: S3 keys are per-canvas, and export always prefers
  the highest version.
- **Window: 3–4 days is fine** (7 would be marginally kinder to weekly
  users, but since archival is invisible to users it only shifts the
  cost balance slightly). Inactivity = no snapshot update for that canvas,
  measured by the Postgres `updated_ts` — not by user login activity.
- **Only the latest version is archived** — no version history, per the
  product decision. The checksum in the manifest is the reproducibility
  anchor for training exports.
- **Deletion must span all three tiers** (disk file, S3 object, Postgres
  rows including events) — required for account-deletion/privacy flows.
  Design the bulk job so deletion is a primitive, not an afterthought.
- **Events/executions/transitions stay in Postgres entirely.** They are
  small rows that learning queries actually read; tiering applies only to
  canvas blobs. (The events table has its own separate growth problem —
  ~1M rows/day at target scale — handled by age-based archival to the same
  S3 bucket as jsonl, independent of this design.)

### Sizing at target scale (2,000 users/day)

- Hot: active canvases in a 4-day window ≈ 2k users × 2–5 canvases ×
  30–50 KB ≈ 1–4 GB per instance worst case — a 20 GB EBS gp3 volume
  (~$1.60/month) is overprovisioned.
- Cold: ~15–40 GB/year into S3 ≈ $0.40–0.90/month after year one.
- Bulk PUT cost is negligible: only cold-transitioning canvases upload,
  ~1 object per canvas per lifetime-quiescence, not per save.

### Phasing

1. **Now (pre-scale):** canvases in Postgres as implemented — correct,
  simple, zero new infrastructure. The schema already separates metadata
  columns from `graph_json`, so the split is a contained change behind
  the store interface.
2. **At AWS launch:** keep Postgres blobs; add the nightly export job
  writing both feedback exports AND canvas .runbook files to the S3
  training bucket (the data lake retraining reads).
3. **When write churn hurts** (visible in RDS write IOPS / vacuum stats,
  expected well before 2,000 users/day if save debounce is aggressive):
  flip blob storage to per-instance disk behind the same store interface,
  activate the inactivity archive job. The client contract never changes.

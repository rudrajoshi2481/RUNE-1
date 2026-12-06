"""Graph-conditioned neural next-node recommender.

This is the first working step beyond pairwise source→target scoring. A small
GCN-style encoder reads the partial runbook graph known at prediction time;
the next-node head then ranks candidate node types. Port prediction remains
the shared frequency/compatibility head from Recommender.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

import numpy as np

from .recommenders import LogisticPairRecommender, Recommender, structurally_possible

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class GraphNeuralRecommender(LogisticPairRecommender):
    name = "graph_neural"
    use_minilm = True

    def __init__(
        self,
        *,
        type_dim: int = 12,
        hidden_dim: int = 64,
        epochs: int = 35,
        learning_rate: float = 0.01,
        negative_ratio: int = 3,
        batch_size: int = 512,
        seed: int = 7,
        semantic_node_vectors: bool = False,
        arch: str = "gcn",
        layers: int = 2,
        device: str | None = None,
    ) -> None:
        super().__init__(epochs=epochs, learning_rate=learning_rate, negative_ratio=negative_ratio, seed=seed)
        self.semantic_node_vectors = semantic_node_vectors
        self.device_override = device
        self.type_dim = type_dim
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.arch = arch
        self.layers = layers
        self.net = None
        self.key_to_index: dict[str, int] = {}
        self.unknown_index = 0
        self.device = None
        self._train_graphs: dict[str, dict[str, Any]] = {}
        self._inference_graphs: dict[str, dict[str, Any]] = {}
        self._semantic_dim = 1
        self.device = None

    def fit(self, transitions: list[dict[str, Any]], registry: dict[str, dict[str, Any]]) -> "GraphNeuralRecommender":
        if torch is None:
            raise RuntimeError("graph_neural requires torch")
        Recommender.fit(self, transitions, registry)
        self._semantic_dim = int(self.embedding_matrix.shape[1]) if self.embedding_matrix is not None else 1
        self._max_pair_count = max(self.pair_counts.values(), default=1)
        self._max_target_count = max(self.target_counts.values(), default=1)
        self._max_source_count = max(self.source_counts.values(), default=1)
        self._train_graphs = _group_graphs(transitions)

        keys = sorted(registry)
        self.key_to_index = {key: i for i, key in enumerate(keys)}
        self.unknown_index = len(self.key_to_index)
        positive_pairs = set(self.pair_counts)
        source_targets: dict[str, set[str]] = defaultdict(set)
        for source, target in positive_pairs:
            source_targets[source].add(target)
        rng = random.Random(self.seed)
        examples: list[tuple[dict[str, Any], str, float]] = []
        for row in transitions:
            examples.append((row, row["target_type"], 1.0))
            negative_pool = [key for key in keys if self.target_counts[key] > 0] or keys
            negatives = _negatives_for_row(
                row, keys, positive_pairs, source_targets, self.negative_ratio, rng,
                candidate_pool=negative_pool if self.semantic_node_vectors else None,
            )
            examples.extend((row, candidate, 0.0) for candidate in negatives)
        if not examples:
            return self

        torch.manual_seed(self.seed)
        random.seed(self.seed)
        import os
        forced = self.device_override or os.environ.get("RUNBOOK_DEVICE")
        if forced:
            self.device = torch.device(forced)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        feature_dim = len(self.features(keys[0], keys[0])) if keys else 10
        self.net = _GraphPairNetwork(
            num_types=len(keys) + 1,
            type_dim=self.type_dim,
            feature_dim=feature_dim,
            hidden_dim=self.hidden_dim,
            semantic_dim=self._semantic_dim,
            use_semantic=self.semantic_node_vectors,
            arch=self.arch,
            layers=self.layers,
        ).to(self.device)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        loss_fn = torch.nn.BCEWithLogitsLoss()

        # --- one-time encoding -------------------------------------------------
        # Examples never change across epochs (only their order does), so every
        # context graph, feature vector, and semantic id is computed exactly once
        # here instead of inside the per-batch collate path.
        self._sem_index: dict[str, int] = {}
        self._sem_rows: list[Any] = []
        ctx_cache: dict[int, dict[str, Any]] = {}
        pair_feat_cache: dict[tuple[str, str], list[float]] = {}
        encoded = []
        for row, cand, y in examples:
            ctx = ctx_cache.get(id(row))
            if ctx is None:
                ctx = self._context(row)
                ctx_cache[id(row)] = ctx
            fkey = (row["source_type"], cand)
            feats = pair_feat_cache.get(fkey)
            if feats is None:
                feats = self.features(row["source_type"], cand)
                pair_feat_cache[fkey] = feats
            positions = ctx["positions"]
            n = len(ctx["type_ids"])
            adj = np.zeros((n, n), dtype=np.float32)
            for pos in positions.values():
                if pos < n:
                    adj[pos, pos] = 1.0
            for src_inst, dst_inst in ctx["edges"]:
                if src_inst in positions and dst_inst in positions:
                    u, v = positions[src_inst], positions[dst_inst]
                    if u < n and v < n:
                        adj[u, v] = 1.0
                        adj[v, u] = 1.0
            adj = adj / adj.sum(axis=-1, keepdims=True).clip(min=1.0)
            encoded.append({
                "type_ids": np.asarray(ctx["type_ids"], dtype=np.int64),
                "sem_ids": np.asarray([self._sem_id(key) for key in ctx["type_keys"]], dtype=np.int64),
                "adj": adj,
                "n": n,
                "src_pos": positions.get(ctx["source_instance"], 0),
                "cand_id": self._index(cand),
                "cand_sem": self._sem_id(cand),
                "feats": np.asarray(feats, dtype=np.float32),
                "y": float(y),
            })
        self._upload_semantic_table()
        feat_dim = encoded[0]["feats"].shape[0]

        self.net.train()
        self.loss_history: list[float] = []
        for _epoch in range(self.epochs):
            order = list(range(len(encoded)))
            rng.shuffle(order)
            epoch_loss = 0.0
            epoch_batches = 0
            for start in range(0, len(order), self.batch_size):
                batch = self._assemble([encoded[i] for i in order[start : start + self.batch_size]], feat_dim)
                logits, _stop_logits = self.net(*batch[:-1])
                loss = loss_fn(logits, batch[-1])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                epoch_batches += 1
            self.loss_history.append(epoch_loss / max(epoch_batches, 1))
        self.net.eval()
        return self

    def _sem_id(self, key: str) -> int:
        index = self._sem_index.get(key)
        if index is None:
            index = len(self._sem_rows)
            self._sem_index[key] = index
            self._sem_rows.append(np.asarray(self._semantic_vector(key), dtype=np.float32))
        return index

    def _upload_semantic_table(self) -> None:
        if self.net is None or not self._sem_rows:
            return
        table = torch.tensor(np.stack(self._sem_rows), dtype=torch.float32, device=self.device)
        self.net.semantic_table = table

    def _assemble(self, recs: list[dict[str, Any]], feat_dim: int):
        """Vectorized batch assembly: one host->device transfer per tensor."""
        batch_size = len(recs)
        max_nodes = max(max(r["n"], 1) for r in recs)
        type_ids = np.full((batch_size, max_nodes), self.unknown_index, dtype=np.int64)
        sem_ids = np.zeros((batch_size, max_nodes), dtype=np.int64)
        adjacency = np.zeros((batch_size, max_nodes, max_nodes), dtype=np.float32)
        mask = np.zeros((batch_size, max_nodes), dtype=np.float32)
        source_positions = np.zeros(batch_size, dtype=np.int64)
        candidate_ids = np.zeros(batch_size, dtype=np.int64)
        candidate_sem_ids = np.zeros(batch_size, dtype=np.int64)
        feats = np.zeros((batch_size, feat_dim), dtype=np.float32)
        labels = np.zeros(batch_size, dtype=np.float32)
        for b, r in enumerate(recs):
            n = r["n"]
            type_ids[b, :n] = r["type_ids"]
            sem_ids[b, :n] = r["sem_ids"]
            adjacency[b, :n, :n] = r["adj"]
            mask[b, :n] = 1.0
            source_positions[b] = r["src_pos"]
            candidate_ids[b] = r["cand_id"]
            candidate_sem_ids[b] = r["cand_sem"]
            feats[b] = r["feats"]
            labels[b] = r["y"]
        device = self.device
        return (
            torch.from_numpy(type_ids).to(device),
            torch.from_numpy(sem_ids).to(device),
            torch.from_numpy(adjacency).to(device),
            torch.from_numpy(mask).to(device),
            torch.from_numpy(source_positions).to(device),
            torch.from_numpy(candidate_ids).to(device),
            torch.from_numpy(candidate_sem_ids).to(device),
            torch.from_numpy(feats).to(device),
            torch.from_numpy(labels).to(device),
        )

    def set_graph_context(self, graphs: dict[str, dict[str, Any]]) -> None:
        """Provide complete candidate-runbook structure for inference.

        `_context` still removes the queried edge and truncates downstream
        descendants, so supplying full test-runbook structure does not expose
        the target edge; it simply gives the model the upstream partial graph
        that a canvas user would already have created.
        """
        self._inference_graphs = graphs

    def rank_for_row(
        self,
        row: dict[str, Any],
        registry: dict[str, dict[str, Any]] | None = None,
        *,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        reg = registry or self.registry
        if torch is None or self.net is None or not reg:
            return self.rank(row["source_type"], reg, top_k=top_k)
        keys = sorted(reg)
        examples = [(row, candidate, 0.0) for candidate in keys]
        rows = []
        with torch.no_grad():
            for start in range(0, len(examples), 128):
                chunk = examples[start : start + 128]
                logits, _stop = self.net(*self._collate(chunk))
                scores = torch.sigmoid(logits).detach().cpu().tolist()
                rows.extend(
                    {
                        "type": candidate,
                        "label": (reg.get(candidate) or {}).get("label") or candidate,
                        "score": float(score),
                    }
                    for (_row, candidate, _y), score in zip(chunk, scores)
                    if structurally_possible(self.registry.get(row["source_type"]) or {}, reg.get(candidate) or {})
                )
        rows.sort(key=lambda item: (-item["score"], item["type"]))
        return rows[:top_k] if top_k else rows

    def features(self, source_type: str, candidate_type: str) -> list[float]:
        base = super().features(source_type, candidate_type)
        if not self.semantic_node_vectors:
            return base
        return base + [self.semantic_transfer_evidence(source_type, candidate_type)]

    def _collate(self, examples: list[tuple[dict[str, Any], str, float]]):
        # Inference-time assembly: same encoding as training, with lazy semantic
        # table growth for catalog keys never seen during fit (cold-start path).
        grew = False
        recs = []
        for row, cand, _y in examples:
            ctx = self._context(row)
            positions = ctx["positions"]
            n = len(ctx["type_ids"])
            adj = np.zeros((n, n), dtype=np.float32)
            for pos in positions.values():
                if pos < n:
                    adj[pos, pos] = 1.0
            for src_inst, dst_inst in ctx["edges"]:
                if src_inst in positions and dst_inst in positions:
                    u, v = positions[src_inst], positions[dst_inst]
                    if u < n and v < n:
                        adj[u, v] = 1.0
                        adj[v, u] = 1.0
            adj = adj / adj.sum(axis=-1, keepdims=True).clip(min=1.0)
            before = len(self._sem_rows)
            sem_ids = [self._sem_id(key) for key in ctx["type_keys"]]
            cand_sem = self._sem_id(cand)
            if len(self._sem_rows) > before:
                grew = True
            recs.append({
                "type_ids": np.asarray(ctx["type_ids"], dtype=np.int64),
                "sem_ids": np.asarray(sem_ids, dtype=np.int64),
                "adj": adj,
                "n": n,
                "src_pos": positions.get(ctx["source_instance"], 0),
                "cand_id": self._index(cand),
                "cand_sem": cand_sem,
                "feats": np.asarray(self.features(row["source_type"], cand), dtype=np.float32),
                "y": 0.0,
            })
        if grew:
            self._upload_semantic_table()
        feat_dim = recs[0]["feats"].shape[0]
        return self._assemble(recs, feat_dim)[:-1]

    def _context(self, row: dict[str, Any]) -> dict[str, Any]:
        graph = (
            self._inference_graphs.get(row.get("runbook_path"))
            or self._train_graphs.get(row.get("runbook_path"))
            or {"nodes": {}, "edges": []}
        )
        nodes = dict(graph["nodes"])
        source_instance = row.get("source_instance") or row.get("source_type")
        source_type = row["source_type"]
        nodes.setdefault(source_instance, source_type)
        edges = [
            edge for edge in graph["edges"]
            if edge.get("id") != row.get("edge_id")
        ]
        # Next-node prediction should see the partial upstream workflow, not
        # future/downstream nodes. Keeping descendants would leak the answer in
        # random-edge evaluation and would not match canvas-time inference.
        reverse: dict[str, list[str]] = defaultdict(list)
        for edge in edges:
            reverse[edge["target_instance"]].append(edge["source_instance"])
        visible = {source_instance}
        stack = [source_instance]
        while stack:
            instance = stack.pop()
            for parent in reverse.get(instance, []):
                if parent not in visible:
                    visible.add(parent)
                    stack.append(parent)
        nodes = {instance: node_type for instance, node_type in nodes.items() if instance in visible}
        nodes.setdefault(source_instance, source_type)
        edges = [
            edge for edge in edges
            if edge["source_instance"] in visible and edge["target_instance"] in visible
        ]
        instances = sorted(nodes)
        positions = {instance: i for i, instance in enumerate(instances)}
        return {
            "type_ids": [self._index(nodes[instance]) for instance in instances],
            "type_keys": [nodes[instance] for instance in instances],
            "positions": positions,
            "edges": [(edge["source_instance"], edge["target_instance"]) for edge in edges],
            "source_instance": source_instance,
        }

    def _semantic_vector(self, key: str):
        if self.embedding_matrix is not None:
            index = self.embedding_index.get(key)
            if index is not None:
                return self.embedding_matrix[index]
        return np.zeros(self._semantic_dim, dtype=np.float32)

    def _index(self, key: str) -> int:
        return self.key_to_index.get(key, self.unknown_index)


class SemanticGraphNeuralRecommender(GraphNeuralRecommender):
    """Experimental graph model using catalog vectors for cold-start nodes."""

    name = "semantic_graph_neural"

    def __init__(self, **kwargs: Any) -> None:
        kwargs["semantic_node_vectors"] = True
        super().__init__(**kwargs)


class GraphAttentionRecommender(GraphNeuralRecommender):
    """GAT-style attention propagation instead of mean GCN aggregation."""

    name = "graph_gat"

    def __init__(self, **kwargs: Any) -> None:
        kwargs["arch"] = "gat"
        super().__init__(**kwargs)


class SemanticGraphAttentionRecommender(GraphNeuralRecommender):
    """Attention propagation + frozen catalog semantic vectors."""

    name = "semantic_graph_gat"

    def __init__(self, **kwargs: Any) -> None:
        kwargs["arch"] = "gat"
        kwargs["semantic_node_vectors"] = True
        super().__init__(**kwargs)


class GraphAttentionDeepRecommender(GraphNeuralRecommender):
    """Deeper attention encoder: 3 propagation layers."""

    name = "graph_gat_deep"

    def __init__(self, **kwargs: Any) -> None:
        kwargs["arch"] = "gat"
        kwargs["layers"] = 3
        super().__init__(**kwargs)


class GraphAttentionShallowRecommender(GraphNeuralRecommender):
    """Single-layer attention encoder — tests whether depth matters."""

    name = "graph_gat_shallow"

    def __init__(self, **kwargs: Any) -> None:
        kwargs["arch"] = "gat"
        kwargs["layers"] = 1
        super().__init__(**kwargs)


class GraphGcnShallowRecommender(GraphNeuralRecommender):
    """Single-layer GCN — depth ablation for the original architecture."""

    name = "graph_gcn_shallow"

    def __init__(self, **kwargs: Any) -> None:
        kwargs["layers"] = 1
        super().__init__(**kwargs)


class GraphGcnDeepRecommender(GraphNeuralRecommender):
    """Three-layer GCN — depth ablation for the original architecture."""

    name = "graph_gcn_deep"

    def __init__(self, **kwargs: Any) -> None:
        kwargs["layers"] = 3
        super().__init__(**kwargs)


class _GraphPairNetwork(torch.nn.Module if torch is not None else object):
    def __init__(
        self,
        *,
        num_types: int,
        type_dim: int,
        feature_dim: int,
        hidden_dim: int,
        semantic_dim: int,
        use_semantic: bool,
        arch: str = "gcn",
        layers: int = 2,
    ) -> None:
        if torch is None:
            return
        super().__init__()
        self.use_semantic = use_semantic
        self.arch = arch
        self.layers = layers
        self.type_embedding = torch.nn.Embedding(num_types, type_dim)
        # Semantic vectors are constant per node type, so they live in one
        # device-resident table and batches carry integer ids instead of dense
        # vectors. This removes the largest per-batch host->device transfer.
        self.register_buffer("semantic_table", torch.zeros(1, semantic_dim))
        self.semantic_projection = torch.nn.Linear(semantic_dim, type_dim) if use_semantic else None
        if use_semantic:
            torch.nn.init.zeros_(self.type_embedding.weight)
            # Keep the text-embedding geometry fixed. The trainable GCN layers can
            # still transform it, but the small workflow corpus cannot collapse the
            # semantic space that unseen catalog nodes depend on.
            self.semantic_projection.weight.requires_grad_(False)
            self.semantic_projection.bias.requires_grad_(False)
        input_dim = type_dim * 2 if use_semantic else type_dim
        self.prop = torch.nn.ModuleList(torch.nn.Linear(input_dim, input_dim) for _ in range(layers))
        if arch == "gat":
            self.att_q = torch.nn.ModuleList(torch.nn.Linear(input_dim, input_dim) for _ in range(layers))
            self.att_k = torch.nn.ModuleList(torch.nn.Linear(input_dim, input_dim) for _ in range(layers))
        self.node_head = torch.nn.Sequential(
            torch.nn.Linear(input_dim * 3 + feature_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1),
        )
        # Architectural stop head. It is part of the network contract, but the
        # current edge-level benchmark does not yet create terminal-node labels.
        self.stop_head = torch.nn.Sequential(
            torch.nn.Linear(input_dim * 2, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        type_ids,
        node_sem_ids,
        adjacency,
        mask,
        source_positions,
        candidate_ids,
        candidate_sem_ids,
        features,
    ):
        if self.use_semantic:
            # Keep semantic and learned-history channels separate. Zero-initialized
            # learned vectors mean never-observed catalog nodes start semantic-only.
            node_semantics = self.semantic_table[node_sem_ids]
            candidate_semantics = self.semantic_table[candidate_sem_ids]
            x = torch.cat([self.semantic_projection(node_semantics), self.type_embedding(type_ids)], dim=-1)
        else:
            x = self.type_embedding(type_ids)
        h = x
        for li in range(self.layers):
            if self.arch == "gat":
                # scaled dot-product attention restricted to graph edges (GAT-style):
                # each node attends only to its neighbours, weights learned per pair
                q = self.att_q[li](h)
                k = self.att_k[li](h)
                scale = float(q.shape[-1]) ** 0.5
                att = torch.bmm(q, k.transpose(1, 2)) / scale
                att = att.masked_fill(adjacency <= 0, torch.finfo(att.dtype).min)
                alpha = torch.softmax(att, dim=-1)
                h = torch.relu(torch.bmm(alpha, self.prop[li](h)))
            else:
                h = torch.relu(torch.bmm(adjacency, self.prop[li](h)))
        batch_index = torch.arange(type_ids.shape[0], device=type_ids.device)
        source_context = h[batch_index, source_positions]
        graph_context = (h * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        if self.use_semantic:
            candidate = torch.cat([self.semantic_projection(candidate_semantics), self.type_embedding(candidate_ids)], dim=-1)
        else:
            candidate = self.type_embedding(candidate_ids)
        node_input = torch.cat([source_context, graph_context, candidate, features], dim=1)
        node_logit = self.node_head(node_input).squeeze(-1)
        stop_logit = self.stop_head(torch.cat([source_context, graph_context], dim=1)).squeeze(-1)
        return node_logit, stop_logit


def _group_graphs(transitions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = defaultdict(lambda: {"nodes": {}, "edges": []})
    for row in transitions:
        graph = grouped[row["runbook_path"]]
        graph["nodes"][row["source_instance"]] = row["source_type"]
        graph["nodes"][row["target_instance"]] = row["target_type"]
        graph["edges"].append(
            {
                "id": row["edge_id"],
                "source_instance": row["source_instance"],
                "target_instance": row["target_instance"],
            }
        )
    return dict(grouped)


def _negatives_for_row(
    row: dict[str, Any],
    keys: list[str],
    positive_pairs: set[tuple[str, str]],
    source_targets: dict[str, set[str]],
    count: int,
    rng: random.Random,
    *,
    candidate_pool: list[str] | None = None,
) -> list[str]:
    """Sample hard context negatives first.

    If A→X and A→Y are both valid historically, Y must still be a negative for
    a particular row whose true target is X. Otherwise the graph model is never
    trained to use upstream context to choose between plausible continuations.
    """
    source_type = row["source_type"]
    true_target = row["target_type"]
    hard_pool = sorted(source_targets.get(source_type, set()) - {true_target})
    rng.shuffle(hard_pool)
    hard_count = min(len(hard_pool), max(1, count - 1))
    out: set[str] = set(hard_pool[:hard_count])
    attempts = 0
    pool = candidate_pool or keys
    while len(out) < count and pool and attempts < count * 40 + 20:
        candidate = rng.choice(pool)
        if candidate != true_target and (source_type, candidate) not in positive_pairs:
            out.add(candidate)
        attempts += 1
    return sorted(out)

"""Optional PyTorch neural pairwise recommender.

This is the first neural baseline in the experiment ladder: node-type
embeddings plus structured port/text/history features. It is intentionally
smaller and less expressive than the planned graph encoder so we can compare
it against strong non-neural baselines before adding GNN complexity.
"""

from __future__ import annotations

import random
from typing import Any

from .recommenders import LogisticPairRecommender, Recommender, sample_negative_pairs, structurally_possible

try:
    import torch
except ImportError:  # pragma: no cover - exercised only outside the ML venv
    torch = None


class NeuralPairRecommender(LogisticPairRecommender):
    name = "neural_pair"

    def __init__(
        self,
        *,
        embedding_dim: int = 8,
        hidden_dim: int = 32,
        epochs: int = 120,
        learning_rate: float = 0.03,
        negative_ratio: int = 20,
        batch_size: int = 256,
        seed: int = 7,
    ) -> None:
        super().__init__(epochs=epochs, learning_rate=learning_rate, negative_ratio=negative_ratio, seed=seed)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.net = None
        self.key_to_index: dict[str, int] = {}
        self.unknown_index = 0
        self.device = None

    def fit(self, transitions: list[dict[str, Any]], registry: dict[str, dict[str, Any]]) -> "NeuralPairRecommender":
        if torch is None:
            raise RuntimeError("neural_pair requires torch; run with the project .venv Python")
        Recommender.fit(self, transitions, registry)
        self._max_pair_count = max(self.pair_counts.values(), default=1)
        self._max_target_count = max(self.target_counts.values(), default=1)
        self._max_source_count = max(self.source_counts.values(), default=1)

        keys = sorted(registry)
        self.key_to_index = {key: i for i, key in enumerate(keys)}
        self.unknown_index = len(self.key_to_index)
        positive_pairs = set(self.pair_counts)
        positives = sorted(positive_pairs)
        rng = random.Random(self.seed)
        max_negatives = max(1, len(positives)) * self.negative_ratio
        negatives = sample_negative_pairs(keys, positive_pairs, max_negatives, rng)
        examples = [(pair, 1.0) for pair in positives] + [(pair, 0.0) for pair in negatives]
        if not examples:
            self.net = None
            return self

        torch.manual_seed(self.seed)
        random.seed(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = _PairNetwork(
            num_nodes=len(self.key_to_index) + 1,
            embedding_dim=self.embedding_dim,
            feature_dim=len(self.features(keys[0], keys[0])) if keys else 10,
            hidden_dim=self.hidden_dim,
        ).to(self.device)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        loss_fn = torch.nn.BCEWithLogitsLoss()

        src_idx = torch.tensor([self._index(pair[0]) for pair, _y in examples], dtype=torch.long, device=self.device)
        dst_idx = torch.tensor([self._index(pair[1]) for pair, _y in examples], dtype=torch.long, device=self.device)
        feats = torch.tensor([self.features(pair[0], pair[1]) for pair, _y in examples], dtype=torch.float32, device=self.device)
        labels = torch.tensor([y for _pair, y in examples], dtype=torch.float32, device=self.device)

        self.net.train()
        n = len(examples)
        for _epoch in range(self.epochs):
            order = torch.randperm(n, device=self.device)
            for start in range(0, n, self.batch_size):
                batch = order[start : start + self.batch_size]
                logits = self.net(src_idx[batch], dst_idx[batch], feats[batch])
                loss = loss_fn(logits, labels[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.net.eval()
        return self

    def score(self, source_type: str, candidate_type: str) -> float:
        if torch is None or self.net is None:
            return 0.0
        with torch.no_grad():
            src = torch.tensor([self._index(source_type)], dtype=torch.long, device=self.device)
            dst = torch.tensor([self._index(candidate_type)], dtype=torch.long, device=self.device)
            feats = torch.tensor([self.features(source_type, candidate_type)], dtype=torch.float32, device=self.device)
            logit = self.net(src, dst, feats)[0]
            return float(torch.sigmoid(logit).item())

    def rank(
        self,
        source_type: str,
        registry: dict[str, dict[str, Any]] | None = None,
        *,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Batch candidate scoring instead of one GPU kernel launch per node."""
        reg = registry or self.registry
        if torch is None or self.net is None or not reg:
            return super().rank(source_type, reg, top_k=top_k)
        cache_key = (source_type, id(reg))
        cached = self._rank_cache.get(cache_key)
        if cached is not None:
            self._rank_cache.move_to_end(cache_key)
            return list(cached[:top_k] if top_k else cached)
        keys = sorted(reg)
        rows = []
        with torch.no_grad():
            for start in range(0, len(keys), 1024):
                chunk = keys[start : start + 1024]
                src = torch.tensor([self._index(source_type)] * len(chunk), dtype=torch.long, device=self.device)
                dst = torch.tensor([self._index(key) for key in chunk], dtype=torch.long, device=self.device)
                feats = torch.tensor(
                    [self.features(source_type, key) for key in chunk],
                    dtype=torch.float32,
                    device=self.device,
                )
                scores = torch.sigmoid(self.net(src, dst, feats)).detach().cpu().tolist()
                rows.extend(
                    {
                        "type": key,
                        "label": (reg.get(key) or {}).get("label") or key,
                        "score": float(score),
                    }
                    for key, score in zip(chunk, scores)
                    if structurally_possible(self.registry.get(source_type) or {}, reg.get(key) or {})
                )
        rows.sort(key=lambda row: (-row["score"], row["type"]))
        self._rank_cache[cache_key] = rows
        if len(self._rank_cache) > self._rank_cache_size:
            self._rank_cache.popitem(last=False)
        return list(rows[:top_k] if top_k else rows)

    def _index(self, key: str) -> int:
        return self.key_to_index.get(key, self.unknown_index)


class _PairNetwork(torch.nn.Module if torch is not None else object):
    def __init__(self, *, num_nodes: int, embedding_dim: int, feature_dim: int, hidden_dim: int) -> None:
        if torch is None:
            return
        super().__init__()
        self.embedding = torch.nn.Embedding(num_nodes, embedding_dim)
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim * 2 + feature_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, max(hidden_dim // 2, 8)),
            torch.nn.ReLU(),
            torch.nn.Linear(max(hidden_dim // 2, 8), 1),
        )

    def forward(self, src, dst, features):
        if torch is None:
            raise RuntimeError("torch unavailable")
        x = torch.cat([self.embedding(src), self.embedding(dst), features], dim=1)
        return self.layers(x).squeeze(-1)

"""MiniLM text embeddings with persistent caching.

The recommender only embeds registry-level text (at most one text per node
type), not every edge. Embeddings are batch-encoded once and cached in SQLite
so cross-validation folds do not repeatedly tokenize or encode the same nodes.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
except ImportError:  # pragma: no cover - depends on the active environment
    torch = None
    AutoModel = None
    AutoTokenizer = None


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = PROJECT_ROOT / "trash" / "embedding_cache" / "minilm.sqlite3"


class MiniLMEmbedder:
    def __init__(
        self,
        *,
        model_name: str = MODEL_NAME,
        cache_path: str | Path = DEFAULT_CACHE,
        device: str | None = None,
        batch_size: int = 64,
        max_length: int = 256,
    ) -> None:
        if torch is None or AutoTokenizer is None or AutoModel is None:
            raise RuntimeError("MiniLM embeddings require torch and transformers")
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: the embedder is a process-wide singleton
        # (get_minilm_embedder) and gets used from whichever thread asks —
        # ASGI worker threads, TestClient portals, test runners. C-level
        # sqlite serialization plus the single-writer batch flow make this
        # safe; same justification as FeedbackStore.
        self.db = sqlite3.connect(str(self.cache_path), check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (cache_key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        self.db.commit()

    @property
    def dimension(self) -> int:
        return int(self.model.config.hidden_size)

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        values = [str(text or "") for text in texts]
        if not values:
            return np.zeros((0, self.dimension), dtype=np.float32)

        keys = [self._cache_key(text) for text in values]
        rows = self._fetch_cached(keys)
        output: list[np.ndarray | None] = [None] * len(values)
        missing: list[tuple[int, str, str]] = []
        for index, (key, text) in enumerate(zip(keys, values)):
            blob = rows.get(key)
            if blob is None:
                missing.append((index, key, text))
            else:
                output[index] = np.frombuffer(blob, dtype=np.float32).copy()

        for start in range(0, len(missing), self.batch_size):
            chunk = missing[start : start + self.batch_size]
            encoded = self._encode_batch([text for _index, _key, text in chunk])
            for row, (index, key, _text) in zip(encoded, chunk):
                vector = row.astype(np.float32, copy=False)
                output[index] = vector.copy()
                self.db.execute(
                    "INSERT OR REPLACE INTO embeddings (cache_key, vector) VALUES (?, ?)",
                    (key, vector.tobytes()),
                )
        self.db.commit()

        if any(row is None for row in output):
            raise RuntimeError("internal embedding cache error")
        return np.stack([row for row in output if row is not None]).astype(np.float32)

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            result = self.model(**encoded)
            hidden = result.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return normalized.detach().cpu().numpy().astype(np.float32)

    def _fetch_cached(self, keys: list[str]) -> dict[str, bytes]:
        if not keys:
            return {}
        rows: dict[str, bytes] = {}
        # SQLite commonly allows 999 host parameters. Chunk instead of relying
        # on a compile-time limit that varies across Python distributions.
        for start in range(0, len(keys), 900):
            chunk = keys[start : start + 900]
            marks = ",".join("?" for _ in chunk)
            for key, blob in self.db.execute(
                f"SELECT cache_key, vector FROM embeddings WHERE cache_key IN ({marks})",
                chunk,
            ):
                rows[key] = blob
        return rows

    def _cache_key(self, text: str) -> str:
        digest = hashlib.sha256((self.model_name + "\0" + text).encode("utf-8")).hexdigest()
        return f"{self.model_name}:{digest}"

    def close(self) -> None:
        self.db.close()


_EMBEDDER: MiniLMEmbedder | None = None


def embeddings_available() -> bool:
    return torch is not None and AutoTokenizer is not None and AutoModel is not None


def get_minilm_embedder(cache_path: str | Path | None = None) -> MiniLMEmbedder:
    """Process-wide embedder singleton.

    RUNBOOK_CACHE_DIR redirects the cache out of the research trash dir for
    production deployments; an explicit cache_path wins over everything.
    The first call fixes the singleton — configure before first use.
    """
    global _EMBEDDER
    if _EMBEDDER is None:
        import os
        chosen = cache_path
        if chosen is None:
            cache_dir = os.environ.get("RUNBOOK_CACHE_DIR")
            if cache_dir:
                chosen = Path(cache_dir) / "minilm.sqlite3"
        _EMBEDDER = MiniLMEmbedder(cache_path=chosen) if chosen else MiniLMEmbedder()
    return _EMBEDDER

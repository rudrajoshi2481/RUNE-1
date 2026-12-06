"""Persistent node/vector catalog for runbook-extracted node types.

SQLite is intentionally sufficient here: hundreds or thousands of nodes do not
need a separate vector database service. The store keeps canonical node JSON,
node-level MiniLM vectors, and port-level MiniLM vectors in one inspectable
file. Similarity search is exact brute-force cosine search, which is fast at
this scale and avoids approximate-index complexity.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np


class NodeVectorStore:
    """SQLite-backed semantic catalog for node types and their ports."""

    def __init__(self, path: str | Path, *, embedder: Any | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self._embedder = embedder
        self._create_schema()

    def _create_schema(self) -> None:
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS nodes (
                type TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                embedding_text TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS node_vectors (
                type TEXT PRIMARY KEY,
                vector BLOB NOT NULL,
                dim INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS port_vectors (
                node_type TEXT NOT NULL,
                direction TEXT NOT NULL,
                port_id TEXT NOT NULL,
                dtype TEXT NOT NULL,
                embedding_text TEXT NOT NULL,
                vector BLOB NOT NULL,
                dim INTEGER NOT NULL,
                PRIMARY KEY (node_type, direction, port_id)
            );
            """
        )
        self.db.commit()

    def rebuild(self, registry: dict[str, dict[str, Any]], *, embedder: Any | None = None) -> dict[str, Any]:
        """Replace the catalog with vectors for every node in `registry`."""
        embedder = embedder or self.embedder()
        keys = sorted(registry)
        node_texts = [node_embedding_text(registry[key], key) for key in keys]
        node_vectors = embedder.embed(node_texts) if keys else np.zeros((0, 0), dtype=np.float32)

        port_rows: list[tuple[str, str, str, str, str]] = []
        for key in keys:
            entry = registry[key]
            for direction, field in (("input", "input_ports"), ("output", "output_ports")):
                for port in entry.get(field) or []:
                    port_rows.append(
                        (
                            key,
                            direction,
                            str(port.get("id") or ""),
                            str(port.get("dtype") or "any"),
                            port_embedding_text(entry, port, direction),
                        )
                    )
        port_vectors = embedder.embed([row[4] for row in port_rows]) if port_rows else np.zeros((0, 0), dtype=np.float32)

        with self.db:
            self.db.execute("DELETE FROM nodes")
            self.db.execute("DELETE FROM node_vectors")
            self.db.execute("DELETE FROM port_vectors")
            self.db.executemany(
                "INSERT INTO nodes (type, label, embedding_text, payload) VALUES (?, ?, ?, ?)",
                [
                    (
                        key,
                        str(registry[key].get("label") or key),
                        node_texts[index],
                        json.dumps(registry[key], sort_keys=True),
                    )
                    for index, key in enumerate(keys)
                ],
            )
            self.db.executemany(
                "INSERT INTO node_vectors (type, vector, dim) VALUES (?, ?, ?)",
                [
                    (key, np.asarray(node_vectors[index], dtype=np.float32).tobytes(), int(node_vectors.shape[1]))
                    for index, key in enumerate(keys)
                ],
            )
            self.db.executemany(
                "INSERT INTO port_vectors (node_type, direction, port_id, dtype, embedding_text, vector, dim) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        key,
                        direction,
                        port_id,
                        dtype,
                        text,
                        np.asarray(port_vectors[index], dtype=np.float32).tobytes(),
                        int(port_vectors.shape[1]),
                    )
                    for index, (key, direction, port_id, dtype, text) in enumerate(port_rows)
                ],
            )
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('dimension', ?)", (str(int(node_vectors.shape[1] if len(node_vectors.shape) > 1 else 0)),))
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('created', ?)", (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),))
        return self.stats()

    def embedder(self) -> Any:
        if self._embedder is None:
            from .embeddings import get_minilm_embedder

            self._embedder = get_minilm_embedder()
        return self._embedder

    def node_count(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])

    def port_count(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM port_vectors").fetchone()[0])

    def dimension(self) -> int:
        row = self.db.execute("SELECT value FROM meta WHERE key='dimension'").fetchone()
        return int(row[0]) if row else 0

    def load_registry(self) -> dict[str, dict[str, Any]]:
        return {
            key: json.loads(payload)
            for key, payload in self.db.execute("SELECT type, payload FROM nodes ORDER BY type")
        }

    def node_vector(self, node_type: str) -> np.ndarray | None:
        row = self.db.execute("SELECT vector, dim FROM node_vectors WHERE type=?", (node_type,)).fetchone()
        if row is None:
            return None
        return np.frombuffer(row[0], dtype=np.float32).copy().reshape(int(row[1]))

    def all_node_vectors(self, node_types: Iterable[str] | None = None) -> dict[str, np.ndarray]:
        if node_types is None:
            rows = list(self.db.execute("SELECT type, vector, dim FROM node_vectors"))
        else:
            keys = list(node_types)
            rows = []
            for start in range(0, len(keys), 900):
                chunk = keys[start : start + 900]
                marks = ",".join("?" for _ in chunk)
                rows.extend(self.db.execute(f"SELECT type, vector, dim FROM node_vectors WHERE type IN ({marks})", chunk))
        return {
            key: np.frombuffer(blob, dtype=np.float32).copy().reshape(int(dim))
            for key, blob, dim in rows
        }

    def search_text(self, query: str, *, top_k: int = 10, candidate_types: Iterable[str] | None = None) -> list[dict[str, Any]]:
        query_vector = self.embedder().embed([query])[0]
        return self.search_vector(query_vector, top_k=top_k, candidate_types=candidate_types)

    def search_vector(
        self,
        vector: np.ndarray,
        *,
        top_k: int = 10,
        candidate_types: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        vectors = self.all_node_vectors(candidate_types)
        if not vectors:
            return []
        keys = sorted(vectors)
        matrix = np.stack([vectors[key] for key in keys]).astype(np.float32)
        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        denom = (np.linalg.norm(matrix, axis=1) * max(float(np.linalg.norm(query)), 1e-9))
        scores = (matrix @ query) / np.maximum(denom, 1e-9)
        order = np.argsort(-scores)[:top_k]
        labels = dict(self.db.execute("SELECT type, label FROM nodes"))
        return [
            {
                "type": keys[int(index)],
                "label": labels.get(keys[int(index)]) or keys[int(index)],
                "score": float(scores[int(index)]),
            }
            for index in order
        ]

    def similar_nodes(self, node_type: str, *, top_k: int = 10) -> list[dict[str, Any]]:
        vector = self.node_vector(node_type)
        if vector is None:
            raise KeyError(f"node type not in store: {node_type}")
        rows = self.search_vector(vector, top_k=top_k + 1)
        return [row for row in rows if row["type"] != node_type][:top_k]

    def similar_ports(self, query: str, *, top_k: int = 10) -> list[dict[str, Any]]:
        query_vector = self.embedder().embed([query])[0]
        rows = []
        for node_type, direction, port_id, dtype, blob, dim in self.db.execute(
            "SELECT node_type, direction, port_id, dtype, vector, dim FROM port_vectors"
        ):
            vector = np.frombuffer(blob, dtype=np.float32).reshape(int(dim))
            denom = float(np.linalg.norm(vector) * np.linalg.norm(query_vector))
            score = float(np.dot(vector, query_vector) / max(denom, 1e-9))
            rows.append(
                {
                    "node_type": node_type,
                    "direction": direction,
                    "port_id": port_id,
                    "dtype": dtype,
                    "score": score,
                }
            )
        rows.sort(key=lambda row: -row["score"])
        return rows[:top_k]

    def stats(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "nodes": self.node_count(),
            "ports": self.port_count(),
            "dimension": self.dimension(),
        }

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "NodeVectorStore":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def node_embedding_text(entry: dict[str, Any], fallback_type: str = "") -> str:
    return str(
        entry.get("embedding_text")
        or entry.get("text")
        or " ".join(
            part
            for part in [
                str(entry.get("label") or fallback_type),
                str(entry.get("description") or ""),
                str(entry.get("purpose") or ""),
                " ".join(entry.get("domain_tags") or []),
            ]
            if part
        )
        or fallback_type
    )


def port_embedding_text(entry: dict[str, Any], port: dict[str, Any], direction: str) -> str:
    parts = [
        str(entry.get("label") or entry.get("type") or ""),
        direction,
        str(port.get("id") or ""),
        str(port.get("name") or ""),
        str(port.get("dtype") or ""),
        str(port.get("description") or ""),
    ]
    return " ".join(part for part in parts if part)


def build_node_store(
    registry: dict[str, dict[str, Any]],
    path: str | Path,
    *,
    embedder: Any | None = None,
) -> NodeVectorStore:
    store = NodeVectorStore(path, embedder=embedder)
    store.rebuild(registry, embedder=embedder)
    return store

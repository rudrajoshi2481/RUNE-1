"""Optional ChromaDB vector-index backend for the node catalog.

The SQLite `NodeVectorStore` remains the canonical store — it holds payloads,
port rows, and exact vectors. Chroma is an indexing/search layer on top: it
keeps approximate nearest-neighbor search fast as the catalog grows toward
tens of thousands of nodes. At the current scale (hundreds of nodes) brute
force is already instant; this backend exists so the same code path scales
without redesign, and so embedding search can be batched on GPU.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np


def _import_chromadb():
    try:
        import chromadb  # type: ignore

        return chromadb
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "chromadb is not installed; run `uv pip install --python .venv/bin/python chromadb`"
        ) from exc


class ChromaNodeIndex:
    """Chroma-backed approximate search over a NodeVectorStore sqlite file."""

    def __init__(self, sqlite_path: str | Path, chroma_dir: str | Path, *, embedder: Any | None = None) -> None:
        chromadb = _import_chromadb()
        self.sqlite_path = Path(sqlite_path)
        self.chroma_dir = Path(chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._embedder = embedder
        self.nodes_col = self.client.get_or_create_collection(
            "nodes", metadata={"hnsw:space": "cosine"}
        )
        self.ports_col = self.client.get_or_create_collection(
            "ports", metadata={"hnsw:space": "cosine"}
        )

    def embedder(self) -> Any:
        if self._embedder is None:
            from .embeddings import get_minilm_embedder

            self._embedder = get_minilm_embedder()
        return self._embedder

    def rebuild_from_sqlite(self) -> dict[str, int]:
        """Copy vectors from the canonical SQLite store into Chroma collections."""
        con = sqlite3.connect(f"file:{self.sqlite_path}?mode=ro", uri=True)
        try:
            node_rows = con.execute(
                "SELECT n.type, n.label, n.embedding_text, v.vector, v.dim "
                "FROM nodes n JOIN node_vectors v ON v.type = n.type"
            ).fetchall()
            port_rows = con.execute(
                "SELECT node_type, direction, port_id, dtype, embedding_text, vector, dim "
                "FROM port_vectors"
            ).fetchall()
        finally:
            con.close()

        self._replace_collection(self.nodes_col, "nodes")
        self._replace_collection(self.ports_col, "ports")

        if node_rows:
            self._add_batched(
                self.nodes_col,
                ids=[row[0] for row in node_rows],
                embeddings=[self._blob(row[3], row[4]).tolist() for row in node_rows],
                metadatas=[{"label": row[1]} for row in node_rows],
                documents=[row[2] for row in node_rows],
            )
        if port_rows:
            self._add_batched(
                self.ports_col,
                ids=[f"{row[0]}|{row[1]}|{row[2]}" for row in port_rows],
                embeddings=[self._blob(row[5], row[6]).tolist() for row in port_rows],
                metadatas=[
                    {"node_type": row[0], "direction": row[1], "port_id": row[2], "dtype": row[3]}
                    for row in port_rows
                ],
                documents=[row[4] for row in port_rows],
            )
        return {"nodes": len(node_rows), "ports": len(port_rows)}

    def search_nodes(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        vector = self.embedder().embed([query])[0].tolist()
        result = self.nodes_col.query(query_embeddings=[vector], n_results=top_k)
        rows = []
        for node_type, distance, meta in zip(
            result["ids"][0], result["distances"][0], result["metadatas"][0]
        ):
            rows.append({
                "type": node_type,
                "label": (meta or {}).get("label", node_type),
                "score": 1.0 - float(distance),
            })
        return rows

    def search_ports(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        vector = self.embedder().embed([query])[0].tolist()
        result = self.ports_col.query(query_embeddings=[vector], n_results=top_k)
        rows = []
        for distance, meta in zip(result["distances"][0], result["metadatas"][0]):
            meta = meta or {}
            rows.append({
                "node_type": meta.get("node_type", ""),
                "direction": meta.get("direction", ""),
                "port_id": meta.get("port_id", ""),
                "dtype": meta.get("dtype", ""),
                "score": 1.0 - float(distance),
            })
        return rows

    @staticmethod
    def _add_batched(col: Any, *, ids: list, embeddings: list, metadatas: list, documents: list, batch: int = 2000) -> None:
        """Chroma rejects very large single inserts; chunk them."""
        for start in range(0, len(ids), batch):
            end = start + batch
            col.add(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
                documents=documents[start:end],
            )

    def _replace_collection(self, col: Any, name: str) -> None:
        try:
            self.client.delete_collection(name)
        except Exception:  # noqa: BLE001 - collection may not exist yet
            pass
        fresh = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
        if name == "nodes":
            self.nodes_col = fresh
        else:
            self.ports_col = fresh

    @staticmethod
    def _blob(blob: bytes, dim: int) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32, count=int(dim))

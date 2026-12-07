#!/usr/bin/env python3
"""Build an inspectable SQLite semantic node catalog from runbooks."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
from __future__ import annotations

import argparse
import json

from runbook_rec.node_store import NodeVectorStore
from runbook_rec.runbook import build_registry, load_corpus
from runbook_rec.hub_catalog import filter_used_packages, hub_registry
from runbook_rec.studio_catalog import load_studio_registry, merge_registry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=["data/sorcery_workspace/runbook"], help="runbook files or directories")
    parser.add_argument("--out", default="trash/node_db/sorcery_imported_nodes.sqlite3", help="SQLite node-vector store path")
    parser.add_argument("--include-constants", action="store_true", help="include sys:data:* literal nodes")
    parser.add_argument("--studio-db", default=None, help="optional Studio user db.sqlite containing installed custom nodes")
    parser.add_argument("--hub-packages", default=None, help="optional directory of downloaded hub pack dumps")
    parser.add_argument("--query", default=None, help="optional semantic node search query")
    parser.add_argument("--similar-to", default=None, help="optional node type for nearest-neighbor inspection")
    parser.add_argument("--port-query", default=None, help="optional semantic port search query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--used-packages-only", action="store_true", help="restrict hub catalog to packs exercised by the runbook corpus")
    parser.add_argument("--chroma-dir", default=None, help="also build a ChromaDB index of the catalog at this directory")
    args = parser.parse_args()

    docs = load_corpus(args.data)
    registry = build_registry(docs, include_constants=args.include_constants)
    observed_nodes = len(registry)
    catalog_nodes = 0
    if args.studio_db or args.hub_packages:
        catalog = {}
        if args.studio_db:
            catalog = merge_registry(catalog, load_studio_registry(args.studio_db))
        if args.hub_packages:
            hub_cat = hub_registry(args.hub_packages)
            if args.used_packages_only:
                hub_cat = filter_used_packages(hub_cat, set(registry))
            catalog = merge_registry(catalog, hub_cat)
        catalog_nodes = len(catalog)
        registry = merge_registry(registry, catalog)
    store = NodeVectorStore(args.out)
    stats = store.rebuild(registry)
    stats["runbooks"] = len(docs)
    stats["runbook_observed_nodes"] = observed_nodes
    stats["studio_catalog_nodes"] = catalog_nodes
    print(json.dumps(stats, indent=2, sort_keys=True))

    if args.query:
        print(f"\nquery: {args.query}")
        for index, row in enumerate(store.search_text(args.query, top_k=args.top_k), 1):
            print(f"{index}. {row['label']} ({row['type']}) cosine={row['score']:.3f}")

    if args.similar_to:
        print(f"\nsimilar to: {args.similar_to}")
        for index, row in enumerate(store.similar_nodes(args.similar_to, top_k=args.top_k), 1):
            print(f"{index}. {row['label']} ({row['type']}) cosine={row['score']:.3f}")

    if args.port_query:
        print(f"\nport query: {args.port_query}")
        for index, row in enumerate(store.similar_ports(args.port_query, top_k=args.top_k), 1):
            print(
                f"{index}. {row['node_type']} {row['direction']}:{row['port_id']} "
                f"dtype={row['dtype']} cosine={row['score']:.3f}"
            )
    store.close()
    if args.chroma_dir:
        from runbook_rec.chroma_store import ChromaNodeIndex

        index = ChromaNodeIndex(args.out, args.chroma_dir)
        chroma_stats = index.rebuild_from_sqlite()
        print(f"\nchroma index: {chroma_stats['nodes']} nodes, {chroma_stats['ports']} ports -> {args.chroma_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

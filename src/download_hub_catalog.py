"""Download every published node pack from a Sorcery extension hub.

Fetches `/v1/packages` then `/v1/packages/{owner}/{name}/nodes?full=1`
for each pack and writes the raw responses under `data/hub_packages/`:

    data/hub_packages/<owner>__<name>.json      one file per pack
    data/hub_packages/index.json                pack list + counts

Public packs need no auth on the testing hub profile.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def _get(base: str, path: str, timeout: int = 30) -> dict:
    url = base.rstrip("/") + path
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_hub_catalog(base: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    packages: list[dict] = []
    page = 200
    offset = 0
    while True:
        listing = _get(base, f"/v1/packages?limit={page}&offset={offset}")
        batch = listing.get("packages") or []
        packages.extend(batch)
        if len(batch) < page:
            break
        offset += page
    print(f"hub: {len(packages)} packages listed")

    index: list[dict] = []
    total_nodes = 0
    failures: list[str] = []
    for i, pack in enumerate(packages, 1):
        pack_id = pack["id"]
        fname = out_dir / (pack_id.replace("/", "__") + ".json")
        try:
            body = _get(base, f"/v1/packages/{pack_id}/nodes?full=1", timeout=60)
            nodes = body.get("nodes") or []
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"  [{i}/{len(packages)}] {pack_id}: FAILED ({exc})")
            failures.append(pack_id)
            continue
        payload = {
            "pack": pack,
            "nodes": nodes,
            "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        fname.write_text(json.dumps(payload, indent=1))
        total_nodes += len(nodes)
        index.append({
            "id": pack_id,
            "file": fname.name,
            "nodes": len(nodes),
            "version": pack.get("latest_version"),
            "description": pack.get("description", ""),
        })
        print(f"  [{i}/{len(packages)}] {pack_id}: {len(nodes)} nodes")

    (out_dir / "index.json").write_text(json.dumps({
        "hub": base,
        "packs": index,
        "total_packs": len(index),
        "total_nodes": total_nodes,
        "failures": failures,
    }, indent=1))
    print(f"total: {total_nodes} nodes across {len(index)} packs "
          f"({len(failures)} failures)")
    return {"packs": len(index), "nodes": total_nodes, "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hub", default="http://10.0.0.135:8091")
    parser.add_argument("--out", type=Path, default=Path("data/hub_packages"))
    args = parser.parse_args()
    download_hub_catalog(args.hub, args.out)


if __name__ == "__main__":
    main()

"""Real-time hub catalog resolution for the serving layer.

Fetches published node packs from the extension hub at boot (delegating to
the proven downloader in src/download_hub_catalog.py), writes them into a
local cache directory, and falls back gracefully when the hub is unreachable.
The recommender never hard-depends on network: a stale catalog serves fine
for hours or days because node semantics change slowly and user feedback
carries freshness.

Resolution order:
  1. live hub API (RUNBOOK_HUB_URL)     — freshest
  2. local cache dir                    — offline but previously fetched
  3. static dump (RUNBOOK_HUB_PACKAGES) — shipped artifact
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path


def fetch_live(hub_url: str, cache_dir: str | Path) -> dict:
    """Download the full catalog into cache_dir using the proven downloader."""
    # the downloader lives in src/ as a script; import it by path
    src_dir = Path(__file__).resolve().parent.parent.parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from download_hub_catalog import download_hub_catalog  # type: ignore

    # the downloader prints progress; swallow it for service logs
    buf = io.StringIO()
    with redirect_stdout(buf):
        result = download_hub_catalog(hub_url, Path(cache_dir))
    return result


def resolve_catalog_dir(
    *,
    hub_url: str | None,
    cache_dir: str | Path,
    static_dump: str | None,
) -> tuple[str | None, list[str]]:
    """Pick the best available catalog source.

    Returns (directory_or_none, resolution_log). Never raises: network
    failure must not prevent boot — stale catalog plus live feedback beats
    no service at all.
    """
    messages: list[str] = []
    cache = Path(cache_dir) / "hub_packages"
    if hub_url:
        try:
            result = fetch_live(hub_url, cache)
            if result.get("packs"):
                messages.append(f"hub: fetched {result['packs']} packs ({result['nodes']} nodes) live from {hub_url}")
                return str(cache), messages
            messages.append(f"hub: {hub_url} reachable but zero packs fetched; using cache")
        except Exception as exc:
            messages.append(f"hub: live fetch failed ({type(exc).__name__}: {exc}); falling back")
    if cache.exists() and any(cache.glob("*__*.json")):
        messages.append("hub: using cached packages")
        return str(cache), messages
    if static_dump and Path(static_dump).exists():
        messages.append("hub: using static dump")
        return static_dump, messages
    messages.append("hub: no catalog source available")
    return None, messages

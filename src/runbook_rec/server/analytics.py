"""Admin analytics — the feedback dashboard as a live server query surface.

Backend-agnostic: assembles metrics from portable SQL over the shared schema
plus the store's high-level methods. Powers GET /v1/admin/analytics so admins
get real-time numbers without notebook access or direct database credentials.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any

_QUERIES = {
    "event_window": "SELECT min(ts), max(ts), count(*) FROM events",
    "events_by_kind": "SELECT kind, count(*) FROM events GROUP BY kind ORDER BY 2 DESC",
    "user_count": "SELECT count(DISTINCT user_id) FROM events",
    "events_by_user": "SELECT user_id, count(*) FROM events GROUP BY user_id ORDER BY 2 DESC LIMIT 20",
    "accepts_total": "SELECT count(*) FROM events WHERE kind='accept'",
    "accepts_with_rank": "SELECT count(*) FROM events WHERE kind='accept' AND rank_shown IS NOT NULL",
    "accepts_with_ports": "SELECT count(*) FROM events WHERE kind='accept' AND meta_json LIKE '%source_port%'",
    "rank_acceptance": ("SELECT rank_shown, count(*) FROM events "
                        "WHERE kind='accept' AND rank_shown IS NOT NULL GROUP BY rank_shown ORDER BY 1"),
    "rank_outcomes": ("SELECT rank_shown, kind, count(*) FROM events "
                      "WHERE kind IN ('accept','reject','ignore') AND rank_shown IS NOT NULL "
                      "GROUP BY rank_shown, kind ORDER BY 1"),
    "decisions": "SELECT kind, count(*) FROM events WHERE kind IN ('accept','reject','ignore') GROUP BY kind",
    "wiring_rows": "SELECT count(*) FROM wirings",
    "transition_pairs": "SELECT count(*) FROM (SELECT 1 FROM transitions GROUP BY source_type, target_type) AS t",
    "canvas_stats": "SELECT count(*), coalesce(sum(node_count),0), coalesce(sum(edge_count),0) FROM canvases",
    "execution_stats": "SELECT status, count(*) FROM executions GROUP BY status",
    "hourly_volume": ("SELECT cast(ts/3600 as integer)*3600 AS bucket, count(*) FROM events "
                      "GROUP BY bucket ORDER BY bucket DESC LIMIT 48"),
    "hourly_by_kind": ("SELECT cast(ts/3600 as integer)*3600 AS bucket, kind, count(*) FROM events "
                       "GROUP BY bucket, kind ORDER BY bucket DESC LIMIT 288"),
    "accept_timestamps": "SELECT ts FROM events WHERE kind='accept' ORDER BY ts",
    "transition_timestamps": "SELECT last_ts FROM transitions ORDER BY last_ts",
    "top_transitions": ("SELECT source_type, target_type, sum(count) FROM transitions "
                        "GROUP BY source_type, target_type ORDER BY 3 DESC LIMIT 15"),
    "event_types": ("SELECT kind, source_type, candidate_type, count(*) FROM events "
                    "GROUP BY kind, source_type, candidate_type"),
    "canvas_graphs": "SELECT graph_json FROM canvases",
}


def _registry_meta(registry: dict[str, dict[str, Any]] | None, node_type: str) -> tuple[list[str], str]:
    if not registry or not node_type:
        return [], ""
    entry = registry.get(node_type) or {}
    tags = [str(t) for t in (entry.get("domain_tags") or []) if t]
    pack = str(entry.get("pack") or "")
    return tags, pack


def _type_label(registry: dict[str, dict[str, Any]] | None, node_type: str) -> str:
    """Human title from the catalog; fall back to the raw type id."""
    if not node_type:
        return ""
    if not registry:
        return str(node_type)
    entry = registry.get(node_type) or {}
    label = str(entry.get("label") or "").strip()
    return label or str(node_type)


def _labeled_pair(
    registry: dict[str, dict[str, Any]] | None,
    source: str,
    target: str,
    count: Any,
    *,
    target_key: str = "target_type",
) -> dict[str, Any]:
    return {
        "source_type": source,
        target_key: target,
        "source_label": _type_label(registry, source),
        "target_label" if target_key == "target_type" else "candidate_label": _type_label(registry, target),
        "count": count,
    }


def _credit_type(
    node_type: str,
    weight: float,
    registry: dict[str, dict[str, Any]] | None,
    domain: Counter,
    packs: Counter,
) -> None:
    tags, pack = _registry_meta(registry, node_type)
    for tag in tags:
        domain[tag] += weight
    if pack:
        packs[pack] += weight


def _usage_from_store(
    store_rows: dict[str, list],
    registry: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    """Roll live feedback + canvas nodes up to hub package / domain_tag."""
    domain_events: Counter = Counter()
    domain_accepts: Counter = Counter()
    pack_events: Counter = Counter()
    pack_accepts: Counter = Counter()
    domain_canvas: Counter = Counter()
    pack_canvas: Counter = Counter()
    unresolved_events = 0
    resolved_events = 0

    for kind, src, cand, count in store_rows.get("event_types") or []:
        weight = float(count or 0)
        before = sum(domain_events.values()) + sum(pack_events.values())
        for node_type in (src, cand):
            if not node_type:
                continue
            _credit_type(str(node_type), weight, registry, domain_events, pack_events)
            if kind == "accept":
                _credit_type(str(node_type), weight, registry, domain_accepts, pack_accepts)
        after = sum(domain_events.values()) + sum(pack_events.values())
        if after > before:
            resolved_events += weight
        else:
            unresolved_events += weight

    for (raw,) in store_rows.get("canvas_graphs") or []:
        try:
            graph = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except (TypeError, json.JSONDecodeError):
            continue
        for node in graph.get("nodes") or []:
            if not isinstance(node, dict):
                continue
            # Prefer stable catalog id (origin), then type, then id.
            node_type = str(
                node.get("origin")
                or node.get("type")
                or node.get("ref")
                or ""
            )
            if not node_type:
                continue
            _credit_type(node_type, 1.0, registry, domain_canvas, pack_canvas)

    top_domain = []
    for tag, events in domain_events.most_common(15):
        top_domain.append({
            "tag": tag,
            "events": int(events),
            "accepts": int(domain_accepts.get(tag, 0)),
            "canvas_nodes": int(domain_canvas.get(tag, 0)),
        })
    # Include canvas-only hot tags that never appeared in feedback yet.
    for tag, nodes in domain_canvas.most_common(15):
        if tag in domain_events:
            continue
        top_domain.append({
            "tag": tag,
            "events": 0,
            "accepts": 0,
            "canvas_nodes": int(nodes),
        })
    top_domain = sorted(
        top_domain,
        key=lambda r: (r["events"], r["canvas_nodes"], r["accepts"]),
        reverse=True,
    )[:15]

    top_pack = []
    for pack, events in pack_events.most_common(15):
        top_pack.append({
            "pack": pack,
            "events": int(events),
            "accepts": int(pack_accepts.get(pack, 0)),
            "canvas_nodes": int(pack_canvas.get(pack, 0)),
        })
    for pack, nodes in pack_canvas.most_common(15):
        if pack in pack_events:
            continue
        top_pack.append({
            "pack": pack,
            "events": 0,
            "accepts": 0,
            "canvas_nodes": int(nodes),
        })
    top_pack = sorted(
        top_pack,
        key=lambda r: (r["events"], r["canvas_nodes"], r["accepts"]),
        reverse=True,
    )[:15]

    return {
        "by_domain_tag": top_domain,
        "by_pack": top_pack,
        "coverage": {
            "event_type_rows_resolved": int(resolved_events),
            "event_type_rows_unresolved": int(unresolved_events),
            "distinct_domain_tags": len(domain_events) or len(domain_canvas),
            "distinct_packs": len(pack_events) or len(pack_canvas),
        },
    }


def _with_since(sql: str, since: float | None, ts_col: str = "ts") -> str:
    """Inject a lower bound on event/transition timestamps when requested."""
    if since is None:
        return sql
    bound = float(since)
    upper = sql.upper()
    if " WHERE " in upper:
        # Insert AND after the first WHERE clause body start.
        idx = upper.index(" WHERE ") + len(" WHERE ")
        return sql[:idx] + f"{ts_col} >= {bound} AND " + sql[idx:]
    # FROM <table> … — insert WHERE before GROUP/ORDER/LIMIT
    for marker in (" GROUP BY ", " ORDER BY ", " LIMIT "):
        m = upper.find(marker)
        if m != -1:
            return sql[:m] + f" WHERE {ts_col} >= {bound}" + sql[m:]
    return sql + f" WHERE {ts_col} >= {bound}"


def collect(
    store,
    known_types: set[str],
    known_pairs: set[tuple[str, str]],
    registry: dict[str, dict[str, Any]] | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    event_keys = {
        "event_window", "events_by_kind", "user_count", "events_by_user",
        "accepts_total", "accepts_with_rank", "accepts_with_ports",
        "rank_acceptance", "rank_outcomes", "decisions",
        "hourly_volume", "hourly_by_kind", "accept_timestamps", "event_types",
    }
    transition_ts_keys = {"transition_timestamps"}
    rows = {}
    for key, sql in _QUERIES.items():
        if key in event_keys:
            rows[key] = store.query_rows(_with_since(sql, since, "ts"))
        elif key in transition_ts_keys:
            rows[key] = store.query_rows(_with_since(sql, since, "last_ts"))
        else:
            rows[key] = store.query_rows(sql)

    window = rows["event_window"][0] if rows["event_window"] else (None, None, 0)
    by_kind = {k: c for k, c in rows["events_by_kind"]}
    decisions = {k: c for k, c in rows["decisions"]}
    total_decisions = sum(decisions.values())
    accepts = rows["accepts_total"][0][0]
    accepts_rank = rows["accepts_with_rank"][0][0]
    accepts_ports = rows["accepts_with_ports"][0][0]

    try:
        neg_rows = store.query_rows(
            "SELECT source_type, candidate_type, count(*) FROM events "
            "WHERE kind IN ('reject','ignore') GROUP BY 1,2 ORDER BY 3 DESC LIMIT 200")
        saturated = sum(1 for _s, _t, c in neg_rows if c >= 8)  # heavy negative evidence
    except Exception:
        neg_rows, saturated = [], 0

    gaps_pairs, gaps_types = set(), set()
    for src, tgt, _c in rows["top_transitions"]:
        if (src, tgt) not in known_pairs:
            gaps_pairs.add(f"{src} -> {tgt}")
        for t in (src, tgt):
            if t not in known_types:
                gaps_types.add(t)

    exec_rows = rows["execution_stats"]
    canvas_row = rows["canvas_stats"][0] if rows["canvas_stats"] else (0, 0, 0)

    # Stacked hourly series for the dashboard (bucket → {kind: count}).
    hourly_kinds: dict[int, dict[str, Any]] = {}
    for bucket, kind, count in reversed(rows["hourly_by_kind"]):
        row = hourly_kinds.setdefault(int(bucket), {"ts": int(bucket)})
        row[str(kind)] = int(count)

    # Accept % by rank (notebook panel 3).
    rank_buckets: dict[str, dict[str, int]] = {}
    for rank, kind, count in rows["rank_outcomes"]:
        key = str(rank)
        bucket = rank_buckets.setdefault(key, {"accept": 0, "reject": 0, "ignore": 0})
        bucket[str(kind)] = int(count)
    rank_rates = []
    for rank in sorted(rank_buckets, key=lambda r: float(r) if r.replace(".", "", 1).isdigit() else r):
        parts = rank_buckets[rank]
        outcomes = parts["accept"] + parts["reject"] + parts["ignore"]
        rank_rates.append({
            "rank": rank,
            "accept_pct": round(100.0 * parts["accept"] / outcomes, 1) if outcomes else 0.0,
            **parts,
        })

    neg_dist: dict[int, int] = {}
    for _s, _t, c in neg_rows:
        n = int(c)
        neg_dist[n] = neg_dist.get(n, 0) + 1

    accept_ts = [float(t) for (t,) in rows["accept_timestamps"]]
    transition_ts = [float(t) for (t,) in rows["transition_timestamps"]]
    usage = _usage_from_store(rows, registry)

    return {
        "generated_ts": time.time(),
        "since": since,
        "store": store.describe(),
        "kpis": {
            "window_start": window[0], "window_end": window[1], "events": window[2],
            "users": rows["user_count"][0][0],
            "events_by_kind": by_kind,
            "acceptance_rate": (decisions.get("accept", 0) / total_decisions) if total_decisions else None,
            "learned_transition_pairs": rows["transition_pairs"][0][0],
            "port_level_wirings": rows["wiring_rows"][0][0],
        },
        "funnel": {
            "impression": by_kind.get("impression", 0),
            "accept": decisions.get("accept", 0),
            "reject": decisions.get("reject", 0),
            "ignore": decisions.get("ignore", 0),
        },
        "rank_acceptance": {str(r): c for r, c in rows["rank_acceptance"]},
        "rank_acceptance_rates": rank_rates,
        "scorecard": {
            "accepts_total": accepts,
            "accepts_with_rank_pct": round(100.0 * accepts_rank / accepts, 1) if accepts else None,
            "accepts_with_ports_pct": round(100.0 * accepts_ports / accepts, 1) if accepts else None,
            "wiring_rows": rows["wiring_rows"][0][0],
        },
        "negative_memory": {
            "tracked_pairs": len(neg_rows),
            "pairs_with_8plus_negatives": saturated,
            "distribution": [{"n": n, "pairs": neg_dist[n]} for n in sorted(neg_dist)],
            "top": [
                _labeled_pair(registry, s, t, c, target_key="candidate_type")
                for s, t, c in neg_rows[:12]
            ],
        },
        "top_transitions": [
            _labeled_pair(registry, s, t, c) for s, t, c in rows["top_transitions"]
        ],
        "coverage_gaps": {"novel_pairs": sorted(gaps_pairs), "novel_types": sorted(gaps_types)},
        "canvases": {"count": canvas_row[0], "total_nodes": canvas_row[1], "total_edges": canvas_row[2]},
        "executions": {s: c for s, c in exec_rows},
        "events_by_user": {u: c for u, c in rows["events_by_user"]},
        "type_labels": {
            t: _type_label(registry, t)
            for t in sorted({
                *(s for s, _t, _c in rows["top_transitions"]),
                *(t for _s, t, _c in rows["top_transitions"]),
                *(s for s, _t, _c in neg_rows),
                *(t for _s, t, _c in neg_rows),
                *(str(src) for _k, src, _cand, _c in (rows.get("event_types") or []) if src),
                *(str(cand) for _k, _src, cand, _c in (rows.get("event_types") or []) if cand),
            })
        },
        "hourly_volume": [{"ts": b, "events": c} for b, c in reversed(rows["hourly_volume"])],
        "hourly_volume_by_kind": [hourly_kinds[ts] for ts in sorted(hourly_kinds)],
        "learning_curve": {
            "transitions": [{"ts": t, "n": i + 1} for i, t in enumerate(transition_ts)],
            "accepts": [{"ts": t, "n": i + 1} for i, t in enumerate(accept_ts)],
        },
        "usage": usage,
    }

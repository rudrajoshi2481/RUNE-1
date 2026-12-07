"""FastAPI surface for the runbook recommendation service.

Endpoints (all under /v1):
  POST /v1/suggest/next       next-node or branch suggestions
  POST /v1/suggest/insertion  middle-node suggestions for A -> ? -> C
  POST /v1/suggest/wiring     edge prediction over existing-node pairs
  POST /v1/feedback           impression/accept/reject/ignore events
  POST /v1/transition         a real wired edge (strongest learning signal)
  POST /v1/canvas/snapshot    full-canvas snapshot upsert (training-ready graphs)
  GET  /v1/canvas/{u}/{c}     retrieve one stored canvas snapshot
  POST /v1/execution          workflow run outcome (success/failed/...) — ground truth
  GET  /v1/user/{id}/stats    per-user learning state
  GET  /v1/stats              service + catalog state
  GET  /health                liveness probe

Feedback contract (one channel per materialized edge, never both):
  - suggestion accepted and wired from a suggestion fan: fire feedback
    kind=accept with source/candidate types and the accepted ports. The
    server itself reinforces the transition + wiring evidence.
  - edge wired manually (no suggestion involved): fire /v1/transition
    with types and ports.
  Firing both for one gesture double-counts the edge; the server absorbs
  only ordering accidents inside a short window.
"""

from __future__ import annotations

from typing import Any

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from .config import ServerConfig
from .service import RecommendationService


class SuggestNextRequest(BaseModel):
    user_id: str = "anonymous"
    source_type: str
    exclude_types: list[str] = Field(default_factory=list)
    top_k: int | None = None
    task: str = "next"  # next | branch — same scorer, branch adds sibling exclusion


class SuggestPrevRequest(BaseModel):
    user_id: str = "anonymous"
    target_type: str
    exclude_types: list[str] = Field(default_factory=list)
    top_k: int | None = None


class SuggestInsertionRequest(BaseModel):
    user_id: str = "anonymous"
    upstream_type: str
    downstream_type: str
    top_k: int | None = None


class WiringPair(BaseModel):
    source_type: str
    target_type: str


class SuggestWiringRequest(BaseModel):
    user_id: str = "anonymous"
    # one drop fans out to 2N candidate pairs in the studio — 200 caps
    # pathological graphs without ever clipping a real one
    pairs: list[WiringPair] = Field(default_factory=list, max_length=200)


class FeedbackRequest(BaseModel):
    user_id: str = "anonymous"
    kind: str  # impression | accept | reject | ignore | insert | delete
    source_type: str | None = None
    candidate_type: str | None = None
    task: str = "next"
    rank_shown: int | None = None
    # Exact ports involved in the accepted/rejected wiring. Optional but
    # precious: port-level evidence is what retraining uses to improve
    # wiring prediction; type pairs alone can never teach it.
    source_port: str | None = None
    target_port: str | None = None
    # The canvas this event happened in — the join key that lets retraining
    # reconstruct what surrounded the suggestion. Optional, high value.
    canvas_id: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class TransitionRequest(BaseModel):
    user_id: str = "anonymous"
    source_type: str
    target_type: str
    source_port: str | None = None
    target_port: str | None = None
    canvas_id: str | None = None


class ExecutionRequest(BaseModel):
    user_id: str = "anonymous"
    # Should match the canvas_id used in snapshots so run outcomes join
    # against the exact graph version that was executed.
    canvas_id: str | None = None
    status: str  # success | failed | partial | cancelled
    runtime_s: float | None = None
    error: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class CanvasSnapshotRequest(BaseModel):
    user_id: str = "anonymous"
    # Client-owned stable identity of the canvas file (uuid, hash, studio
    # document id — the server never invents one). Re-saving the same canvas
    # updates the stored row in place; the checksum dedupes no-op saves.
    canvas_id: str
    title: str | None = None
    # The complete canvas in runbook format: {"id": ..., "name": ...,
    # "nodes": [{"id", "ref", "origin", "label", "params", "in", "out", ...}],
    # "edges": [{"from": "node.port", "to": "node.port"}]}. Stored verbatim,
    # so snapshots export directly as training-ready .runbook files.
    graph: dict[str, Any]


def create_app(config: ServerConfig | None = None, service: RecommendationService | None = None) -> FastAPI:
    config = config or ServerConfig.from_env()
    service = service or RecommendationService(config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if service.base is None:
            service.start()
        yield
        service.close()

    app = FastAPI(title="RUNE-1", version="1.0.0", description="Runbook Understanding & Next-node Engine — workflow recommendation service", lifespan=lifespan)
    app.state.service = service

    # server-side latency observability — authoritative under load because it
    # is immune to client-harness artifacts. Ring buffer per route family.
    import collections
    import time as _time

    histograms: dict[str, collections.deque] = collections.defaultdict(lambda: collections.deque(maxlen=4096))

    @app.middleware("http")
    async def _timing_middleware(request, call_next):
        t0 = _time.perf_counter()
        response = await call_next(request)
        ms = (_time.perf_counter() - t0) * 1000.0
        key = f"{request.method} {request.url.path}"
        histograms[key].append(ms)
        return response

    @app.get("/v1/metrics")
    def metrics() -> dict[str, Any]:
        def pct(vals, p):
            if not vals:
                return 0.0
            vals = sorted(vals)
            return round(vals[min(len(vals) - 1, int(len(vals) * p))], 2)
        out = {}
        for key, buf in histograms.items():
            vals = list(buf)
            out[key] = {
                "count": len(vals),
                "p50_ms": pct(vals, 0.50),
                "p95_ms": pct(vals, 0.95),
                "p99_ms": pct(vals, 0.99),
                "max_ms": round(max(vals), 2) if vals else 0.0,
            }
        return out

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "catalog_nodes": len(service.registry)}

    @app.get("/v1/stats")
    def stats() -> dict[str, Any]:
        return service.stats()

    @app.get("/v1/admin/analytics")
    def admin_analytics(since: float | None = None) -> dict[str, Any]:
        """Real-time feedback analytics for admins — KPIs, funnel, scorecard,
        coverage gaps, canvas/execution stats, and where the data lives.
        Optional `since` (unix seconds) windows event-derived metrics."""
        return service.analytics(since=since)



    @app.get("/v1/user/{user_id}/stats")
    def user_stats(user_id: str) -> dict[str, Any]:
        return service.user_stats(user_id)

    @app.post("/v1/suggest/next")
    def suggest_next(req: SuggestNextRequest, request: Request) -> dict[str, Any]:
        return service.suggest_next(
            req.user_id, req.source_type,
            exclude_types=req.exclude_types, top_k=req.top_k, task=req.task,
        )

    @app.post("/v1/suggest/prev")
    def suggest_prev(req: SuggestPrevRequest) -> dict[str, Any]:
        return service.suggest_prev(
            req.user_id, req.target_type,
            exclude_types=req.exclude_types, top_k=req.top_k,
        )

    @app.post("/v1/suggest/insertion")
    def suggest_insertion(req: SuggestInsertionRequest) -> dict[str, Any]:
        return service.suggest_insertion(
            req.user_id, req.upstream_type, req.downstream_type, top_k=req.top_k,
        )

    @app.post("/v1/suggest/wiring")
    def suggest_wiring(req: SuggestWiringRequest) -> dict[str, Any]:
        return service.suggest_wiring(
            req.user_id, [p.model_dump() for p in req.pairs],
        )

    @app.post("/v1/feedback")
    def feedback(req: FeedbackRequest) -> dict[str, Any]:
        return service.record_feedback(
            req.user_id, req.kind, source_type=req.source_type,
            candidate_type=req.candidate_type, task=req.task,
            rank_shown=req.rank_shown,
            source_port=req.source_port, target_port=req.target_port,
            canvas_id=req.canvas_id,
            meta=req.meta,
        )

    @app.post("/v1/transition")
    def transition(req: TransitionRequest) -> dict[str, Any]:
        return service.record_transition(
            req.user_id, req.source_type, req.target_type,
            source_port=req.source_port, target_port=req.target_port,
            canvas_id=req.canvas_id,
        )

    @app.post("/v1/execution")
    def execution(req: ExecutionRequest) -> dict[str, Any]:
        return service.record_execution(
            req.user_id, req.canvas_id, req.status,
            runtime_s=req.runtime_s, error=req.error, meta=req.meta,
        )

    @app.post("/v1/canvas/snapshot")
    def canvas_snapshot(req: CanvasSnapshotRequest) -> dict[str, Any]:
        return service.save_canvas(req.user_id, req.canvas_id, req.title, req.graph)

    @app.get("/v1/canvas/{user_id}/{canvas_id}")
    def canvas_get(user_id: str, canvas_id: str) -> dict[str, Any]:
        return service.get_canvas(user_id, canvas_id)

    return app

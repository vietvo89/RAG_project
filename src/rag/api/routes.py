"""HTTP routes. Business logic lives in RagService, GraphFactory, and the ingestion pipeline."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette import status

from rag.api.metrics import CHUNKS_INGESTED, QUERIES_TOTAL, QUERY_LATENCY
from rag.api.schemas import (
    Citation,
    ContextChunk,
    IngestRequest,
    IngestResponse,
    ModelOption,
    ModelsResponse,
    QueryOptions,
    QueryRequest,
    QueryResponse,
)
from rag.config import Settings
from rag.graph.factory import GraphFactory, ModelUnavailable
from rag.ingestion.loaders import SourceDocument
from rag.service import RagService

log = logging.getLogger(__name__)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def build_router(auth: Callable[..., Awaitable[str]], settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["rag"])

    async def _service_for(request: Request, options: QueryOptions | None) -> RagService:
        factory: GraphFactory = request.app.state.factory
        try:
            graph = await factory.get(options.overrides() if options else {})
        except ModelUnavailable as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return RagService(graph)

    @router.get("/models", response_model=ModelsResponse)
    async def models(request: Request, tenant: str = Depends(auth)) -> ModelsResponse:
        """Models the caller can choose from, plus the server default."""
        factory: GraphFactory = request.app.state.factory
        options, error = await factory.available_models()
        base = factory.base_settings
        return ModelsResponse(
            default=ModelOption(provider=base.llm_provider, model=base.llm_model),
            options=[ModelOption.model_validate(o) for o in options],
            local_error=error,
        )

    @router.post("/query", response_model=QueryResponse)
    async def query(
        body: QueryRequest, request: Request, tenant: str = Depends(auth)
    ) -> QueryResponse:
        service = await _service_for(request, body.options)
        thread_id = body.thread_id or uuid.uuid4().hex
        started = time.perf_counter()
        try:
            result = await service.answer(body.question, tenant, thread_id)
        except Exception:
            QUERIES_TOTAL.labels(status="error").inc()
            log.exception("query_failed", extra={"tenant_id": tenant, "thread_id": thread_id})
            raise HTTPException(status_code=500, detail="internal error") from None
        finally:
            QUERY_LATENCY.observe(time.perf_counter() - started)
        QUERIES_TOTAL.labels(status="ok").inc()
        return QueryResponse(
            thread_id=thread_id,
            answer=result.answer,
            grounded=result.grounded,
            grounding_feedback=result.grounding_feedback,
            citations=[Citation(**c) for c in result.citations],
            context=[ContextChunk.model_validate(c) for c in result.context],
            trace=result.trace,
        )

    @router.post("/query/stream")
    async def query_stream(
        body: QueryRequest, request: Request, tenant: str = Depends(auth)
    ) -> StreamingResponse:
        service = await _service_for(request, body.options)
        thread_id = body.thread_id or uuid.uuid4().hex

        async def events() -> AsyncIterator[str]:
            yield _sse("thread", {"thread_id": thread_id})
            try:
                async for event in service.events(body.question, tenant, thread_id):
                    yield _sse(event.pop("type"), event)
            except Exception:
                log.exception("stream_failed", extra={"tenant_id": tenant})
                yield _sse("error", {"detail": "internal error"})
            yield _sse("done", {})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/ingest", response_model=IngestResponse)
    async def ingest(
        body: IngestRequest, request: Request, tenant: str = Depends(auth)
    ) -> IngestResponse:
        if len(body.documents) > settings.max_ingest_documents:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "too many documents")
        if sum(len(d.text) for d in body.documents) > settings.max_ingest_chars:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "payload too large")
        components = request.app.state.components
        report = await components.ingestion.ingest(
            [
                SourceDocument(source=d.source, text=d.text, tenant_id=tenant, metadata=d.metadata)
                for d in body.documents
            ]
        )
        CHUNKS_INGESTED.inc(report.chunks_written)
        return IngestResponse(
            documents_received=report.documents_received,
            documents_ingested=report.documents_ingested,
            documents_skipped=report.documents_skipped,
            chunks_written=report.chunks_written,
        )

    return router

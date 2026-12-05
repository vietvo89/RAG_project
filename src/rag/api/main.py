"""FastAPI application factory.

Run: uvicorn rag.api.main:create_app --factory --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from rag import __version__
from rag.api.auth import make_auth_dependency
from rag.api.routes import build_router
from rag.config import Settings, get_settings
from rag.container import Components, build_checkpointer, build_components
from rag.graph.factory import GraphFactory
from rag.logging_setup import configure_logging


def create_app(settings: Settings | None = None, components: Components | None = None) -> FastAPI:
    """`components` lets tests inject fakes; in production it is built from settings."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if components is not None:
            comps = components
            saver: BaseCheckpointSaver[Any] = MemorySaver()
        else:
            comps = await build_components(settings)
            saver = await build_checkpointer(settings, comps.closers)
        factory = GraphFactory(settings, comps, saver)
        await factory.get({})  # build the default graph now so misconfiguration fails at startup
        app.state.components = comps
        app.state.factory = factory
        try:
            yield
        finally:
            if components is None:
                await comps.close()

    app = FastAPI(
        title="Agentic RAG Service",
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(build_router(make_auth_dependency(settings), settings))

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    async def ready() -> Response:
        """Readiness: dependencies that serve traffic are reachable."""
        comps: Components = app.state.components
        if await comps.store.ping():
            return JSONResponse({"status": "ready"})
        return JSONResponse({"status": "vector store unavailable"}, status_code=503)

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app

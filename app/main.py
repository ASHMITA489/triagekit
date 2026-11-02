"""FastAPI entrypoint. API under /api; the built React app (frontend/dist) is served at /.

Run: uvicorn app.main:app --port 8000
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import metrics, tickets, webhooks, workspaces
from app.api.deps import default_paste_limiter
from app.core.processing import TriageService, Worker
from app.ingestion.zendesk_source import ZendeskClient, ZendeskConfig, ZendeskWriteback
from app.paths import ROOT

FRONTEND_DIST = ROOT / "frontend" / "dist"


def default_service() -> TriageService:
    from app.db.session import get_engine, session_factory
    from app.embeddings.embedder import Embedder

    return TriageService(session_factory(get_engine()), Embedder())


def create_app(
    service: TriageService | None = None,
    sync_processing: bool = False,
    frontend_dist: Path | None = FRONTEND_DIST,
    zendesk: ZendeskConfig | None = None,
    zendesk_client: ZendeskClient | None = None,
) -> FastAPI:
    """sync_processing runs the pipeline inline (tests); otherwise a worker thread does it.
    Zendesk settings come from the environment unless given."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.service is None:
            app.state.service = default_service()
            app.state.worker = Worker(app.state.service, sync=sync_processing)
        cfg: ZendeskConfig = app.state.zendesk
        if cfg.can_write_back:
            app.state.service.add_listener(
                ZendeskWriteback(app.state.service.sessions, cfg, zendesk_client)
            )
            logging.getLogger(__name__).info(
                "Zendesk write-back on: %s.zendesk.com -> workspace %s", cfg.subdomain,
                cfg.workspace,
            )
        app.state.worker.start()
        yield
        app.state.worker.stop()

    app = FastAPI(title="TriageKit", version="0.1.0", lifespan=lifespan)
    app.state.service = service
    app.state.worker = Worker(service, sync=sync_processing) if service else None
    app.state.paste_limiter = default_paste_limiter()
    app.state.zendesk = zendesk or ZendeskConfig.from_env()

    for module in (tickets, workspaces, metrics, webhooks):
        app.include_router(module.router)

    @app.get("/api/health", tags=["health"])
    def health() -> dict:
        return {"status": "ok"}

    if frontend_dist is not None and (frontend_dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=frontend_dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            if path.startswith("api/"):
                raise HTTPException(404)
            file = frontend_dist / path
            if path and file.is_file() and file.resolve().is_relative_to(frontend_dist.resolve()):
                return FileResponse(file)
            return FileResponse(frontend_dist / "index.html")  # client-side routes

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
app = create_app()

"""Workspace routes: list, config view with KB status, reindex."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_service, get_session, resolve_workspace
from app.api.schemas import KBStatus, ReindexOut, WorkspaceDetail, WorkspaceSummary
from app.core.processing import TriageService
from app.db.models import KBChunkRow, TicketRow
from app.paths import WORKSPACES_DIR
from app.workspace import WorkspaceConfig

router = APIRouter(prefix="/api/workspaces", tags=["workspaces"])


def available_workspaces() -> list[str]:
    return sorted(
        p.parent.name
        for p in WORKSPACES_DIR.glob("*/workspace.yaml")
        if not p.parent.name.startswith("_")
    )


def kb_status(session: Session, name: str) -> KBStatus:
    chunks, docs, last = session.execute(
        select(
            func.count(KBChunkRow.id),
            func.count(func.distinct(KBChunkRow.source_url)),
            func.max(KBChunkRow.indexed_at),
        ).where(KBChunkRow.workspace_id == name)
    ).one()
    return KBStatus(chunks=chunks, documents=docs, last_indexed_at=last)


def summary(session: Session, ws: WorkspaceConfig) -> dict:
    tickets = session.scalar(
        select(func.count()).select_from(TicketRow).where(TicketRow.workspace_id == ws.name)
    )
    return {
        "name": ws.name,
        "description": ws.description,
        "product_name": ws.product_name,
        "categories": ws.categories,
        "kb": kb_status(session, ws.name),
        "tickets": tickets or 0,
    }


@router.get("", response_model=list[WorkspaceSummary])
def list_workspaces(
    session: Session = Depends(get_session), service: TriageService = Depends(get_service)
) -> list[WorkspaceSummary]:
    return [
        WorkspaceSummary(**summary(session, resolve_workspace(service, name)))
        for name in available_workspaces()
    ]


@router.get("/{name}", response_model=WorkspaceDetail)
def get_workspace(
    name: str,
    session: Session = Depends(get_session),
    service: TriageService = Depends(get_service),
) -> WorkspaceDetail:
    ws = resolve_workspace(service, name)
    return WorkspaceDetail(**summary(session, ws), config=ws.model_dump(mode="json"))


@router.post("/{name}/reindex", response_model=ReindexOut)
def reindex(name: str, service: TriageService = Depends(get_service)) -> ReindexOut:
    """Rebuild KB chunks and embeddings (incremental: only changed sections are re-embedded)."""
    resolve_workspace(service, name)
    stats = service.reindex(name)
    return ReindexOut(
        added=stats.added,
        updated=stats.updated,
        unchanged=stats.unchanged,
        removed=stats.removed,
        chunks=len(service.retriever(name).chunks),
    )

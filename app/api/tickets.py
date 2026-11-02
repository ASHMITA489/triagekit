"""Ticket routes: ingest (CSV, paste), list, detail, feedback, reprocess."""

from __future__ import annotations

import csv
import difflib
import io

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_service, get_session, get_worker, limit_paste, resolve_workspace
from app.api.schemas import (
    FeedbackIn,
    FeedbackOut,
    IngestOut,
    PredictionOut,
    Priority,
    Status,
    TicketDetail,
    TicketListItem,
    TicketListOut,
    TicketTextIn,
)
from app.core.processing import TicketIn, TriageService, Worker
from app.db.models import FeedbackRow, PredictionRow, TicketRow

router = APIRouter(prefix="/api/tickets", tags=["tickets"])

MAX_CSV_BYTES = 2_000_000
MAX_CSV_ROWS = 1000


def prediction_out(p: PredictionRow) -> PredictionOut:
    return PredictionOut(
        id=p.id,
        category=p.category,
        priority=p.priority,
        sentiment=p.sentiment,
        confidence=p.confidence,
        risk_flags=p.risk_flags_json or [],
        needs_escalation=p.needs_escalation,
        escalation_reasons=p.escalation_reasons_json or [],
        draft_reply=p.draft_reply,
        draft_skipped=p.draft_skipped,
        no_grounded_answer=p.no_grounded_answer,
        sources=p.sources_json or [],
        citation_ok=p.citation_ok,
        few_shot_ticket_ids=p.few_shot_ids_json or [],
        provider=p.provider,
        model=p.model,
        classify_prompt_version=p.classify_prompt_version,
        draft_prompt_version=p.draft_prompt_version,
        latency_ms=p.latency_ms,
        tokens_in=p.tokens_in,
        tokens_out=p.tokens_out,
        error=p.error,
        created_at=p.created_at,
    )


def current_prediction(session: Session, ticket_id: int) -> PredictionRow | None:
    return session.scalar(
        select(PredictionRow).where(
            PredictionRow.ticket_id == ticket_id, PredictionRow.is_current.is_(True)
        )
    )


def ticket_detail(session: Session, ticket: TicketRow) -> TicketDetail:
    pred = current_prediction(session, ticket.id)
    fb = pred.feedback[-1] if pred is not None and pred.feedback else None
    count = session.scalar(
        select(func.count()).select_from(PredictionRow).where(PredictionRow.ticket_id == ticket.id)
    )
    return TicketDetail(
        id=ticket.id,
        workspace=ticket.workspace_id,
        external_id=ticket.external_id,
        source=ticket.source,
        subject=ticket.subject,
        body=ticket.body_masked,
        status=ticket.status,
        error=ticket.error,
        pii_counts=ticket.pii_counts or {},
        created_at=ticket.created_at,
        prediction=prediction_out(pred) if pred is not None else None,
        prediction_count=count or 0,
        feedback=FeedbackOut.model_validate(fb) if fb is not None else None,
    )


def _ingest(
    service: TriageService, worker: Worker, workspace: str, items: list[TicketIn], source: str
) -> IngestOut:
    resolve_workspace(service, workspace)
    result = service.ingest(workspace, items, source)
    worker.submit(result.new_ids)
    return IngestOut(
        ticket_ids=result.ticket_ids, created=result.created, duplicates=result.duplicates
    )


@router.post("/ingest/csv", response_model=IngestOut)
async def ingest_csv(
    workspace: str = Form(...),
    file: UploadFile = File(...),
    service: TriageService = Depends(get_service),
    worker: Worker = Depends(get_worker),
) -> IngestOut:
    """CSV with a `body` column; optional `subject` and `external_id` (or `id`) columns."""
    raw = await file.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(413, f"CSV larger than {MAX_CSV_BYTES // 1_000_000} MB")
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as e:
        raise HTTPException(400, f"could not read CSV: {e}") from None
    if not reader.fieldnames or "body" not in reader.fieldnames:
        raise HTTPException(400, "CSV needs a 'body' column (optional: subject, external_id)")
    if len(rows) > MAX_CSV_ROWS:
        raise HTTPException(413, f"CSV has more than {MAX_CSV_ROWS} rows")
    items = [
        TicketIn(
            subject=r.get("subject") or "",
            body=r.get("body") or "",
            external_id=(r.get("external_id") or r.get("id") or "").strip() or None,
        )
        for r in rows
    ]
    return _ingest(service, worker, workspace, items, "csv")


@router.post("/ingest/text", response_model=IngestOut, dependencies=[Depends(limit_paste)])
def ingest_text(
    payload: TicketTextIn,
    service: TriageService = Depends(get_service),
    worker: Worker = Depends(get_worker),
) -> IngestOut:
    """Paste a single ticket. Rate-limited per client (PASTE_RATE_PER_MIN)."""
    return _ingest(
        service, worker, payload.workspace, [TicketIn(payload.subject, payload.body)], "paste"
    )


@router.get("", response_model=TicketListOut)
def list_tickets(
    workspace: str,
    category: str | None = None,
    priority: Priority | None = None,
    status: Status | None = None,
    escalated: bool | None = None,
    min_confidence: float | None = Query(default=None, ge=0, le=1),
    max_confidence: float | None = Query(default=None, ge=0, le=1),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> TicketListOut:
    q = (
        select(TicketRow, PredictionRow)
        .outerjoin(
            PredictionRow,
            (PredictionRow.ticket_id == TicketRow.id) & PredictionRow.is_current.is_(True),
        )
        .where(TicketRow.workspace_id == workspace)
    )
    if category is not None:
        q = q.where(PredictionRow.category == category)
    if priority is not None:
        q = q.where(PredictionRow.priority == priority)
    if status is not None:
        q = q.where(TicketRow.status == status)
    if escalated is not None:
        q = q.where(PredictionRow.needs_escalation.is_(escalated))
    if min_confidence is not None:
        q = q.where(PredictionRow.confidence >= min_confidence)
    if max_confidence is not None:
        q = q.where(PredictionRow.confidence <= max_confidence)

    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.execute(
        q.order_by(TicketRow.created_at.desc(), TicketRow.id.desc()).limit(limit).offset(offset)
    ).all()
    reviewed = set(
        session.scalars(
            select(PredictionRow.id)
            .join(FeedbackRow, FeedbackRow.prediction_id == PredictionRow.id)
            .where(PredictionRow.id.in_([p.id for _, p in rows if p is not None]))
        )
    )
    items = [
        TicketListItem(
            id=t.id,
            workspace=t.workspace_id,
            external_id=t.external_id,
            source=t.source,
            subject=t.subject,
            snippet=t.body_masked[:160],
            status=t.status,
            created_at=t.created_at,
            category=p.category if p else None,
            priority=p.priority if p else None,
            sentiment=p.sentiment if p else None,
            confidence=p.confidence if p else None,
            needs_escalation=p.needs_escalation if p else None,
            has_feedback=p is not None and p.id in reviewed,
        )
        for t, p in rows
    ]
    return TicketListOut(items=items, total=total)


@router.get("/{ticket_id}", response_model=TicketDetail)
def get_ticket(ticket_id: int, session: Session = Depends(get_session)) -> TicketDetail:
    ticket = session.get(TicketRow, ticket_id)
    if ticket is None:
        raise HTTPException(404, "ticket not found")
    return ticket_detail(session, ticket)


@router.post("/{ticket_id}/feedback", response_model=FeedbackOut)
def post_feedback(
    ticket_id: int,
    payload: FeedbackIn,
    session: Session = Depends(get_session),
    service: TriageService = Depends(get_service),
) -> FeedbackOut:
    ticket = session.get(TicketRow, ticket_id)
    if ticket is None:
        raise HTTPException(404, "ticket not found")
    pred = current_prediction(session, ticket_id)
    if pred is None:
        raise HTTPException(409, "ticket has no prediction yet")
    ws = resolve_workspace(service, ticket.workspace_id)
    if payload.corrected_category and payload.corrected_category not in ws.categories:
        raise HTTPException(422, f"unknown category '{payload.corrected_category}'")

    edit_distance = None
    if payload.edited_reply is not None and pred.draft_reply:
        ratio = difflib.SequenceMatcher(None, pred.draft_reply, payload.edited_reply).ratio()
        edit_distance = round(1 - ratio, 4)
    fb = FeedbackRow(
        prediction_id=pred.id,
        is_correct=payload.is_correct,
        corrected_category=None if payload.is_correct else payload.corrected_category,
        corrected_priority=None if payload.is_correct else payload.corrected_priority,
        edited_reply=payload.edited_reply,
        reply_used=payload.reply_used,
        edit_distance=edit_distance,
    )
    session.add(fb)
    session.commit()
    return FeedbackOut.model_validate(fb)


@router.post("/{ticket_id}/reprocess", response_model=TicketDetail)
def reprocess(
    ticket_id: int,
    session: Session = Depends(get_session),
    worker: Worker = Depends(get_worker),
) -> TicketDetail:
    """Queue the pipeline again; a new prediction is added and older ones are kept."""
    ticket = session.get(TicketRow, ticket_id)
    if ticket is None:
        raise HTTPException(404, "ticket not found")
    if ticket.status in ("new", "processing"):
        raise HTTPException(409, "ticket is already queued")
    ticket.status = "new"
    session.commit()
    worker.submit([ticket_id])
    session.expire_all()
    return ticket_detail(session, session.get(TicketRow, ticket_id))

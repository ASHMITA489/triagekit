"""Metrics: offline eval results (labeled test split) and live agreement from agent feedback.

The two are reported side by side and never mixed: offline accuracy comes from
eval/results/results.json, live agreement from feedback stored in the app.
"""

from __future__ import annotations

import json
from collections import Counter

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_service, get_session, get_worker, resolve_workspace
from app.api.schemas import LiveMetrics, MetricsOut
from app.core.processing import TriageService, Worker
from app.db.models import FeedbackRow, PredictionRow, TicketRow
from app.paths import EVAL_DIR

router = APIRouter(prefix="/api/metrics", tags=["metrics"])

RESULTS_PATH = EVAL_DIR / "results" / "results.json"


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 3) if den else None


def offline_results(workspace: str) -> dict:
    if not RESULTS_PATH.exists():
        return {}
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in results.items() if v.get("workspace") == workspace}


def live_metrics(session: Session, workspace: str, queue_pending: int) -> LiveMetrics:
    statuses = session.scalars(
        select(TicketRow.status).where(TicketRow.workspace_id == workspace)
    ).all()
    preds = session.scalars(
        select(PredictionRow)
        .join(TicketRow, TicketRow.id == PredictionRow.ticket_id)
        .where(TicketRow.workspace_id == workspace, PredictionRow.is_current.is_(True))
    ).all()
    # Latest feedback per prediction (current predictions only).
    latest: dict[int, FeedbackRow] = {}
    for fb in session.scalars(
        select(FeedbackRow)
        .where(FeedbackRow.prediction_id.in_([p.id for p in preds]))
        .order_by(FeedbackRow.id)
    ):
        latest[fb.prediction_id] = fb
    reviewed = [(p, latest[p.id]) for p in preds if p.id in latest]
    with_draft = [(p, f) for p, f in reviewed if p.draft_reply]
    edits = [f.edit_distance for _, f in reviewed if f.edit_distance is not None]
    drafted = [p for p in preds if p.no_grounded_answer is not None]

    return LiveMetrics(
        tickets=len(statuses),
        by_status=dict(Counter(statuses)),
        triaged=sum(s == "triaged" for s in statuses),
        escalation_rate=_rate(sum(p.needs_escalation for p in preds), len(preds)),
        escalation_reasons=dict(
            Counter(r["rule"] for p in preds for r in (p.escalation_reasons_json or []))
        ),
        no_grounded_answer_rate=_rate(sum(bool(p.no_grounded_answer) for p in drafted),
                                      len(drafted)),
        feedback_count=len(reviewed),
        agreement_rate=_rate(sum(f.is_correct for _, f in reviewed), len(reviewed)),
        category_agreement_rate=_rate(
            sum(f.is_correct or not f.corrected_category for _, f in reviewed), len(reviewed)
        ),
        priority_agreement_rate=_rate(
            sum(f.is_correct or not f.corrected_priority for _, f in reviewed), len(reviewed)
        ),
        reply_acceptance_rate=_rate(sum(f.reply_used for _, f in with_draft), len(with_draft)),
        mean_edit_distance=round(sum(edits) / len(edits), 3) if edits else None,
        tokens_per_ticket=(
            round(sum(p.tokens_in + p.tokens_out for p in preds) / len(preds), 1) if preds else None
        ),
        latency_ms_per_ticket=(
            round(sum(p.latency_ms for p in preds) / len(preds), 1) if preds else None
        ),
        providers=dict(Counter(p.provider for p in preds if p.provider)),
        queue_pending=queue_pending,
    )


@router.get("", response_model=MetricsOut)
def get_metrics(
    workspace: str,
    session: Session = Depends(get_session),
    service: TriageService = Depends(get_service),
    worker: Worker = Depends(get_worker),
) -> MetricsOut:
    resolve_workspace(service, workspace)
    return MetricsOut(
        workspace=workspace,
        offline=offline_results(workspace),
        live=live_metrics(session, workspace, worker.pending),
    )

"""Similar agent-labeled tickets, used as few-shot examples for the classifier.

A ticket counts as labeled once an agent left feedback on its prediction: either confirmed it
(is_correct) or corrected the category/priority. The latest feedback per ticket wins.
"""

from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.classifier import Example
from app.core.schemas import Classification
from app.db.models import FeedbackRow, PredictionRow, TicketRow


def top_k_similar(query: np.ndarray, matrix: np.ndarray, k: int) -> list[int]:
    """Indices of the k rows of an L2-normalized matrix most similar to a normalized query."""
    if k <= 0 or len(matrix) == 0:
        return []
    scores = matrix @ query
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


def labeled_example(pred: PredictionRow, fb: FeedbackRow) -> Classification | None:
    if not fb.is_correct and not (fb.corrected_category or fb.corrected_priority):
        return None  # marked wrong without saying what is right: not usable as a label
    category = fb.corrected_category or pred.category
    priority = fb.corrected_priority or pred.priority
    if not category or not priority or not pred.sentiment:
        return None
    return Classification(
        category=category,
        priority=priority,
        sentiment=pred.sentiment,
        confidence=1.0,
        risk_flags=pred.risk_flags_json or [],
    )


def similar_corrections(
    session: Session,
    workspace_id: str,
    query: np.ndarray,
    top_k: int,
    exclude_ticket_id: int | None = None,
) -> list[tuple[int, Example]]:
    """(ticket_id, Example) for the top_k most similar labeled tickets in the workspace."""
    if top_k <= 0:
        return []
    rows = session.execute(
        select(TicketRow, PredictionRow, FeedbackRow)
        .join(PredictionRow, PredictionRow.ticket_id == TicketRow.id)
        .join(FeedbackRow, FeedbackRow.prediction_id == PredictionRow.id)
        .where(TicketRow.workspace_id == workspace_id, TicketRow.embedding.is_not(None))
        .order_by(FeedbackRow.id)
    ).all()
    latest: dict[int, tuple[TicketRow, Example]] = {}
    for ticket, pred, fb in rows:  # ordered by feedback id: later feedback overwrites
        if ticket.id == exclude_ticket_id:
            continue
        label = labeled_example(pred, fb)
        if label is None:
            latest.pop(ticket.id, None)
            continue
        latest[ticket.id] = (ticket, Example(ticket.subject, ticket.body_masked, label))
    if not latest:
        return []
    ids = list(latest)
    matrix = np.vstack([np.frombuffer(latest[i][0].embedding, dtype=np.float32) for i in ids])
    return [(ids[i], latest[ids[i]][1]) for i in top_k_similar(query, matrix, top_k)]

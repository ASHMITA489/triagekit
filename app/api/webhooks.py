"""Inbound webhooks. The Zendesk receiver (with signature verification) arrives in Step 6."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_service, get_worker
from app.api.schemas import IngestOut, WebhookTicketIn
from app.api.tickets import _ingest
from app.core.processing import TicketIn, TriageService, Worker

router = APIRouter(prefix="/api/webhooks", tags=["webhooks"])


@router.post("/generic", response_model=IngestOut)
def generic_webhook(
    payload: WebhookTicketIn,
    service: TriageService = Depends(get_service),
    worker: Worker = Depends(get_worker),
) -> IngestOut:
    """Receive one ticket as JSON from any system; dedupes on external_id."""
    item = TicketIn(payload.subject, payload.body, payload.external_id)
    return _ingest(service, worker, payload.workspace, [item], "webhook")

"""Inbound webhooks: a generic JSON receiver and a signed Zendesk receiver."""

from __future__ import annotations

import json
import re

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_service, get_worker
from app.api.schemas import IngestOut, WebhookTicketIn
from app.api.tickets import _ingest
from app.core.processing import TicketIn, TriageService, Worker
from app.ingestion.zendesk_source import (
    EXTERNAL_PREFIX,
    SOURCE,
    ZendeskClient,
    ZendeskConfig,
    verify_signature,
)

router = APIRouter(prefix="/api/webhooks", tags=["webhooks"])

MAX_WEBHOOK_BYTES = 200_000


@router.post("/generic", response_model=IngestOut)
def generic_webhook(
    payload: WebhookTicketIn,
    service: TriageService = Depends(get_service),
    worker: Worker = Depends(get_worker),
) -> IngestOut:
    """Receive one ticket as JSON from any system; dedupes on external_id."""
    item = TicketIn(payload.subject, payload.body, payload.external_id)
    return _ingest(service, worker, payload.workspace, [item], "webhook")


class ZendeskWebhookIn(BaseModel):
    ticket_id: str = Field(pattern=r"^\d+$")
    subject: str = Field(default="", max_length=500)
    body: str = Field(default="", max_length=20_000)


def _parse_zendesk(raw: bytes) -> ZendeskWebhookIn:
    try:
        data = json.loads(raw)
        if isinstance(data.get("ticket_id"), int):
            data["ticket_id"] = str(data["ticket_id"])
        return ZendeskWebhookIn.model_validate(data)
    except (ValueError, AttributeError, ValidationError):
        # A placeholder with unescaped characters can break the JSON; keep the ticket id and
        # fetch the text through the API instead.
        m = re.search(rb'"ticket_id"\s*:\s*"?(\d+)', raw)
        if m is None:
            raise HTTPException(400, "payload needs a numeric ticket_id") from None
        return ZendeskWebhookIn(ticket_id=m.group(1).decode())


@router.post("/zendesk", response_model=IngestOut)
async def zendesk_webhook(
    request: Request,
    service: TriageService = Depends(get_service),
    worker: Worker = Depends(get_worker),
) -> IngestOut:
    """Zendesk trigger webhook (signed). Body: `{"ticket_id", "subject"?, "body"?}`; without
    subject/body the ticket is fetched through the API. The result is written back to Zendesk
    as an internal note once triaged."""
    cfg: ZendeskConfig = request.app.state.zendesk
    if not cfg.can_receive:
        raise HTTPException(503, "Zendesk webhook not configured (ZENDESK_WEBHOOK_SECRET)")
    raw = await request.body()
    if len(raw) > MAX_WEBHOOK_BYTES:
        raise HTTPException(413, "payload too large")
    if not verify_signature(
        cfg.webhook_secret,
        request.headers.get("x-zendesk-webhook-signature-timestamp", ""),
        raw,
        request.headers.get("x-zendesk-webhook-signature", ""),
    ):
        raise HTTPException(401, "invalid webhook signature")

    payload = _parse_zendesk(raw)
    subject, body = payload.subject, payload.body
    if not body.strip():
        if not cfg.can_write_back:
            raise HTTPException(422, "no ticket body and no Zendesk API credentials to fetch it")
        subject, body = await run_in_threadpool(
            ZendeskClient(cfg).get_ticket, payload.ticket_id
        )
    item = TicketIn(subject, body, f"{EXTERNAL_PREFIX}{payload.ticket_id}")
    return await run_in_threadpool(_ingest, service, worker, cfg.workspace, [item], SOURCE)

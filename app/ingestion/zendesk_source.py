"""Zendesk adapter: signed webhook in, internal note (and optional tags) back out.

Inbound: a Zendesk trigger ("Ticket is Created") calls a webhook pointing at
``POST /api/webhooks/zendesk`` with a JSON body such as::

    {"ticket_id": "{{ticket.id}}", "subject": "{{ticket.title}}",
     "body": "{{ticket.verbatim_description}}"}

The request is accepted only with a valid signature: base64(HMAC-SHA256(secret, timestamp +
raw body)), from the ``X-Zendesk-Webhook-Signature[-Timestamp]`` headers. If subject/body are
left out, the ticket is fetched through the API. Retried deliveries dedupe on the external id
``zendesk-<ticket id>``.

Outbound: once triaged, the result is written back as a ticket comment with
``public: false``, i.e. an **internal note** agents see and customers never do. TriageKit never
posts public replies. Tags (``triagekit_<category>``, ``triagekit_escalate``) are added through
the Tags API, which adds without replacing existing tags.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import re
import time
from dataclasses import dataclass

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import PredictionRow, TicketRow

log = logging.getLogger(__name__)

SOURCE = "zendesk"
EXTERNAL_PREFIX = "zendesk-"


@dataclass(frozen=True)
class ZendeskConfig:
    subdomain: str = ""
    email: str = ""
    api_token: str = ""
    webhook_secret: str = ""
    workspace: str = "vendor_zendesk"  # TriageKit workspace that receives Zendesk tickets
    add_tags: bool = True

    @classmethod
    def from_env(cls) -> ZendeskConfig:
        return cls(
            subdomain=os.getenv("ZENDESK_SUBDOMAIN", "").strip(),
            email=os.getenv("ZENDESK_EMAIL", "").strip(),
            api_token=os.getenv("ZENDESK_API_TOKEN", "").strip(),
            webhook_secret=os.getenv("ZENDESK_WEBHOOK_SECRET", "").strip(),
            workspace=os.getenv("ZENDESK_WORKSPACE", "vendor_zendesk").strip(),
            add_tags=os.getenv("ZENDESK_ADD_TAGS", "1").strip() not in ("0", "false", ""),
        )

    @property
    def can_receive(self) -> bool:
        return bool(self.webhook_secret)

    @property
    def can_write_back(self) -> bool:
        return bool(self.subdomain and self.email and self.api_token)


def verify_signature(secret: str, timestamp: str, body: bytes, signature: str) -> bool:
    if not (secret and timestamp and signature):
        return False
    digest = hmac.new(secret.encode(), timestamp.encode() + body, hashlib.sha256).digest()
    return hmac.compare_digest(base64.b64encode(digest).decode(), signature.strip())


class ZendeskClient:
    """Minimal Zendesk Support API client (API token auth). Retries only 429 (the request was
    not applied); a 5xx is not retried because adding a comment isn't idempotent."""

    def __init__(
        self, cfg: ZendeskConfig, http: httpx.Client | None = None, sleep=time.sleep
    ) -> None:
        self.base = f"https://{cfg.subdomain}.zendesk.com/api/v2"
        self.http = http or httpx.Client(timeout=30)
        self.auth = (f"{cfg.email}/token", cfg.api_token)
        self._sleep = sleep

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        for attempt in range(3):
            r = self.http.request(method, f"{self.base}{path}", auth=self.auth, **kwargs)
            if r.status_code != 429 or attempt == 2:
                r.raise_for_status()
                return r
            retry = r.headers.get("Retry-After", "")
            self._sleep(min(float(retry) if retry.isdigit() else 5.0, 60.0))
        raise AssertionError("unreachable")

    def get_ticket(self, ticket_id: str) -> tuple[str, str]:
        """(subject, description); the description is the first comment as plain text."""
        t = self._request("GET", f"/tickets/{ticket_id}.json").json()["ticket"]
        return t.get("subject") or "", t.get("description") or ""

    def add_internal_note(self, ticket_id: str, body: str) -> None:
        comment = {"body": body, "public": False}  # never a public reply
        self._request("PUT", f"/tickets/{ticket_id}.json", json={"ticket": {"comment": comment}})

    def add_tags(self, ticket_id: str, tags: list[str]) -> None:
        self._request("PUT", f"/tickets/{ticket_id}/tags.json", json={"tags": tags})


def tag_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def ticket_tags(p: PredictionRow) -> list[str]:
    tags = []
    if p.category:
        tags.append(f"triagekit_{tag_slug(p.category)}")
    if p.priority:
        tags.append(f"triagekit_priority_{p.priority}")
    if p.needs_escalation:
        tags.append("triagekit_escalate")
    return tags


def format_note(p: PredictionRow) -> str:
    """Plain-text internal note: classification, escalation reasons, draft, cited sources."""
    lines = ["TriageKit triage (automated, internal; nothing was sent to the requester)", ""]
    if p.category:
        conf = f"{p.confidence:.2f}" if p.confidence is not None else "n/a"
        lines.append(
            f"Category: {p.category} | Priority: {p.priority} | Sentiment: {p.sentiment} "
            f"| Confidence: {conf}"
        )
    else:
        lines.append(f"Classification failed: {p.error or 'unknown error'}")
    if p.needs_escalation:
        lines.append("ESCALATE to a human:")
        lines += [f"  - {r['rule']}: {r['detail']}" for r in p.escalation_reasons_json or []]
    else:
        lines.append("Escalation: not needed")
    lines.append("")

    if p.draft_skipped:
        lines.append("No reply drafted for this category.")
    elif p.draft_reply:
        lines += ["Suggested reply (review and edit before sending):", "", p.draft_reply.strip()]
    else:
        lines.append(
            "No grounded answer: the help center does not cover this question, "
            "so no reply was drafted."
        )

    used = [s for s in p.sources_json or [] if s.get("used")]
    if used:
        lines += ["", "Sources:"]
        for s in used:
            label = f"{s['title']} - {s['heading']}" if s.get("heading") else s["title"]
            lines.append(f"  - {label}: {s['source']}")
    if p.model:
        lines += ["", f"Model: {p.provider}/{p.model} ({p.tokens_in + p.tokens_out} tokens)"]
    return "\n".join(lines)


class ZendeskWriteback:
    """Triage listener: after a Zendesk ticket gets a prediction, write it back to Zendesk.

    Failures are logged and never affect the stored prediction."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        cfg: ZendeskConfig,
        client: ZendeskClient | None = None,
    ) -> None:
        self.sessions = sessions
        self.cfg = cfg
        self.client = client or ZendeskClient(cfg)

    def __call__(self, ticket_id: int) -> None:
        with self.sessions() as s:
            ticket = s.get(TicketRow, ticket_id)
            if ticket is None or ticket.source != SOURCE:
                return
            pred = s.scalar(
                select(PredictionRow).where(
                    PredictionRow.ticket_id == ticket_id, PredictionRow.is_current.is_(True)
                )
            )
            if pred is None:
                return
            zd_id = ticket.external_id.removeprefix(EXTERNAL_PREFIX)
            note, tags = format_note(pred), ticket_tags(pred)
        try:
            self.client.add_internal_note(zd_id, note)
            if self.cfg.add_tags and tags:
                self.client.add_tags(zd_id, tags)
            log.info("zendesk ticket %s: internal note written (tags: %s)", zd_id, tags)
        except httpx.HTTPError as e:
            log.error("zendesk write-back for ticket %s failed: %s", zd_id, e)

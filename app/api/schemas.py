"""Request/response models for the API. The frontend's TypeScript types are generated from
the OpenAPI schema these produce (`make gen-types`), never written by hand."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Priority = Literal["low", "medium", "high", "urgent"]
Sentiment = Literal["positive", "neutral", "negative", "angry"]
Status = Literal["new", "processing", "triaged", "failed"]


class TicketTextIn(BaseModel):
    workspace: str
    subject: str = Field(default="", max_length=500)
    body: str = Field(min_length=1, max_length=20_000)


class WebhookTicketIn(TicketTextIn):
    external_id: str | None = Field(default=None, max_length=200)


class IngestOut(BaseModel):
    ticket_ids: list[int]
    created: int
    duplicates: int


class EscalationReasonOut(BaseModel):
    rule: str
    detail: str


class SourceOut(BaseModel):
    chunk_id: str
    title: str
    heading: str
    text: str
    source: str
    used: bool


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    category: str | None
    priority: Priority | None
    sentiment: Sentiment | None
    confidence: float | None
    risk_flags: list[str]
    needs_escalation: bool
    escalation_reasons: list[EscalationReasonOut]
    draft_reply: str | None
    draft_skipped: bool
    no_grounded_answer: bool | None
    sources: list[SourceOut]
    citation_ok: bool | None
    few_shot_ticket_ids: list[int]
    provider: str | None
    model: str | None
    classify_prompt_version: str
    draft_prompt_version: str
    latency_ms: int
    tokens_in: int
    tokens_out: int
    error: str | None
    created_at: datetime


class FeedbackIn(BaseModel):
    is_correct: bool
    corrected_category: str | None = None
    corrected_priority: Priority | None = None
    edited_reply: str | None = Field(default=None, max_length=20_000)
    reply_used: bool = False


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prediction_id: int
    is_correct: bool
    corrected_category: str | None
    corrected_priority: str | None
    edited_reply: str | None
    reply_used: bool
    edit_distance: float | None
    created_at: datetime


class TicketListItem(BaseModel):
    id: int
    workspace: str
    external_id: str
    source: str
    subject: str
    snippet: str
    status: Status
    created_at: datetime
    category: str | None = None
    priority: Priority | None = None
    sentiment: Sentiment | None = None
    confidence: float | None = None
    needs_escalation: bool | None = None
    has_feedback: bool = False


class TicketListOut(BaseModel):
    items: list[TicketListItem]
    total: int


class TicketDetail(BaseModel):
    id: int
    workspace: str
    external_id: str
    source: str
    subject: str
    body: str
    status: Status
    error: str | None
    pii_counts: dict[str, int]
    created_at: datetime
    prediction: PredictionOut | None
    prediction_count: int
    feedback: FeedbackOut | None  # latest feedback on the current prediction


class KBStatus(BaseModel):
    chunks: int
    documents: int
    last_indexed_at: datetime | None


class WorkspaceSummary(BaseModel):
    name: str
    description: str
    product_name: str
    categories: list[str]
    kb: KBStatus
    tickets: int


class WorkspaceDetail(WorkspaceSummary):
    config: dict


class ReindexOut(BaseModel):
    added: int
    updated: int
    unchanged: int
    removed: int
    chunks: int


class LiveMetrics(BaseModel):
    tickets: int
    by_status: dict[str, int]
    triaged: int
    escalation_rate: float | None
    escalation_reasons: dict[str, int]
    no_grounded_answer_rate: float | None
    feedback_count: int
    agreement_rate: float | None  # share of reviewed predictions marked correct
    category_agreement_rate: float | None
    priority_agreement_rate: float | None
    reply_acceptance_rate: float | None  # drafts used (as-is or edited) among reviewed drafts
    mean_edit_distance: float | None
    tokens_per_ticket: float | None
    latency_ms_per_ticket: float | None
    providers: dict[str, int]
    queue_pending: int


class MetricsOut(BaseModel):
    workspace: str
    offline: dict  # results.json runs for this workspace's dataset (labeled test split)
    live: LiveMetrics  # agent feedback in the app; never mixed with offline numbers

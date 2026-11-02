"""SQLAlchemy models. Tables are created with create_all for the MVP.

workspace_id is the workspace name: workspace.yaml stays the source of truth, so there is no
workspaces table. Ticket text is stored PII-masked only.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class KBChunkRow(Base):
    __tablename__ = "kb_chunks"
    __table_args__ = (UniqueConstraint("workspace_id", "chunk_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(100), index=True)
    chunk_id: Mapped[str] = mapped_column(String(200))
    source_url: Mapped[str] = mapped_column(String(500))
    title: Mapped[str] = mapped_column(String(300))
    heading: Mapped[str] = mapped_column(String(300), default="")
    text: Mapped[str] = mapped_column(Text)
    chunk_index: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    embedding: Mapped[bytes] = mapped_column(LargeBinary)  # float32, L2-normalized
    embedding_model: Mapped[str] = mapped_column(String(200))
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class TicketRow(Base):
    __tablename__ = "tickets"
    __table_args__ = (UniqueConstraint("workspace_id", "external_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(100), index=True)
    external_id: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(50))  # csv | paste | webhook | zendesk
    subject: Mapped[str] = mapped_column(Text, default="")  # masked
    body_masked: Mapped[str] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(String(10), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="new", index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    pii_counts: Mapped[dict] = mapped_column(JSON, default=dict)
    # Embedding of the masked text, for similar-corrections search (few-shot examples).
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    predictions: Mapped[list[PredictionRow]] = relationship(
        back_populates="ticket", order_by="PredictionRow.id", cascade="all, delete-orphan"
    )


class PredictionRow(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True)
    category: Mapped[str | None] = mapped_column(String(100), nullable=True)
    priority: Mapped[str | None] = mapped_column(String(20), nullable=True)
    sentiment: Mapped[str | None] = mapped_column(String(20), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_flags_json: Mapped[list] = mapped_column(JSON, default=list)
    needs_escalation: Mapped[bool] = mapped_column(Boolean, default=False)
    escalation_reasons_json: Mapped[list] = mapped_column(JSON, default=list)
    draft_reply: Mapped[str | None] = mapped_column(Text, nullable=True)
    draft_skipped: Mapped[bool] = mapped_column(Boolean, default=False)
    no_grounded_answer: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # Snapshot of retrieved chunks (id, title, heading, text, source, used) so the UI shows
    # the exact snippets the draft saw, even after the KB changes.
    sources_json: Mapped[list] = mapped_column(JSON, default=list)
    retrieved_ids_json: Mapped[list] = mapped_column(JSON, default=list)
    citation_ok: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    few_shot_ids_json: Mapped[list] = mapped_column(JSON, default=list)
    provider: Mapped[str | None] = mapped_column(String(50), nullable=True)
    model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    classify_prompt_version: Mapped[str] = mapped_column(String(50))
    draft_prompt_version: Mapped[str] = mapped_column(String(50))
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    ticket: Mapped[TicketRow] = relationship(back_populates="predictions")
    feedback: Mapped[list[FeedbackRow]] = relationship(
        back_populates="prediction", order_by="FeedbackRow.id", cascade="all, delete-orphan"
    )


class FeedbackRow(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), index=True)
    is_correct: Mapped[bool] = mapped_column(Boolean)
    corrected_category: Mapped[str | None] = mapped_column(String(100), nullable=True)
    corrected_priority: Mapped[str | None] = mapped_column(String(20), nullable=True)
    edited_reply: Mapped[str | None] = mapped_column(Text, nullable=True)
    reply_used: Mapped[bool] = mapped_column(Boolean, default=False)
    edit_distance: Mapped[float | None] = mapped_column(Float, nullable=True)  # 0 = unchanged
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    prediction: Mapped[PredictionRow] = relationship(back_populates="feedback")

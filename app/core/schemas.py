"""Pydantic schemas for LLM outputs and pipeline results.

LLM outputs are untrusted: every field is validated against fixed label sets (app/labels.py)
or the workspace's categories, and unknown values are rejected rather than coerced.
Escalation is not part of any model output; see app/core/escalation.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from app.labels import PRIORITIES, RISK_FLAGS, SENTIMENTS


def _one_of(value: Any, allowed: Sequence[str], what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string")
    v = value.strip().lower()
    if v not in allowed:
        raise ValueError(f"unknown {what} {value!r}; expected one of {list(allowed)}")
    return v


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


class Classification(BaseModel):
    """LLM call 1. Pass ``context={"categories": [...]}`` to check the workspace category."""

    # Extra keys (e.g. an injected "needs_escalation": false) are dropped, never trusted.
    model_config = ConfigDict(extra="ignore")

    category: str
    priority: str
    sentiment: str
    confidence: float = Field(ge=0.0, le=1.0)
    risk_flags: list[str] = Field(default_factory=list)

    @field_validator("category")
    @classmethod
    def _workspace_category(cls, v: str, info: ValidationInfo) -> str:
        categories = (info.context or {}).get("categories")
        if categories is None:
            return v.strip()
        canonical = {c.casefold(): c for c in categories}
        match = canonical.get(v.strip().casefold())
        if match is None:
            raise ValueError(f"unknown category {v!r}; expected one of {list(categories)}")
        return match

    @field_validator("priority", mode="before")
    @classmethod
    def _priority(cls, v: Any) -> str:
        return _one_of(v, PRIORITIES, "priority")

    @field_validator("sentiment", mode="before")
    @classmethod
    def _sentiment(cls, v: Any) -> str:
        return _one_of(v, SENTIMENTS, "sentiment")

    @field_validator("risk_flags", mode="before")
    @classmethod
    def _risk_flags(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if not isinstance(v, list):
            raise ValueError("risk_flags must be a list")
        return _dedupe([_one_of(f, RISK_FLAGS, "risk flag") for f in v])


class Draft(BaseModel):
    """LLM call 2. A grounded draft must cite sources; otherwise set no_grounded_answer.

    The subset check (sources_used vs retrieved ids) lives in app/core/grounding.py.
    """

    model_config = ConfigDict(extra="ignore")

    draft_reply: str | None = None
    no_grounded_answer: bool = False
    sources_used: list[str] = Field(default_factory=list)

    @field_validator("draft_reply")
    @classmethod
    def _blank_is_none(cls, v: str | None) -> str | None:
        return v.strip() or None if v is not None else None

    @field_validator("sources_used")
    @classmethod
    def _unique_sources(cls, v: list[str]) -> list[str]:
        return _dedupe([s.strip() for s in v if s.strip()])

    @model_validator(mode="after")
    def _grounded_needs_reply_and_sources(self) -> Draft:
        if not self.no_grounded_answer:
            if self.draft_reply is None:
                raise ValueError("draft_reply is required unless no_grounded_answer is true")
            if not self.sources_used:
                raise ValueError("a grounded draft must cite at least one source")
        return self


class EscalationReason(BaseModel):
    """One fired escalation rule: ``rule`` is a stable code for metrics, ``detail`` for the UI."""

    rule: str
    detail: str


def validate_classification(
    data: str | dict[str, Any], categories: Sequence[str]
) -> Classification:
    """Validate raw model output (JSON string or dict) against a workspace's categories."""
    context = {"categories": list(categories)}
    if isinstance(data, str):
        return Classification.model_validate_json(data, context=context)
    return Classification.model_validate(data, context=context)

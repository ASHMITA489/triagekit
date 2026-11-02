"""LLM call 1: classify a (normalized, PII-masked) ticket.

Invalid output gets exactly one retry with the validation error fed back; after that the
ticket is marked failed for a human. Provider failures also end in a failed result, never
an exception, so a batch keeps going.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from string import Template

from app.core.schemas import Classification, validate_classification
from app.core.structured import StructuredResult, complete_structured
from app.llm.client import LLMClient, Message
from app.workspace import WorkspaceConfig

PROMPT_VERSION = "classify.v1"
PROMPT_PATH = Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.txt"

_TICKET_TAG = re.compile(r"<\s*/?\s*ticket\b[^>]*>", re.IGNORECASE)

ClassifyResult = StructuredResult[Classification]


@dataclass
class Example:
    """A previously corrected ticket, used as a few-shot example."""

    subject: str
    body: str
    classification: Classification


def system_prompt(ws: WorkspaceConfig) -> str:
    return Template(PROMPT_PATH.read_text(encoding="utf-8")).substitute(
        product=ws.product_name or "a software product",
        categories="\n".join(f"- {c}" for c in ws.categories),
        rubric="\n".join(f"- {p}: {desc}" for p, desc in ws.priority_rubric.items()),
    )


def ticket_message(subject: str, body: str) -> str:
    """Wrap ticket text in delimiters; strip any tags that could close the delimiter early."""
    subject, body = _TICKET_TAG.sub("", subject).strip(), _TICKET_TAG.sub("", body).strip()
    inner = f"Subject: {subject}\n\n{body}" if subject else body
    return f"<ticket>\n{inner}\n</ticket>"


def build_messages(
    ws: WorkspaceConfig, subject: str, body: str, examples: Sequence[Example] = ()
) -> list[Message]:
    messages: list[Message] = [{"role": "system", "content": system_prompt(ws)}]
    for ex in examples:
        messages.append({"role": "user", "content": ticket_message(ex.subject, ex.body)})
        messages.append({"role": "assistant", "content": ex.classification.model_dump_json()})
    messages.append({"role": "user", "content": ticket_message(subject, body)})
    return messages


def classify(
    client: LLMClient,
    ws: WorkspaceConfig,
    subject: str,
    body: str,
    examples: Sequence[Example] = (),
) -> ClassifyResult:
    return complete_structured(
        client,
        build_messages(ws, subject, body, examples),
        PROMPT_VERSION,
        lambda data: validate_classification(data, ws.categories),
    )

"""LLM call 2: draft a reply grounded only in retrieved KB chunks.

With no retrieved chunks there is nothing to ground on, so no call is made and the result
is a no-grounded-answer draft (which the escalation rules can act on).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from string import Template

from app.core.classifier import ticket_message
from app.core.retrieval import RetrievedChunk
from app.core.schemas import Classification, Draft
from app.core.structured import StructuredResult, complete_structured
from app.llm.client import LLMClient, Message
from app.workspace import WorkspaceConfig

PROMPT_VERSION = "draft.v2"
PROMPT_PATH = Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.txt"

_SOURCE_TAG = re.compile(r"<\s*/?\s*sources?\b[^>]*>", re.IGNORECASE)

DraftResult = StructuredResult[Draft]


def system_prompt(ws: WorkspaceConfig) -> str:
    return Template(PROMPT_PATH.read_text(encoding="utf-8")).substitute(
        product=ws.product_name or "a software product",
        style=ws.tone.style,
        sign_off=ws.tone.sign_off,
    )


def sources_block(chunks: Sequence[RetrievedChunk]) -> str:
    parts = []
    for r in chunks:
        c = r.chunk
        text = _SOURCE_TAG.sub("", c.text)
        parts.append(f'<source id="{c.chunk_id}" title="{c.label}">\n{text}\n</source>')
    return "<sources>\n" + "\n".join(parts) + "\n</sources>"


def build_messages(
    ws: WorkspaceConfig,
    subject: str,
    body: str,
    classification: Classification | None,
    chunks: Sequence[RetrievedChunk],
) -> list[Message]:
    context = (
        f"Triage: category {classification.category}, priority {classification.priority}, "
        f"sentiment {classification.sentiment}.\n\n"
        if classification
        else ""
    )
    user = f"{sources_block(chunks)}\n\n{context}{ticket_message(subject, body)}"
    return [{"role": "system", "content": system_prompt(ws)}, {"role": "user", "content": user}]


def draft(
    client: LLMClient,
    ws: WorkspaceConfig,
    subject: str,
    body: str,
    classification: Classification | None,
    chunks: Sequence[RetrievedChunk],
) -> DraftResult:
    if not chunks:
        return DraftResult(value=Draft(no_grounded_answer=True))
    return complete_structured(
        client,
        build_messages(ws, subject, body, classification, chunks),
        PROMPT_VERSION,
        Draft.model_validate,
        max_tokens=1500,
    )

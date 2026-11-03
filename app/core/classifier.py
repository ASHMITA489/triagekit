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

PROMPTS_DIR = Path(__file__).parent / "prompts"
PROMPT_PATH = PROMPTS_DIR / "classify.v1.txt"
# classify.v2 = the v1 prompt plus a note on how to use few-shot examples (agents' corrections
# copied their priority into topic-similar tickets). Without examples the prompt is exactly v1
# and is recorded as v1, so zero-shot results and cache entries stay valid.
PROMPT_VERSION = "classify.v2"
EXAMPLES_NOTES = {"classify.v1": "", "classify.v2": "classify.v2.examples.txt"}

_TICKET_TAG = re.compile(r"<\s*/?\s*ticket\b[^>]*>", re.IGNORECASE)

ClassifyResult = StructuredResult[Classification]


@dataclass
class Example:
    """A previously corrected ticket, used as a few-shot example."""

    subject: str
    body: str
    classification: Classification


def effective_version(prompt_version: str, has_examples: bool) -> str:
    return prompt_version if has_examples and EXAMPLES_NOTES[prompt_version] else "classify.v1"


def system_prompt(ws: WorkspaceConfig, prompt_version: str = "classify.v1") -> str:
    prompt = Template(PROMPT_PATH.read_text(encoding="utf-8")).substitute(
        product=ws.product_name or "a software product",
        categories="\n".join(f"- {c}" for c in ws.categories),
        rubric="\n".join(f"- {p}: {desc}" for p, desc in ws.priority_rubric.items()),
    )
    if note := EXAMPLES_NOTES[prompt_version]:
        prompt += "\n" + (PROMPTS_DIR / note).read_text(encoding="utf-8")
    return prompt


def ticket_message(subject: str, body: str) -> str:
    """Wrap ticket text in delimiters; strip any tags that could close the delimiter early."""
    subject, body = _TICKET_TAG.sub("", subject).strip(), _TICKET_TAG.sub("", body).strip()
    inner = f"Subject: {subject}\n\n{body}" if subject else body
    return f"<ticket>\n{inner}\n</ticket>"


def build_messages(
    ws: WorkspaceConfig,
    subject: str,
    body: str,
    examples: Sequence[Example] = (),
    prompt_version: str = PROMPT_VERSION,
) -> list[Message]:
    version = effective_version(prompt_version, bool(examples))
    messages: list[Message] = [{"role": "system", "content": system_prompt(ws, version)}]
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
    prompt_version: str = PROMPT_VERSION,
) -> ClassifyResult:
    return complete_structured(
        client,
        build_messages(ws, subject, body, examples, prompt_version),
        effective_version(prompt_version, bool(examples)),
        lambda data: validate_classification(data, ws.categories),
    )

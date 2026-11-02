"""Call the LLM for a JSON object, validate it, and retry once with the error fed back.

Shared by the classifier and the drafter. Never raises for model or provider problems:
the result carries the error so the pipeline can mark the ticket failed and move on.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import ValidationError

from app.llm.client import AllProvidersFailed, LLMClient, LLMResponse, Message

T = TypeVar("T")


@dataclass
class StructuredResult(Generic[T]):
    value: T | None
    responses: list[LLMResponse] = field(default_factory=list)
    error: str | None = None

    @property
    def tokens_in(self) -> int:
        return sum(r.tokens_in for r in self.responses)

    @property
    def tokens_out(self) -> int:
        return sum(r.tokens_out for r in self.responses)

    @property
    def latency_ms(self) -> int:
        return sum(r.latency_ms for r in self.responses)


def extract_json(text: str) -> Any:
    """Parse the first JSON object in a reply, tolerating code fences or stray prose."""
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object in reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def describe_error(err: Exception) -> str:
    if isinstance(err, ValidationError):
        return "; ".join(
            f"{'.'.join(str(x) for x in e['loc']) or 'output'}: {e['msg']}"
            for e in err.errors()[:3]
        )
    return str(err)


def complete_structured(
    client: LLMClient,
    messages: list[Message],
    prompt_version: str,
    validate: Callable[[Any], T],
    max_tokens: int = 1024,
) -> StructuredResult[T]:
    result: StructuredResult[T] = StructuredResult(value=None)
    for attempt in range(2):
        try:
            resp = client.complete(messages, prompt_version=prompt_version, max_tokens=max_tokens)
        except AllProvidersFailed as e:
            result.error = str(e)
            return result
        result.responses.append(resp)
        try:
            result.value = validate(extract_json(resp.text))
            result.error = None
            return result
        except (ValueError, ValidationError) as e:  # JSONDecodeError is a ValueError
            result.error = f"invalid output (attempt {attempt + 1}): {describe_error(e)}"
            messages = messages + [
                {"role": "assistant", "content": resp.text},
                {
                    "role": "user",
                    "content": f"Your reply was invalid: {describe_error(e)}. "
                    "Reply again with only the JSON object.",
                },
            ]
    return result

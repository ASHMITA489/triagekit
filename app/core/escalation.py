"""Deterministic escalation rules. Never a model output.

Rules read model signals (category confidence, sentiment, risk flags, grounding) and the
masked ticket text, and return every reason that fired so the UI can show them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from app.core.schemas import Classification, EscalationReason
from app.workspace import EscalationConfig


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    # Word start boundary, flexible whitespace, any suffix: "refund" also hits "refunded".
    words = [re.escape(w) for w in keyword.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(words), re.IGNORECASE)


def keyword_hits(text: str, keywords: Iterable[str]) -> list[str]:
    return [kw for kw in keywords if kw.strip() and _keyword_pattern(kw).search(text)]


def evaluate_escalation(
    cfg: EscalationConfig,
    text: str,
    classification: Classification | None,
    *,
    no_grounded_answer: bool | None = None,
    citation_ok: bool | None = None,
) -> list[EscalationReason]:
    """Return all fired rules; an empty list means no escalation.

    ``classification=None`` means the classify step failed. ``no_grounded_answer`` and
    ``citation_ok`` are None when no draft was attempted (e.g. Spam), so those rules skip.
    """
    reasons: list[EscalationReason] = []

    hits = keyword_hits(text, cfg.always_escalate_keywords)
    if hits:
        reasons.append(EscalationReason(rule="keyword", detail=f"Keywords: {', '.join(hits)}"))

    if classification is None:
        reasons.append(
            EscalationReason(rule="classification_failed", detail="Model output was invalid")
        )
    else:
        flags = [f for f in classification.risk_flags if f in cfg.escalate_on_risk_flags]
        if flags:
            reasons.append(
                EscalationReason(rule="risk_flag", detail=f"Risk flags: {', '.join(flags)}")
            )
        if classification.confidence < cfg.min_confidence:
            reasons.append(
                EscalationReason(
                    rule="low_confidence",
                    detail=(
                        f"Confidence {classification.confidence:.2f} "
                        f"below {cfg.min_confidence:.2f}"
                    ),
                )
            )
        if classification.sentiment in cfg.escalate_on_sentiment:
            reasons.append(
                EscalationReason(
                    rule="sentiment", detail=f"Sentiment: {classification.sentiment}"
                )
            )

    if cfg.escalate_if_no_grounding and no_grounded_answer:
        reasons.append(
            EscalationReason(rule="no_grounding", detail="No grounded answer in the knowledge base")
        )
    if cfg.escalate_on_citation_violation and citation_ok is False:
        reasons.append(
            EscalationReason(
                rule="citation_violation", detail="Draft cited sources that were not retrieved"
            )
        )
    return reasons

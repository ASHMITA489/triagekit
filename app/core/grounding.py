"""Citation check: a draft may only cite chunks that were actually retrieved for it."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from app.core.schemas import Draft


@dataclass
class CitationCheck:
    citation_ok: bool
    unknown_sources: list[str] = field(default_factory=list)


def check_citations(draft: Draft, retrieved_ids: Iterable[str]) -> CitationCheck:
    """sources_used must be a subset of retrieved ids. A no-answer draft cites nothing."""
    if draft.no_grounded_answer:
        return CitationCheck(citation_ok=True)
    allowed = set(retrieved_ids)
    unknown = [s for s in draft.sources_used if s not in allowed]
    return CitationCheck(citation_ok=not unknown, unknown_sources=unknown)

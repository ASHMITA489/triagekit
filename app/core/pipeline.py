"""Per-ticket flow (PROJECT_STRUCTURE.md §5), without storage.

normalize -> mask PII -> classify -> [skip draft for skip_draft_categories]
-> retrieve KB (hybrid) -> draft -> citation check -> escalation rules

Similar-corrections retrieval (few-shot) and persistence arrive with the API (Step 4).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from app.core import classifier, drafter
from app.core.escalation import evaluate_escalation
from app.core.grounding import CitationCheck, check_citations
from app.core.pii import mask_pii
from app.core.retrieval import HybridRetriever, RetrievedChunk, retrieval_query
from app.core.schemas import Classification, Draft, EscalationReason
from app.ingestion.normalize import normalize_text
from app.llm.client import LLMClient, LLMResponse
from app.workspace import WorkspaceConfig


@dataclass
class TriageResult:
    subject: str  # normalized + masked: the only ticket text that is stored
    body: str
    status: str  # "triaged" | "failed" (classification failed; needs a human)
    pii_counts: dict[str, int] = field(default_factory=dict)
    classification: Classification | None = None
    classify_error: str | None = None
    draft: Draft | None = None  # None when drafting was skipped or failed
    draft_skipped: bool = False
    draft_error: str | None = None
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    citation: CitationCheck | None = None
    escalation_reasons: list[EscalationReason] = field(default_factory=list)
    responses: list[LLMResponse] = field(default_factory=list)
    classify_prompt_version: str = "classify.v1"  # the prompt actually sent
    draft_prompt_version: str = drafter.PROMPT_VERSION

    @property
    def needs_escalation(self) -> bool:
        return bool(self.escalation_reasons)

    @property
    def retrieved_ids(self) -> list[str]:
        return [r.chunk.chunk_id for r in self.retrieved]

    @property
    def tokens_in(self) -> int:
        return sum(r.tokens_in for r in self.responses)

    @property
    def tokens_out(self) -> int:
        return sum(r.tokens_out for r in self.responses)

    @property
    def latency_ms(self) -> int:
        return sum(r.latency_ms for r in self.responses)


def process_ticket(
    ws: WorkspaceConfig,
    subject: str,
    body: str,
    client: LLMClient,
    retriever: HybridRetriever | None,
    examples: Sequence[classifier.Example] = (),
) -> TriageResult:
    """examples: similar agent-labeled tickets, used as few-shot turns for the classifier."""
    subj, text = mask_pii(normalize_text(subject)), mask_pii(normalize_text(body))
    pii = {k: subj.counts.get(k, 0) + text.counts.get(k, 0) for k in {*subj.counts, *text.counts}}
    result = TriageResult(subject=subj.text, body=text.text, status="triaged", pii_counts=pii)

    cls = classifier.classify(client, ws, result.subject, result.body, examples)
    result.classify_prompt_version = classifier.effective_version(
        classifier.PROMPT_VERSION, bool(examples)
    )
    result.responses += cls.responses
    result.classification, result.classify_error = cls.value, cls.error
    if cls.value is None:
        result.status = "failed"

    no_grounded_answer: bool | None = None
    if cls.value is None or cls.value.category in ws.skip_draft_categories:
        result.draft_skipped = True
    else:
        query = retrieval_query(cls.value.category, f"{result.subject}\n{result.body}".strip())
        result.retrieved = retriever.search(query, ws.kb.top_k) if retriever else []
        d = drafter.draft(client, ws, result.subject, result.body, cls.value, result.retrieved)
        result.responses += d.responses
        result.draft, result.draft_error = d.value, d.error
        if d.value is not None:
            result.citation = check_citations(d.value, result.retrieved_ids)
            no_grounded_answer = d.value.no_grounded_answer
        else:
            no_grounded_answer = True  # drafting failed: no usable grounded answer

    result.escalation_reasons = evaluate_escalation(
        ws.escalation,
        f"{result.subject}\n{result.body}",
        result.classification,
        no_grounded_answer=no_grounded_answer,
        citation_ok=result.citation.citation_ok if result.citation else None,
    )
    return result

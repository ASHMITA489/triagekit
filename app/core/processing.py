"""Ticket ingestion and background processing, backed by the database.

Ingest masks PII *before* anything is stored, dedupes on (workspace, external_id) and queues
new tickets. A single worker thread runs the pipeline under the LLM client's rate limiter and
writes a new prediction (older ones are kept, is_current=False). The UI polls ticket status.
"""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from app.core.corrections import similar_corrections
from app.core.pii import mask_pii
from app.core.pipeline import TriageResult, process_ticket
from app.core.retrieval import HybridRetriever, build_retriever
from app.db.models import PredictionRow, TicketRow
from app.embeddings.store import ReindexStats, TextEmbedder, normalize_rows
from app.ingestion.normalize import normalize_text
from app.llm.client import LLMClient, build_client
from app.workspace import WorkspaceConfig, load_workspace

log = logging.getLogger(__name__)


@dataclass
class TicketIn:
    subject: str
    body: str
    external_id: str | None = None


@dataclass
class IngestResult:
    ticket_ids: list[int]  # existing (duplicates) and new, in no particular order
    new_ids: list[int]  # only these need processing
    created: int
    duplicates: int


class TriageService:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        embedder: TextEmbedder,
        client_factory: Callable[[WorkspaceConfig], LLMClient] = build_client,
        workspace_loader: Callable[[str], WorkspaceConfig] = load_workspace,
    ) -> None:
        self.sessions = sessions
        self.embedder = embedder
        self._client_factory = client_factory
        self._load_workspace = workspace_loader
        self._workspaces: dict[str, WorkspaceConfig] = {}
        self._retrievers: dict[str, HybridRetriever] = {}
        self._clients: dict[str, LLMClient] = {}
        self._listeners: list[Callable[[int], None]] = []
        self._lock = threading.Lock()

    def add_listener(self, fn: Callable[[int], None]) -> None:
        """Called with the ticket id after each new prediction is stored (e.g. helpdesk
        write-back). Exceptions are logged, never propagated."""
        self._listeners.append(fn)

    # --- per-workspace resources (cached) ---

    def workspace(self, name: str) -> WorkspaceConfig:
        if name not in self._workspaces:
            self._workspaces[name] = self._load_workspace(name)
        return self._workspaces[name]

    def client(self, name: str) -> LLMClient:
        with self._lock:
            if name not in self._clients:
                self._clients[name] = self._client_factory(self.workspace(name))
            return self._clients[name]

    def retriever(self, name: str) -> HybridRetriever:
        with self._lock:
            if name not in self._retrievers:
                with self.sessions() as s:
                    self._retrievers[name], _ = build_retriever(
                        self.workspace(name), s, self.embedder
                    )
            return self._retrievers[name]

    def reindex(self, name: str) -> ReindexStats:
        ws = self._load_workspace(name)  # pick up workspace.yaml edits too
        with self._lock:
            self._workspaces[name] = ws
            with self.sessions() as s:
                self._retrievers[name], stats = build_retriever(ws, s, self.embedder)
        return stats

    # --- ingest ---

    def ingest(self, workspace: str, items: Iterable[TicketIn], source: str) -> IngestResult:
        self.workspace(workspace)  # fail early on an unknown workspace
        prepared = []
        for item in items:
            subj, body = mask_pii(normalize_text(item.subject)), mask_pii(normalize_text(item.body))
            if not body.text and not subj.text:
                continue
            counts = {
                k: subj.counts.get(k, 0) + body.counts.get(k, 0)
                for k in {*subj.counts, *body.counts}
            }
            ext_id = item.external_id or f"{source}-{uuid.uuid4().hex[:12]}"
            prepared.append((ext_id, subj, body, counts))

        ids: list[int] = []
        new_rows: list[TicketRow] = []
        duplicates = 0
        with self.sessions() as s:
            for ext_id, subj, body, counts in prepared:
                existing = s.scalar(
                    select(TicketRow).where(
                        TicketRow.workspace_id == workspace, TicketRow.external_id == ext_id
                    )
                )
                if existing is not None:
                    duplicates += 1
                    ids.append(existing.id)
                    continue
                row = TicketRow(
                    workspace_id=workspace,
                    external_id=ext_id,
                    source=source,
                    subject=subj.text,
                    body_masked=body.text,
                    pii_counts=counts,
                    status="new",
                )
                s.add(row)
                new_rows.append(row)
            if new_rows:
                vectors = normalize_rows(
                    self.embedder.embed([f"{r.subject}\n{r.body_masked}" for r in new_rows])
                )
                for row, vec in zip(new_rows, vectors, strict=True):
                    row.embedding = vec.astype(np.float32).tobytes()
            s.commit()
            new_ids = [r.id for r in new_rows]
        return IngestResult(
            ticket_ids=ids + new_ids, new_ids=new_ids, created=len(new_ids), duplicates=duplicates
        )

    # --- processing ---

    def process(self, ticket_id: int) -> None:
        """Run the pipeline for one ticket and store a new current prediction."""
        with self.sessions() as s:
            ticket = s.get(TicketRow, ticket_id)
            if ticket is None:
                return
            ticket.status, ticket.error = "processing", None
            s.commit()
            ws_name, subject, body = ticket.workspace_id, ticket.subject, ticket.body_masked
            vec = np.frombuffer(ticket.embedding, dtype=np.float32) if ticket.embedding else None

        try:
            ws = self.workspace(ws_name)
            few_shot = []
            if vec is not None:
                with self.sessions() as s:
                    few_shot = similar_corrections(
                        s, ws_name, vec, ws.corrections.top_k, exclude_ticket_id=ticket_id
                    )
            result = process_ticket(
                ws, subject, body, self.client(ws_name), self.retriever(ws_name),
                [ex for _, ex in few_shot],
            )
        except Exception as e:  # never leave a ticket stuck in "processing"
            log.exception("processing ticket %s failed", ticket_id)
            with self.sessions() as s:
                s.execute(
                    update(TicketRow)
                    .where(TicketRow.id == ticket_id)
                    .values(status="failed", error=f"{type(e).__name__}: {e}")
                )
                s.commit()
            return

        with self.sessions() as s:
            s.execute(
                update(PredictionRow)
                .where(PredictionRow.ticket_id == ticket_id)
                .values(is_current=False)
            )
            s.add(prediction_row(ticket_id, result, [tid for tid, _ in few_shot]))
            ticket = s.get(TicketRow, ticket_id)
            ticket.status = result.status
            ticket.error = result.classify_error if result.status == "failed" else None
            s.commit()

        for fn in self._listeners:
            try:
                fn(ticket_id)
            except Exception:
                log.exception("listener %r failed for ticket %s", fn, ticket_id)


def prediction_row(ticket_id: int, r: TriageResult, few_shot_ids: list[int]) -> PredictionRow:
    c = r.classification
    used = set(r.draft.sources_used) if r.draft else set()
    last = r.responses[-1] if r.responses else None
    return PredictionRow(
        ticket_id=ticket_id,
        is_current=True,
        category=c.category if c else None,
        priority=c.priority if c else None,
        sentiment=c.sentiment if c else None,
        confidence=c.confidence if c else None,
        risk_flags_json=c.risk_flags if c else [],
        needs_escalation=r.needs_escalation,
        escalation_reasons_json=[x.model_dump() for x in r.escalation_reasons],
        draft_reply=r.draft.draft_reply if r.draft else None,
        draft_skipped=r.draft_skipped,
        no_grounded_answer=r.draft.no_grounded_answer if r.draft else None,
        sources_json=[
            {
                "chunk_id": x.chunk.chunk_id,
                "title": x.chunk.title,
                "heading": x.chunk.heading,
                "text": x.chunk.text,
                "source": x.chunk.source,
                "used": x.chunk.chunk_id in used,
            }
            for x in r.retrieved
        ],
        retrieved_ids_json=r.retrieved_ids,
        citation_ok=r.citation.citation_ok if r.citation else None,
        few_shot_ids_json=few_shot_ids,
        provider=last.provider if last else None,
        model=last.model if last else None,
        classify_prompt_version=r.classify_prompt_version,
        draft_prompt_version=r.draft_prompt_version,
        latency_ms=r.latency_ms,
        tokens_in=r.tokens_in,
        tokens_out=r.tokens_out,
        error="; ".join(e for e in (r.classify_error, r.draft_error) if e) or None,
    )


class Worker:
    """One background thread draining a queue of ticket ids. sync=True processes inline."""

    def __init__(self, service: TriageService, sync: bool = False) -> None:
        self.service = service
        self.sync = sync
        self._queue: queue.Queue[int | None] = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.sync or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="triage-worker", daemon=True)
        self._thread.start()
        with self.service.sessions() as s:  # resume work interrupted by a restart
            pending = s.scalars(
                select(TicketRow.id).where(TicketRow.status.in_(("new", "processing")))
            ).all()
        for tid in pending:
            self._queue.put(tid)

    def stop(self) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=10)
            self._thread = None

    def submit(self, ticket_ids: Iterable[int]) -> None:
        for tid in ticket_ids:
            if self.sync:
                self.service.process(tid)
            else:
                self._queue.put(tid)

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def _run(self) -> None:
        while True:
            tid = self._queue.get()
            if tid is None:
                return
            self.service.process(tid)

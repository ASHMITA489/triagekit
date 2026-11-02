"""KB chunks and their vectors in SQLite. Brute-force cosine is plenty at KB scale.

Reindexing is incremental: a chunk is re-embedded only when its content hash or the
embedding model changes; chunks no longer in the KB are deleted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models import KBChunkRow
from app.ingestion.kb_loader import KBChunk


class TextEmbedder(Protocol):
    model_name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


@dataclass
class ReindexStats:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0


def normalize_rows(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1.0, norms)


def reindex(
    session: Session, workspace_id: str, chunks: list[KBChunk], embedder: TextEmbedder
) -> ReindexStats:
    stats = ReindexStats()
    existing = {
        r.chunk_id: r
        for r in session.scalars(select(KBChunkRow).where(KBChunkRow.workspace_id == workspace_id))
    }
    stale = [
        c
        for c in chunks
        if c.chunk_id not in existing
        or existing[c.chunk_id].content_hash != c.content_hash
        or existing[c.chunk_id].embedding_model != embedder.model_name
    ]
    vectors = normalize_rows(embedder.embed([c.search_text for c in stale])) if stale else []
    for chunk, vec in zip(stale, vectors, strict=True):
        row = existing.get(chunk.chunk_id)
        if row is None:
            row = KBChunkRow(workspace_id=workspace_id, chunk_id=chunk.chunk_id)
            session.add(row)
            stats.added += 1
        else:
            stats.updated += 1
        row.source_url = chunk.source
        row.title = chunk.title
        row.heading = chunk.heading
        row.text = chunk.text
        row.chunk_index = chunk.chunk_index
        row.content_hash = chunk.content_hash
        row.embedding = vec.astype(np.float32).tobytes()
        row.embedding_model = embedder.model_name
    stats.unchanged = len(chunks) - len(stale)

    gone = set(existing) - {c.chunk_id for c in chunks}
    if gone:
        session.execute(
            delete(KBChunkRow).where(
                KBChunkRow.workspace_id == workspace_id, KBChunkRow.chunk_id.in_(gone)
            )
        )
        stats.removed = len(gone)
    session.commit()
    return stats


def load_index(session: Session, workspace_id: str) -> tuple[list[KBChunk], np.ndarray]:
    """All chunks of a workspace (stable order) and their normalized embedding matrix."""
    rows = session.scalars(
        select(KBChunkRow)
        .where(KBChunkRow.workspace_id == workspace_id)
        .order_by(KBChunkRow.source_url, KBChunkRow.chunk_index)
    ).all()
    chunks = [
        KBChunk(r.chunk_id, r.source_url, r.title, r.heading, r.text, r.chunk_index) for r in rows
    ]
    if not rows:
        return chunks, np.zeros((0, 0), dtype=np.float32)
    return chunks, np.vstack([np.frombuffer(r.embedding, dtype=np.float32) for r in rows])

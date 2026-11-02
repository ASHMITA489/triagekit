"""Hybrid KB search: BM25 + embedding cosine, merged with reciprocal rank fusion (RRF).

RRF combines ranks rather than raw scores, so BM25's unbounded scores and cosine
similarities never need normalising against each other.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from app.embeddings.store import ReindexStats, TextEmbedder, load_index, normalize_rows, reindex
from app.ingestion.kb_loader import KBChunk, load_kb
from app.workspace import WorkspaceConfig

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from has have how i in is it its me my no "
    "not of on or our so that the their them then there this to us was we what when where "
    "which who why will with you your".split()
)
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class RetrievedChunk:
    chunk: KBChunk
    score: float
    bm25_rank: int | None  # 1-based; None if the chunk had no keyword overlap
    vector_rank: int


class HybridRetriever:
    def __init__(self, chunks: list[KBChunk], embeddings: np.ndarray, embedder: TextEmbedder):
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must align")
        self.chunks = chunks
        self.embeddings = normalize_rows(embeddings) if len(chunks) else embeddings
        self.embedder = embedder
        self._bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks]) if chunks else None

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not self.chunks or not query.strip():
            return []
        q = normalize_rows(self.embedder.embed([query]))[0]
        cosine = self.embeddings @ q
        vector_order = np.argsort(-cosine, kind="stable")
        vector_rank = {int(i): r + 1 for r, i in enumerate(vector_order)}

        bm25_scores = self._bm25.get_scores(tokenize(query))
        bm25_order = [int(i) for i in np.argsort(-bm25_scores, kind="stable") if bm25_scores[i] > 0]
        bm25_rank = {i: r + 1 for r, i in enumerate(bm25_order)}

        fused = {}
        for i in range(len(self.chunks)):
            fused[i] = 1.0 / (RRF_K + vector_rank[i])
            if i in bm25_rank:
                fused[i] += 1.0 / (RRF_K + bm25_rank[i])
        best = sorted(fused, key=lambda i: (-fused[i], i))[:top_k]
        return [
            RetrievedChunk(self.chunks[i], fused[i], bm25_rank.get(i), vector_rank[i]) for i in best
        ]


def retrieval_query(category: str | None, text: str) -> str:
    """The category is known before retrieval; including it pulls in category-level articles
    (e.g. "Feature request" -> the feedback section) that the ticket's topic words miss."""
    return f"{category}\n{text}" if category else text


def build_retriever(
    ws: WorkspaceConfig, session: Session, embedder: TextEmbedder, refresh: bool = True
) -> tuple[HybridRetriever, ReindexStats | None]:
    """Optionally reindex the workspace KB (incremental), then load it into a retriever."""
    stats = reindex(session, ws.name, load_kb(ws), embedder) if refresh else None
    chunks, embeddings = load_index(session, ws.name)
    return HybridRetriever(chunks, embeddings, embedder), stats

"""Load a workspace knowledge base and split it into citable chunks.

Markdown articles are split at ``##`` headings (one section per chunk, so citations point at a
specific section); sections longer than ``chunk_size`` words are split further at paragraph
breaks. Chunk ids are ``<file stem>#<index>``: stable across reindexing and readable in the UI.
Remote sources (help-center URLs) are read from the snapshot written by ``scripts.crawl_kb``
(see app/ingestion/web.py); their chunks carry the article URL as the source.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from app.ingestion.web import read_snapshot
from app.workspace import WorkspaceConfig

_H1 = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_H2 = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class KBChunk:
    chunk_id: str
    source: str  # relative file path or URL
    title: str
    heading: str
    text: str
    chunk_index: int

    @property
    def content_hash(self) -> str:
        blob = f"{self.title}\n{self.heading}\n{self.text}".encode()
        return hashlib.sha256(blob).hexdigest()

    @property
    def doc_id(self) -> str:
        return self.chunk_id.split("#", 1)[0]

    @property
    def label(self) -> str:
        return f"{self.title} — {self.heading}" if self.heading else self.title

    @property
    def search_text(self) -> str:
        """Text used for BM25 and embeddings: title and heading add context to short sections."""
        return f"{self.label}\n{self.text}"


def _split_long(text: str, max_words: int) -> list[str]:
    if len(text.split()) <= max_words:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        if current and len(" ".join(current + [para]).split()) > max_words:
            parts.append("\n\n".join(current))
            current = []
        current.append(para)
    if current:
        parts.append("\n\n".join(current))
    return parts


def chunk_markdown(doc_id: str, source: str, markdown: str, max_words: int) -> list[KBChunk]:
    m = _H1.search(markdown)
    title = m.group(1) if m else doc_id.replace("-", " ").capitalize()
    body = markdown[m.end() :] if m else markdown

    sections: list[tuple[str, str]] = []
    headings = list(_H2.finditer(body))
    intro = body[: headings[0].start()] if headings else body
    if intro.strip():
        sections.append(("", intro.strip()))
    for i, h in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        text = body[h.end() : end].strip()
        if text:
            sections.append((h.group(1), text))

    chunks: list[KBChunk] = []
    for heading, text in sections:
        for part in _split_long(text, max_words):
            chunks.append(
                KBChunk(
                    chunk_id=f"{doc_id}#{len(chunks)}",
                    source=source,
                    title=title,
                    heading=heading,
                    text=part,
                    chunk_index=len(chunks),
                )
            )
    return chunks


def load_markdown_dir(directory: Path, max_words: int, base: Path | None = None) -> list[KBChunk]:
    chunks: list[KBChunk] = []
    for path in sorted(directory.glob("*.md")):
        source = path.relative_to(base).as_posix() if base else path.name
        markdown = path.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(path.stem, source, markdown, max_words))
    return chunks


def load_snapshot(directory: Path, max_words: int) -> list[KBChunk]:
    chunks: list[KBChunk] = []
    for doc_id, url, markdown in read_snapshot(directory):
        chunks.extend(chunk_markdown(doc_id, url, markdown, max_words))
    return chunks


def load_kb(ws: WorkspaceConfig) -> list[KBChunk]:
    chunks: list[KBChunk] = []
    for directory in ws.kb_dir_sources:
        if not directory.is_dir():
            raise FileNotFoundError(f"KB directory not found: {directory}")
        chunks.extend(load_markdown_dir(directory, ws.kb.chunk_size, base=ws.root))
    for source in ws.kb.sources:
        if not source.is_remote:
            continue
        directory = ws.snapshot_dir(source)
        if not directory.is_dir() or not any(directory.glob("*.md")):
            raise FileNotFoundError(
                f"no crawled snapshot for {source.value}: "
                f"run `python -m scripts.crawl_kb --workspace {ws.name}`"
            )
        chunks.extend(load_snapshot(directory, ws.kb.chunk_size))
    ids = [c.chunk_id for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate KB chunk ids: article file names must be unique per workspace")
    return chunks

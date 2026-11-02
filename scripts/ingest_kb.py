"""Index a workspace knowledge base (incremental) and optionally try a search.

Examples:
    python -m scripts.ingest_kb --workspace demo_generic
    python -m scripts.ingest_kb --workspace demo_generic --query "how do I get invoices"
"""

from __future__ import annotations

import argparse

from app.core.retrieval import build_retriever
from app.db.session import get_engine, session_factory
from app.embeddings.embedder import Embedder
from app.workspace import load_workspace


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--query", help="run a test search after indexing")
    args = ap.parse_args(argv)

    ws = load_workspace(args.workspace)
    with session_factory(get_engine())() as session:
        embedder = Embedder(
            on_progress=lambda done, total: print(f"  embedded {done}/{total}", flush=True)
        )
        retriever, stats = build_retriever(ws, session, embedder)
    print(
        f"{ws.name}: {len(retriever.chunks)} chunks "
        f"(added {stats.added}, updated {stats.updated}, unchanged {stats.unchanged}, "
        f"removed {stats.removed})"
    )
    if args.query:
        for r in retriever.search(args.query, ws.kb.top_k):
            print(
                f"  {r.score:.4f}  bm25#{r.bm25_rank or '-':<3} vec#{r.vector_rank:<3} "
                f"{r.chunk.chunk_id:<32} {r.chunk.label}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

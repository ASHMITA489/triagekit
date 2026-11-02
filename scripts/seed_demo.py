"""Precomputed demo data, so the live demo never depends on free-tier quota or cold starts.

    python -m scripts.seed_demo export --workspace demo_generic   # local DB -> seed file
    python -m scripts.seed_demo load                              # seed files -> empty DB

`export` writes triaged tickets with their current predictions (masked text only, no agent
feedback) to workspaces/<ws>/seed/predictions.json, which is committed. `load` runs at
container start: for each workspace with a seed file and no tickets yet, it inserts them
(embedding the masked text for few-shot search) and indexes the KB.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.retrieval import build_retriever
from app.db.models import PredictionRow, TicketRow
from app.db.session import get_engine, session_factory
from app.embeddings.embedder import Embedder
from app.embeddings.store import TextEmbedder, normalize_rows
from app.paths import WORKSPACES_DIR
from app.workspace import load_workspace

TICKET_FIELDS = ("external_id", "source", "subject", "body_masked", "status", "pii_counts")
PREDICTION_FIELDS = (
    "category", "priority", "sentiment", "confidence", "risk_flags_json", "needs_escalation",
    "escalation_reasons_json", "draft_reply", "draft_skipped", "no_grounded_answer",
    "sources_json", "retrieved_ids_json", "citation_ok", "provider", "model",
    "classify_prompt_version", "draft_prompt_version", "latency_ms", "tokens_in", "tokens_out",
    "error",
)


def seed_path(workspace: str):
    return WORKSPACES_DIR / workspace / "seed" / "predictions.json"


def export(workspace: str, sessions: sessionmaker[Session] | None = None) -> int:
    sessions = sessions or session_factory(get_engine())
    with sessions() as s:
        rows = s.execute(
            select(TicketRow, PredictionRow)
            .join(PredictionRow, PredictionRow.ticket_id == TicketRow.id)
            .where(
                TicketRow.workspace_id == workspace,
                TicketRow.status == "triaged",
                PredictionRow.is_current.is_(True),
            )
            .order_by(TicketRow.external_id)
        ).all()
    records = [
        {
            "ticket": {f: getattr(t, f) for f in TICKET_FIELDS},
            "prediction": {f: getattr(p, f) for f in PREDICTION_FIELDS},
        }
        for t, p in rows
    ]
    out = seed_path(workspace)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"workspace": workspace, "exported_at": datetime.now().isoformat(timespec="seconds"),
         "tickets": records},
        indent=2, ensure_ascii=False,
    ) + "\n", encoding="utf-8")
    print(f"exported {len(records)} triaged tickets -> {out}")
    return 0


def load(
    sessions: sessionmaker[Session] | None = None, embedder: TextEmbedder | None = None
) -> int:
    sessions = sessions or session_factory(get_engine())
    embedder = embedder or Embedder()
    for path in sorted(WORKSPACES_DIR.glob("*/seed/predictions.json")):
        ws = load_workspace(path.parent.parent.name)
        with sessions() as s:
            build_retriever(ws, s, embedder)  # index the KB up front: no slow first request
            existing = s.scalar(
                select(func.count()).select_from(TicketRow).where(TicketRow.workspace_id == ws.name)
            )
            if existing:
                print(f"{ws.name}: {existing} tickets already present, seed skipped")
                continue
            records = json.loads(path.read_text(encoding="utf-8"))["tickets"]
            tickets = [TicketRow(workspace_id=ws.name, **r["ticket"]) for r in records]
            vectors = normalize_rows(
                embedder.embed([f"{t.subject}\n{t.body_masked}" for t in tickets])
            )
            for t, r, vec in zip(tickets, records, vectors, strict=True):
                t.embedding = vec.astype(np.float32).tobytes()
                t.predictions.append(PredictionRow(is_current=True, **r["prediction"]))
                s.add(t)
            s.commit()
            print(f"{ws.name}: seeded {len(tickets)} tickets with precomputed predictions")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="local DB -> workspaces/<ws>/seed/predictions.json")
    ex.add_argument("--workspace", required=True)
    sub.add_parser("load", help="seed files -> DB (only workspaces with no tickets)")
    args = ap.parse_args(argv)
    return export(args.workspace) if args.cmd == "export" else load()


if __name__ == "__main__":
    raise SystemExit(main())

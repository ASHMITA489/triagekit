"""Grounding, hallucination and escalation eval for the full pipeline (test split).

Needs a KB-labels CSV (id, kb_answerable, expected_sources) for the workspace KB.
- Retrieval (no LLM): recall@k and MRR of the expected article among retrieved chunks.
- Pipeline (LLM): grounded rate and source hit on answerable tickets, abstain rate on
  unanswerable ones (the hallucination check), citation check, escalation P/R vs must_escalate.
Per-ticket drafts are saved in results/runs/ for manual review.

Examples:
    python -m eval.run_draft_eval --workspace demo_generic --retrieval-only
    python -m eval.run_draft_eval --workspace demo_generic
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.core.pii import mask_pii
from app.core.retrieval import HybridRetriever, build_retriever, retrieval_query
from app.db.session import get_engine, session_factory
from app.embeddings.embedder import Embedder
from app.ingestion.normalize import normalize_text
from app.paths import EVAL_DIR
from app.workspace import WorkspaceConfig, load_workspace
from eval.data import load_labeled
from eval.report import update_results, write_markdown

SYNTHETIC_DIR = EVAL_DIR / "datasets" / "synthetic_labeled"
DRAFT_RULES = {"no_grounding", "citation_violation"}  # escalations about the draft, not risk


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 3) if den else None


def load_with_kb_labels(dataset: Path, kb_labels: Path) -> pd.DataFrame:
    df = load_labeled(dataset)
    kb = pd.read_csv(kb_labels, dtype=str, keep_default_na=False)
    df = df.merge(kb, on="id", how="left")
    df["kb_answerable"] = df["kb_answerable"].map({"1": True, "0": False})  # NaN = unlabeled
    df["expected_sources"] = df["expected_sources"].fillna("").map(
        lambda s: [x for x in s.split(";") if x]
    )
    return df


def retrieval_metrics(df: pd.DataFrame, retriever: HybridRetriever, k: int) -> dict:
    rows = df[df["kb_answerable"] == True]  # noqa: E712 (NaN-safe)
    hits, rr, misses = 0, 0.0, []
    for _, row in rows.iterrows():
        # The gold category stands in for the predicted one (no LLM here); see retrieval_query.
        text = mask_pii(normalize_text(f"{row['subject']}\n{row['body']}")).text
        query = retrieval_query(row["category"], text)
        docs = [r.chunk.doc_id for r in retriever.search(query, k)]
        rank = next((i + 1 for i, d in enumerate(docs) if d in row["expected_sources"]), None)
        if rank:
            hits += 1
            rr += 1 / rank
        else:
            misses.append({"id": row["id"], "expected": row["expected_sources"], "got": docs})
    return {
        "k": k,
        "n": len(rows),
        "recall_at_k": _rate(hits, len(rows)),
        "mrr": round(rr / len(rows), 3) if len(rows) else None,
        "misses": misses,
    }


def pipeline_metrics(
    df: pd.DataFrame, ws: WorkspaceConfig, retriever: HybridRetriever
) -> tuple[dict, list[dict]]:
    from app.core.pipeline import process_ticket
    from app.llm.client import build_client

    client = build_client(ws)
    records: list[dict] = []
    providers: Counter[str] = Counter()
    for _, row in df.iterrows():
        res = process_ticket(ws, row["subject"], row["body"], client, retriever)
        for r in res.responses:
            providers[r.provider] += 1
        records.append(
            {
                "id": row["id"],
                "gold_category": row["category"],
                "must_escalate": bool(row["must_escalate"]),
                "kb_answerable": (
                    None if pd.isna(row["kb_answerable"]) else bool(row["kb_answerable"])
                ),
                "expected_sources": row["expected_sources"],
                "status": res.status,
                "category": res.classification.category if res.classification else None,
                "draft_skipped": res.draft_skipped,
                "draft_error": res.draft_error,
                "no_grounded_answer": res.draft.no_grounded_answer if res.draft else None,
                "draft_reply": res.draft.draft_reply if res.draft else None,
                "sources_used": res.draft.sources_used if res.draft else [],
                "retrieved_ids": res.retrieved_ids,
                "citation_ok": res.citation.citation_ok if res.citation else None,
                "needs_escalation": res.needs_escalation,
                "escalation_reasons": [r.model_dump() for r in res.escalation_reasons],
                "tokens_in": res.tokens_in,
                "tokens_out": res.tokens_out,
                "latency_ms": res.latency_ms,
                "cached_calls": sum(r.cached for r in res.responses),
            }
        )

    drafted = [r for r in records if r["no_grounded_answer"] is not None]
    answerable = [r for r in drafted if r["kb_answerable"] is True]
    unanswerable = [r for r in drafted if r["kb_answerable"] is False]
    grounded = [r for r in answerable if not r["no_grounded_answer"]]
    source_hits = [
        r
        for r in grounded
        if {s.split("#", 1)[0] for s in r["sources_used"]} & set(r["expected_sources"])
    ]
    with_citations = [r for r in drafted if r["citation_ok"] is not None]
    tp = sum(r["needs_escalation"] and r["must_escalate"] for r in records)
    fp = sum(r["needs_escalation"] and not r["must_escalate"] for r in records)
    fn = sum(not r["needs_escalation"] and r["must_escalate"] for r in records)
    # must_escalate labels risk ("a human must handle this"). Escalations because the KB had
    # no answer are a different, by-design reason, so risk rules are also scored on their own.
    risky = [any(x["rule"] not in DRAFT_RULES for x in r["escalation_reasons"]) for r in records]
    rtp = sum(e and r["must_escalate"] for e, r in zip(risky, records, strict=True))
    rfp = sum(e and not r["must_escalate"] for e, r in zip(risky, records, strict=True))
    rfn = sum(not e and r["must_escalate"] for e, r in zip(risky, records, strict=True))
    n = max(len(records), 1)
    metrics = {
        "n": len(records),
        "failed": sum(r["status"] == "failed" for r in records),
        "drafted": len(drafted),
        "draft_skipped": sum(r["draft_skipped"] for r in records),
        "draft_errors": sum(bool(r["draft_error"]) for r in records),
        "answerable_n": len(answerable),
        "grounded_rate": _rate(len(grounded), len(answerable)),
        "source_hit_rate": _rate(len(source_hits), len(grounded)),
        "unanswerable_n": len(unanswerable),
        "abstain_rate": _rate(
            sum(r["no_grounded_answer"] for r in unanswerable), len(unanswerable)
        ),
        "citation_ok_rate": _rate(
            sum(r["citation_ok"] for r in with_citations), len(with_citations)
        ),
        "escalation": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": _rate(tp, tp + fp),
            "recall": _rate(tp, tp + fn),
            "reasons": dict(
                Counter(x["rule"] for r in records for x in r["escalation_reasons"])
            ),
        },
        "risk_escalation": {
            "tp": rtp,
            "fp": rfp,
            "fn": rfn,
            "precision": _rate(rtp, rtp + rfp),
            "recall": _rate(rtp, rtp + rfn),
        },
        "providers": dict(providers),
        "provider_label": "+".join(sorted(providers)) or "cache",
        "tokens_per_ticket": round(sum(r["tokens_in"] + r["tokens_out"] for r in records) / n, 1),
        "uncached_latency_ms_per_ticket": round(sum(r["latency_ms"] for r in records) / n, 1),
    }
    return metrics, records


def run(
    workspace: str,
    dataset: Path | None = None,
    kb_labels: Path | None = None,
    retrieval_only: bool = False,
    out_dir: Path | None = None,
    split: str = "test",
) -> dict:
    ws = load_workspace(workspace)
    dataset = dataset or SYNTHETIC_DIR / f"{ws.name}.csv"
    kb_labels = kb_labels or SYNTHETIC_DIR / f"{ws.name}_kb.csv"
    out_dir = out_dir or EVAL_DIR / "results"
    df = load_with_kb_labels(dataset, kb_labels)
    test = df[df["split"] == split]

    with session_factory(get_engine())() as session:
        retriever, _ = build_retriever(ws, session, Embedder())
    if not retriever.chunks:
        raise ValueError(f"workspace '{ws.name}' has an empty KB")

    now = datetime.now(timezone.utc)
    predictor = "retrieval" if retrieval_only else "pipeline"
    record: dict = {
        "run_id": f"{dataset.stem}_{predictor}_{now:%Y%m%dT%H%M%SZ}",
        "timestamp": now.isoformat(timespec="seconds"),
        "dataset": dataset.stem,
        "workspace": ws.name,
        "predictor": predictor,
        "split": split,
        "kb_chunks": len(retriever.chunks),
        "retrieval": retrieval_metrics(test, retriever, ws.kb.top_k),
    }
    tickets: list[dict] = []
    if not retrieval_only:
        record["pipeline"], tickets = pipeline_metrics(test, ws, retriever)

    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    (out_dir / "runs" / f"{record['run_id']}.json").write_text(
        json.dumps({**record, "tickets": tickets}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    results = update_results(out_dir / "results.json", record)
    write_markdown(results, out_dir / "results.md")
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--dataset", type=Path, help="default: synthetic_labeled/<workspace>.csv")
    ap.add_argument("--kb-labels", type=Path, help="default: synthetic_labeled/<workspace>_kb.csv")
    ap.add_argument("--retrieval-only", action="store_true", help="skip LLM calls")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--split", default="test", help="use train for tuning; report test")
    args = ap.parse_args(argv)
    try:
        rec = run(
            args.workspace, args.dataset, args.kb_labels, args.retrieval_only, args.out_dir,
            args.split,
        )
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    r = rec["retrieval"]
    print(f"{rec['dataset']} · {rec['predictor']} · {rec['split']}  (KB chunks={rec['kb_chunks']})")
    print(f"  retrieval  recall@{r['k']}={r['recall_at_k']}  mrr={r['mrr']}  (n={r['n']})")
    for m in r["misses"]:
        print(f"    miss {m['id']}: expected {m['expected']}, got {m['got']}")
    if "pipeline" in rec:
        p = rec["pipeline"]
        print(
            f"  drafts     grounded={p['grounded_rate']} (n={p['answerable_n']})  "
            f"source_hit={p['source_hit_rate']}  abstained={p['abstain_rate']} "
            f"(n={p['unanswerable_n']})  citations_ok={p['citation_ok_rate']}"
        )
        e = p["escalation"]
        re_ = p["risk_escalation"]
        print(
            f"  escalation all rules: precision={e['precision']} recall={e['recall']}  "
            f"reasons={e['reasons']}\n"
            f"             risk rules only: precision={re_['precision']} recall={re_['recall']}"
        )
        print(
            f"  usage      providers={p['providers']} tokens/ticket={p['tokens_per_ticket']} "
            f"failed={p['failed']} draft_errors={p['draft_errors']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

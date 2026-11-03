"""LLM-as-judge: is every claim in a grounded draft supported by the sources it cites?

The citation check only proves that cited ids were retrieved. This eval asks a judge from a
different model family than the drafter (default: qwen/qwen3.8-27b on Groq; the drafter is
gpt-oss) to list each factual claim in a draft and label it supported / unsupported /
contradicted against the cited chunks only. It reads drafts from a saved pipeline run
(eval/run_draft_eval.py), so no drafting calls are made.

The judge itself is checked two ways:
- Planted errors (--planted CSV: id, kind, sentence): a false sentence is inserted into a
  draft; it counts as detected when the judge flags the matching claim.
- Spot-check: flagged claims are written to <run_id>_spotcheck.csv. Fill the `agree` column
  (1 = the judge is right, 0 = false alarm) and pass the file back with --spot-check.

Tune on train drafts (with --out-dir elsewhere); judge the test run once for the reported number.
Set LLM_MAX_RETRIES=5 first: the judge's free tier allows 8K tokens/min, about 5 drafts.

Examples:
    python -m eval.run_judge_eval --workspace demo_generic --run <scratch>/runs/<train run>.json \\
        --planted eval/datasets/synthetic_labeled/demo_generic_planted_train.csv --out-dir <scratch>
    python -m eval.run_judge_eval --workspace demo_generic \\
        --planted eval/datasets/synthetic_labeled/demo_generic_planted_test.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from app.config import ProviderConfig
from app.core.pii import mask_pii
from app.core.structured import complete_structured
from app.ingestion.kb_loader import KBChunk, load_kb
from app.ingestion.normalize import normalize_text
from app.llm.cache import ResponseCache
from app.llm.client import LLM_CACHE_PATH, LLMClient, Message
from app.paths import EVAL_DIR
from app.workspace import load_workspace
from eval.data import load_labeled
from eval.report import update_results, write_markdown

PROMPT_VERSION = "judge.v1"
PROMPT_PATH = EVAL_DIR / "prompts" / f"{PROMPT_VERSION}.txt"
SYNTHETIC_DIR = EVAL_DIR / "datasets" / "synthetic_labeled"
FLAGGED = {"unsupported", "contradicted"}
MATCH_THRESHOLD = 0.5  # share of the planted sentence's words found in a judged claim


class JudgedClaim(BaseModel):
    claim: str
    verdict: Literal["supported", "unsupported", "contradicted"]
    source_id: str | None = None
    evidence: str | None = None


class Judgement(BaseModel):
    claims: list[JudgedClaim]


def judge_client() -> LLMClient:
    provider = ProviderConfig(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        model=os.getenv("JUDGE_MODEL", "qwen/qwen3.8-27b"),
        api_key_env="GROQ_API_KEY",
        reasoning_effort="none",  # thinking off: same verdicts in tests, a fraction of the tokens
    )
    return LLMClient([provider], cache=ResponseCache(LLM_CACHE_PATH))


def judge_messages(ticket: str, sources: list[KBChunk], draft: str) -> list[Message]:
    src = "\n\n".join(f"[{c.chunk_id}] {c.title} - {c.heading}\n{c.text}" for c in sources)
    user = (
        f"<ticket>\n{ticket}\n</ticket>\n\n<sources>\n{src}\n</sources>\n\n"
        f"<reply>\n{draft}\n</reply>"
    )
    return [
        {"role": "system", "content": PROMPT_PATH.read_text(encoding="utf-8")},
        {"role": "user", "content": user},
    ]


def insert_sentence(draft: str, sentence: str) -> str:
    """Add a sentence as its own paragraph before the sign-off (the last paragraph)."""
    paras = draft.strip().split("\n\n")
    at = len(paras) - 1 if len(paras) > 1 else len(paras)
    return "\n\n".join(paras[:at] + [sentence] + paras[at:])


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9%$]+", text.lower()))


def match_claim(sentence: str, claims: list[JudgedClaim]) -> JudgedClaim | None:
    """The judged claim that covers most of the planted sentence, if it covers enough."""
    target = _words(sentence)
    best, best_score = None, 0.0
    for c in claims:
        score = len(target & _words(c.claim)) / max(len(target), 1)
        if score > best_score:
            best, best_score = c, score
    return best if best_score >= MATCH_THRESHOLD else None


def summarize(judged: list[dict]) -> dict:
    claims = [c for j in judged for c in j["claims"]]
    verdicts = Counter(c["verdict"] for c in claims)
    ok = [j for j in judged if j["claims"] is not None and not j["error"]]
    return {
        "drafts": len(judged),
        "judge_errors": sum(bool(j["error"]) for j in judged),
        "faithful_rate": (
            round(sum(not any(c["verdict"] in FLAGGED for c in j["claims"]) for j in ok) / len(ok),
                  3) if ok else None
        ),
        "claims": len(claims),
        "supported_rate": round(verdicts["supported"] / len(claims), 3) if claims else None,
        "unsupported": verdicts["unsupported"],
        "contradicted": verdicts["contradicted"],
    }


def run(
    workspace: str,
    run_path: Path | None = None,
    planted: Path | None = None,
    spot_check: Path | None = None,
    out_dir: Path | None = None,
    dataset: Path | None = None,
) -> dict:
    ws = load_workspace(workspace)
    dataset = dataset or SYNTHETIC_DIR / f"{ws.name}.csv"
    runs = (EVAL_DIR / "results" / "runs").glob(f"{dataset.stem}_pipeline_*.json")
    run_path = run_path or max(runs)  # names end in a UTC timestamp: max = latest
    pipeline_run = json.loads(run_path.read_text(encoding="utf-8"))
    split = pipeline_run.get("split", "test")
    if split != "test" and out_dir is None:
        raise ValueError(f"judging a {split} run needs --out-dir (keep tuning out of eval/results)")
    out_dir = out_dir or EVAL_DIR / "results"

    texts = load_labeled(dataset).set_index("id")["text"]
    chunks = {c.chunk_id: c for c in load_kb(ws)}
    client = judge_client()
    usage = Counter()

    def judge(ticket_id: str, draft: str, cited: list[str]) -> dict:
        ticket = mask_pii(normalize_text(texts[ticket_id])).text
        sources = [chunks[c] for c in cited if c in chunks]
        res = complete_structured(
            client, judge_messages(ticket, sources, draft), PROMPT_VERSION,
            Judgement.model_validate, max_tokens=2048,
        )
        usage["calls"] += len(res.responses)
        usage["cached_calls"] += sum(r.cached for r in res.responses)
        usage["tokens"] += res.tokens_in + res.tokens_out
        claims = [c.model_dump() for c in res.value.claims] if res.value else []
        return {"id": ticket_id, "sources": cited, "draft": draft, "claims": claims,
                "error": res.error}

    drafts = [
        t for t in pipeline_run["tickets"] if t["draft_reply"] and not t["no_grounded_answer"]
    ]
    judged = [judge(t["id"], t["draft_reply"], t["sources_used"]) for t in drafts]

    now = datetime.now(timezone.utc)
    record: dict = {
        "run_id": f"{dataset.stem}_judge_{split}_{now:%Y%m%dT%H%M%SZ}",
        "timestamp": now.isoformat(timespec="seconds"),
        "dataset": dataset.stem,
        "workspace": ws.name,
        "predictor": "judge",
        "split": split,
        "judged_run": run_path.name,
        "judge_model": client.providers[0].model,
        "prompt_version": PROMPT_VERSION,
        "judge": summarize(judged),
    }

    planted_rows: list[dict] = []
    if planted:
        by_id = {t["id"]: t for t in drafts}
        for p in pd.read_csv(planted, dtype=str).to_dict("records"):
            if p["id"] not in by_id:
                raise ValueError(f"planted id {p['id']} has no grounded draft in {run_path.name}")
            t = by_id[p["id"]]
            j = judge(p["id"], insert_sentence(t["draft_reply"], p["sentence"]), t["sources_used"])
            hit = match_claim(p["sentence"], [JudgedClaim(**c) for c in j["claims"]])
            planted_rows.append({**p, "matched_claim": hit.claim if hit else None,
                                 "verdict": hit.verdict if hit else None,
                                 "detected": bool(hit and hit.verdict in FLAGGED),
                                 "judge_error": j["error"]})
        record["planted"] = {
            "n": len(planted_rows),
            "detected": sum(r["detected"] for r in planted_rows),
            "detection_rate": round(
                sum(r["detected"] for r in planted_rows) / len(planted_rows), 3
            ) if planted_rows else None,
            "missed_entirely": sum(r["matched_claim"] is None for r in planted_rows),
            "by_kind": {
                k: f"{sum(r['detected'] for r in planted_rows if r['kind'] == k)}"
                   f"/{sum(r['kind'] == k for r in planted_rows)}"
                for k in sorted({r["kind"] for r in planted_rows})
            },
        }

    if spot_check:
        rows = list(csv.DictReader(spot_check.open(encoding="utf-8")))
        labeled = [r for r in rows if r.get("agree", "").strip() in {"0", "1"}]
        record["spot_check"] = {
            "file": spot_check.name,
            "n": len(labeled),
            "agreement": round(sum(r["agree"].strip() == "1" for r in labeled) / len(labeled), 3)
            if labeled else None,
        }
    record["usage"] = dict(usage)

    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{record['run_id']}.json").write_text(
        json.dumps({**record, "drafts": judged, "planted_cases": planted_rows}, indent=2,
                   ensure_ascii=False),
        encoding="utf-8",
    )
    if not spot_check:  # write a blank sheet for a human to fill
        flagged = [
            {"id": j["id"], "claim": c["claim"], "verdict": c["verdict"],
             "source_id": c["source_id"] or "", "evidence": c["evidence"] or "", "agree": ""}
            for j in judged for c in j["claims"] if c["verdict"] in FLAGGED
        ]
        with (runs_dir / f"{record['run_id']}_spotcheck.csv").open("w", newline="",
                                                                    encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["id", "claim", "verdict", "source_id", "evidence", "agree"]
            )
            writer.writeheader()
            writer.writerows(flagged)
    results = update_results(out_dir / "results.json", record)
    write_markdown(results, out_dir / "results.md")
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--run", type=Path, help="pipeline run JSON (default: latest test run)")
    ap.add_argument("--planted", type=Path, help="CSV id,kind,sentence of planted errors")
    ap.add_argument("--spot-check", type=Path, help="spot-check CSV with the agree column filled")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--dataset", type=Path)
    args = ap.parse_args(argv)
    try:
        rec = run(args.workspace, args.run, args.planted, args.spot_check, args.out_dir,
                  args.dataset)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    j = rec["judge"]
    print(f"{rec['dataset']} · judge {rec['judge_model']} · {rec['split']} ({rec['judged_run']})")
    print(f"  drafts={j['drafts']} faithful={j['faithful_rate']} claims={j['claims']} "
          f"supported={j['supported_rate']} unsupported={j['unsupported']} "
          f"contradicted={j['contradicted']} judge_errors={j['judge_errors']}")
    if "planted" in rec:
        p = rec["planted"]
        print(f"  planted errors detected {p['detected']}/{p['n']} by kind {p['by_kind']} "
              f"(claim not listed at all: {p['missed_entirely']})")
    if "spot_check" in rec:
        sc = rec["spot_check"]
        print(f"  spot-check agreement {sc['agreement']} (n={sc['n']})")
    print(f"  usage {rec['usage']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Feedback gain: classification accuracy with vs without few-shot corrections.

Agent corrections are simulated by the gold labels of the TRAIN split only; each TEST ticket
gets its k most similar train tickets as few-shot examples (same similarity search as the
live app). Zero-shot (k=0) uses exactly the inputs of `run_eval --predictor llm`, so it is
served from the cache when that eval has run.

Example:
    python -m eval.run_feedback_eval --workspace demo_generic
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from app.core.classifier import Example, classify
from app.core.corrections import top_k_similar
from app.core.pii import mask_pii
from app.core.schemas import Classification
from app.embeddings.embedder import Embedder
from app.embeddings.store import normalize_rows
from app.ingestion.normalize import normalize_text
from app.llm.client import build_client
from app.paths import EVAL_DIR
from app.workspace import load_workspace
from eval.data import TARGETS, label_order, load_labeled
from eval.metrics import classification_metrics
from eval.predictors import FAILED_LABEL
from eval.report import update_results, write_markdown

SYNTHETIC_DIR = EVAL_DIR / "datasets" / "synthetic_labeled"


def prepare(text: str) -> str:
    return mask_pii(normalize_text(text)).text


def run(
    workspace: str,
    dataset: Path | None = None,
    k: int | None = None,
    out_dir: Path | None = None,
) -> dict:
    ws = load_workspace(workspace)
    dataset = dataset or SYNTHETIC_DIR / f"{ws.name}.csv"
    out_dir = out_dir or EVAL_DIR / "results"
    k = ws.corrections.top_k if k is None else k
    df = load_labeled(dataset)
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]

    train_texts = [prepare(t) for t in train["text"]]
    test_texts = [prepare(t) for t in test["text"]]
    examples = [
        Example("", text, Classification(
            category=r["category"], priority=r["priority"], sentiment=r["sentiment"],
            confidence=1.0,
        ))
        for text, (_, r) in zip(train_texts, train.iterrows(), strict=True)
    ]
    embedder = Embedder()
    train_m = normalize_rows(embedder.embed(train_texts))
    test_m = normalize_rows(embedder.embed(test_texts))

    client = build_client(ws)
    runs: dict[int, dict] = {}
    for shots in (0, k):
        preds: dict[str, list[str]] = {t: [] for t in TARGETS}
        usage = Counter()
        for i, text in enumerate(test_texts):
            chosen = [examples[j] for j in top_k_similar(test_m[i], train_m, shots)]
            res = classify(client, ws, "", text, chosen)
            usage["calls"] += len(res.responses)
            usage["cached_calls"] += sum(r.cached for r in res.responses)
            usage["tokens"] += res.tokens_in + res.tokens_out
            usage["failed"] += res.value is None
            for t in TARGETS:
                preds[t].append(getattr(res.value, t) if res.value else FAILED_LABEL)
        runs[shots] = {
            "targets": {
                t: classification_metrics(test[t], preds[t], label_order(t, df, ws))
                for t in TARGETS
            },
            "usage": {**usage, "tokens_per_ticket": round(usage["tokens"] / len(test), 1)},
        }

    now = datetime.now(timezone.utc)
    gain = {
        t: {
            "zero_shot_accuracy": runs[0]["targets"][t]["accuracy"],
            "few_shot_accuracy": runs[k]["targets"][t]["accuracy"],
            "accuracy_delta": round(
                runs[k]["targets"][t]["accuracy"] - runs[0]["targets"][t]["accuracy"], 3
            ),
            "macro_f1_delta": round(
                runs[k]["targets"][t]["macro_f1"] - runs[0]["targets"][t]["macro_f1"], 3
            ),
        }
        for t in TARGETS
    }
    record = {
        "run_id": f"{dataset.stem}_llm_fewshot_{now:%Y%m%dT%H%M%SZ}",
        "timestamp": now.isoformat(timespec="seconds"),
        "dataset": dataset.stem,
        "workspace": ws.name,
        "predictor": f"llm_fewshot{k}",
        "n_train": len(train),
        "n_test": len(test),
        "examples_from": "train split gold labels (simulated agent corrections)",
        "targets": runs[k]["targets"],
        "feedback_gain": {"k": k, "by_target": gain, "usage_zero_shot": runs[0]["usage"],
                          "usage_few_shot": runs[k]["usage"]},
    }
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    (out_dir / "runs" / f"{record['run_id']}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    results = update_results(out_dir / "results.json", record)
    write_markdown(results, out_dir / "results.md")
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--k", type=int, help="few-shot examples (default: corrections.top_k)")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args(argv)
    try:
        rec = run(args.workspace, args.dataset, args.k, args.out_dir)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    fg = rec["feedback_gain"]
    print(f"{rec['dataset']} · feedback gain (k={fg['k']}, test={rec['n_test']})")
    for t, g in fg["by_target"].items():
        print(
            f"  {t:<10} zero-shot={g['zero_shot_accuracy']:.3f}  "
            f"few-shot={g['few_shot_accuracy']:.3f}  delta={g['accuracy_delta']:+.3f}  "
            f"(macro-F1 delta {g['macro_f1_delta']:+.3f})"
        )
    print(f"  usage zero-shot={fg['usage_zero_shot']}")
    print(f"  usage few-shot ={fg['usage_few_shot']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

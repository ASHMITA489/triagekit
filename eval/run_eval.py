"""Offline evaluation: train on the train split, score on the test split.

Examples:
    python -m eval.run_eval --dataset eval/datasets/synthetic_labeled/demo_generic.csv \
        --workspace demo_generic --predictor tfidf
    python -m eval.run_eval --dataset eval/datasets/public_baseline.csv --predictor embed
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.paths import EVAL_DIR
from app.workspace import load_workspace
from eval.data import available_targets, label_order, load_labeled, validate
from eval.metrics import classification_metrics
from eval.predictors import PREDICTORS, get_predictor
from eval.report import save_confusion_png, update_results, write_markdown


def run(
    dataset: Path,
    predictor: str,
    workspace: str | None = None,
    targets: list[str] | None = None,
    out_dir: Path | None = None,
    figures: bool = True,
) -> dict:
    out_dir = out_dir or EVAL_DIR / "results"
    ws = load_workspace(workspace) if workspace else None
    df = load_labeled(dataset)
    errors = validate(df, ws)
    if errors:
        raise ValueError("dataset validation failed:\n  - " + "\n  - ".join(errors))

    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    targets = targets or available_targets(df)
    dataset_name = dataset.stem
    run_record: dict = {
        "run_id": f"{dataset_name}_{predictor}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset_name,
        "dataset_path": str(dataset).replace("\\", "/"),
        "workspace": ws.name if ws else None,
        "predictor": predictor,
        "n_train": len(train),
        "n_test": len(test),
        "verified_fraction": (
            float((df["verified"] == "1").mean()) if "verified" in df.columns else None
        ),
        "targets": {},
        "timing": {},
    }

    for target in targets:
        model = get_predictor(predictor, workspace=ws, target=target)
        t0 = time.perf_counter()
        model.fit(train["text"].tolist(), train[target].tolist())
        t1 = time.perf_counter()
        preds = model.predict(test["text"].tolist())
        t2 = time.perf_counter()
        if getattr(model, "usage", None):
            run_record.setdefault("llm_usage", {})[target] = model.usage
        metrics = classification_metrics(test[target], preds, label_order(target, df, ws))
        run_record["targets"][target] = metrics
        run_record["timing"][target] = {
            "fit_s": round(t1 - t0, 3),
            "predict_ms_per_ticket": round(1000 * (t2 - t1) / max(len(test), 1), 3),
        }
        if figures:
            save_confusion_png(
                metrics,
                f"{dataset_name} · {predictor} · {target}",
                out_dir / "figures" / f"{dataset_name}_{predictor}_{target}.png",
            )

    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    (out_dir / "runs" / f"{run_record['run_id']}.json").write_text(
        json.dumps(run_record, indent=2), encoding="utf-8"
    )
    results = update_results(out_dir / "results.json", run_record)
    write_markdown(results, out_dir / "results.md")
    return run_record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--predictor", choices=sorted(PREDICTORS), default="tfidf")
    ap.add_argument("--workspace", help="workspace name; validates categories and label order")
    ap.add_argument("--targets", help="comma-separated: category,priority,sentiment")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    try:
        rec = run(
            args.dataset,
            args.predictor,
            args.workspace,
            args.targets.split(",") if args.targets else None,
            args.out_dir,
            not args.no_figures,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(f"{rec['dataset']} · {rec['predictor']}  (train={rec['n_train']}, test={rec['n_test']})")
    for target, m in rec["targets"].items():
        print(f"  {target:<10} accuracy={m['accuracy']:.3f}  macro_f1={m['macro_f1']:.3f}")
    if "llm_usage" in rec:
        print(f"  llm usage: {next(iter(rec['llm_usage'].values()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build eval/datasets/public_baseline.csv from the Bitext customer-support dataset.

Downloads the CSV from Hugging Face (or use --input with a local copy), samples a
stratified subset, and assigns a stratified train/test split.

    python -m scripts.prepare_public_dataset                      # native categories
    python -m scripts.prepare_public_dataset --mode mapped        # workspace categories
    python -m scripts.prepare_public_dataset --input path/to/bitext.csv
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from app.paths import EVAL_DIR

BITEXT_URL = (
    "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    "/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
RAW_PATH = EVAL_DIR / "datasets" / "raw" / "bitext.csv"
LABEL_MAP = EVAL_DIR / "datasets" / "label_map.yaml"


def fetch(input_path: Path | None) -> pd.DataFrame:
    if input_path:
        return pd.read_csv(input_path)
    if not RAW_PATH.exists():
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading Bitext dataset -> {RAW_PATH}")
        urllib.request.urlretrieve(BITEXT_URL, RAW_PATH)
    return pd.read_csv(RAW_PATH)


def build(
    raw: pd.DataFrame, mode: str, per_class: int, test_frac: float, seed: int
) -> pd.DataFrame:
    df = raw.rename(columns={"instruction": "text"})[["text", "category", "intent"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].drop_duplicates("text")
    if mode == "mapped":
        mapping = yaml.safe_load(LABEL_MAP.read_text(encoding="utf-8"))["intents"]
        df["category"] = df["intent"].map(mapping)
        df = df[df["category"].notna()]
    else:
        df["category"] = df["category"].str.strip()

    sampled = pd.concat(
        g.sample(n=min(per_class, len(g)), random_state=seed)
        for _, g in df.groupby("category", sort=True)
    ).reset_index(drop=True)
    train_idx, test_idx = train_test_split(
        sampled.index, test_size=test_frac, stratify=sampled["category"], random_state=seed
    )
    sampled["split"] = "train"
    sampled.loc[test_idx, "split"] = "test"
    sampled.insert(0, "id", [f"bitext-{i:05d}" for i in range(len(sampled))])
    return sampled[["id", "text", "category", "intent", "split"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mode", choices=["native", "mapped"], default="native")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input", type=Path, help="local Bitext CSV instead of downloading")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    out = args.out or EVAL_DIR / "datasets" / (
        "public_baseline.csv" if args.mode == "native" else "public_baseline_mapped.csv"
    )
    data = build(fetch(args.input), args.mode, args.per_class, args.test_frac, args.seed)
    data.to_csv(out, index=False)
    counts = data.groupby(["category", "split"]).size().unstack(fill_value=0)
    print(f"wrote {out} ({len(data)} rows)\n{counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

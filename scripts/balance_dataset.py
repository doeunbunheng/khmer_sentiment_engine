"""Balance dataset for model retraining.

Techniques:
1. Oversampling - duplicate minority class rows
2. Undersampling - reduce majority class rows
3. Combined - balance to a target size

Usage:
  python scripts/balance_dataset.py --method oversample
  python scripts/balance_dataset.py --method undersample
  python scripts/balance_dataset.py --method combined --target 15000
"""

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def oversample(df):
    """Duplicate minority classes to match majority class count."""
    max_count = df["label"].value_counts().max()
    balanced = []
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        if len(subset) < max_count:
            # Repeat rows to reach max_count
            repeat_times = max_count // len(subset)
            remainder = max_count % len(subset)
            balanced.append(pd.concat([subset] * repeat_times, ignore_index=True))
            if remainder > 0:
                balanced.append(subset.sample(n=remainder, random_state=42))
        else:
            balanced.append(subset)
    return pd.concat(balanced, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)


def undersample(df):
    """Reduce majority class to match minority class count."""
    min_count = df["label"].value_counts().min()
    balanced = []
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        balanced.append(subset.sample(n=min_count, random_state=42))
    return pd.concat(balanced, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)


def combined_balance(df, target_per_class):
    """Balance to a specific target count per class."""
    balanced = []
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        if len(subset) >= target_per_class:
            balanced.append(subset.sample(n=target_per_class, random_state=42))
        else:
            # Oversample if needed
            repeat_times = target_per_class // len(subset)
            remainder = target_per_class % len(subset)
            balanced.append(pd.concat([subset] * repeat_times, ignore_index=True))
            if remainder > 0:
                balanced.append(subset.sample(n=remainder, random_state=42))
    return pd.concat(balanced, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["oversample", "undersample", "combined"], default="combined")
    parser.add_argument("--target", type=int, default=10000, help="Target rows per class (for combined method)")
    parser.add_argument("--input", default=PROJECT_ROOT / "data" / "external" / "combined_khmer.csv")
    parser.add_argument("--output", default=PROJECT_ROOT / "data" / "external" / "balanced_khmer.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = df.dropna(subset=["label"])
    print(f"Original dataset: {len(df)} rows")
    print(f"Label distribution:\n{df['label'].value_counts()}\n")

    if args.method == "oversample":
        balanced = oversample(df)
    elif args.method == "undersample":
        balanced = undersample(df)
    else:
        balanced = combined_balance(df, args.target)

    balanced.to_csv(args.output, index=False)
    print(f"Balanced dataset: {len(balanced)} rows")
    print(f"Label distribution:\n{balanced['label'].value_counts()}")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()

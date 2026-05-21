#!/usr/bin/env python3
"""
aggregate_vocab_stats.py
========================
Read vocab_stats_*.csv files (from run_create_vocab.py), aggregate statistics
across folds, and save a summary CSV with mean ± std per (dataset, algorithm, mode).

Expects CSVs with columns: dataset, fold, algorithm, mode, vocab_size,
mean_length_tv, mean_freq_tv, mean_length_all, mean_freq_all, node_cov_tv, node_cov_test.

AGGREGATION SEMANTICS (matches 0_Vocabulary_Information.ipynb enhanced_grouped):
  We report the MEAN of per-fold statistics (i.e. "average of averages"):
  - vocab_size_mean = mean(vocab_size over folds)
  - mean_length_tv_mean = mean(mean_length_tv over folds)
  - mean_freq_tv_mean = mean(mean_freq_tv over folds)
  etc. So each fold contributes one value; we average those and report std across folds.
  This is NOT a pooled mean (e.g. "sum of all motif lengths over all folds / total
  motif types over all folds"). Use per-fold CSVs if you need pooled statistics.

Usage:
  python aggregate_vocab_stats.py --input-dir plots
  python aggregate_vocab_stats.py --input-dir plots --output summary.csv
  python aggregate_vocab_stats.py --input-dir plots/nofilter --output-dir plots
"""

import argparse
from pathlib import Path
from typing import List

import pandas as pd


def find_vocab_stats_csvs(input_dir: Path, recursive: bool = True) -> List[Path]:
    """Find all vocab_stats_*.csv under input_dir."""
    input_dir = Path(input_dir)
    if not input_dir.exists():
        return []
    if recursive:
        return sorted(input_dir.rglob("vocab_stats_*.csv"))
    return sorted(input_dir.glob("vocab_stats_*.csv"))


def load_and_combine(csv_paths: list[Path]) -> pd.DataFrame:
    """Load all CSVs and concatenate into one DataFrame."""
    if not csv_paths:
        return pd.DataFrame()
    dfs = []
    for p in csv_paths:
        try:
            df = pd.read_csv(p)
            dfs.append(df)
        except Exception as e:
            print(f"  Warning: skip {p}: {e}")
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def aggregate_across_folds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group by (dataset, algorithm, mode) and compute mean and std of the per-fold
    values (average of averages). Returns DataFrame with columns like vocab_size_mean,
    vocab_size_std, etc.
    """
    group_cols = ["dataset", "algorithm", "mode"]
    # Only use group cols that exist
    group_cols = [c for c in group_cols if c in df.columns]
    if not group_cols:
        return pd.DataFrame()

    numeric_cols = [
        "vocab_size",
        "mean_length_tv",
        "mean_freq_tv",
        "mean_length_all",
        "mean_freq_all",
        "node_cov_tv",
        "node_cov_test",
    ]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    if not numeric_cols:
        return df.groupby(group_cols, as_index=False).first()

    agg = df.groupby(group_cols, as_index=False)[numeric_cols].agg(["mean", "std"])
    # Flatten column names: (vocab_size, mean) -> vocab_size_mean
    agg.columns = [f"{a}_{b}" if b else a for a, b in agg.columns]
    # Reset index so group cols are columns
    agg = agg.reset_index()
    return agg


def format_mean_std(df_agg: pd.DataFrame) -> pd.DataFrame:
    """
    Add optional columns with "mean ± std" formatting for readability.
    """
    base_names = [
        "vocab_size",
        "mean_length_tv",
        "mean_freq_tv",
        "mean_length_all",
        "mean_freq_all",
        "node_cov_tv",
        "node_cov_test",
    ]
    for name in base_names:
        mean_col = f"{name}_mean"
        std_col = f"{name}_std"
        if mean_col in df_agg.columns and std_col in df_agg.columns:
            # Format as "mean ± std", handle NaN std
            std_vals = df_agg[std_col].fillna(0)
            df_agg[f"{name}_mean_pm_std"] = (
                df_agg[mean_col].astype(float).round(4).astype(str)
                + " ± "
                + std_vals.round(4).astype(str)
            )
    return df_agg


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate vocab_stats CSV files across folds (mean ± std)"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="plots",
        help="Directory to search for vocab_stats_*.csv (default: plots)",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        default=True,
        help="Search subdirectories (default: True)",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_false",
        dest="recursive",
        help="Do not search subdirectories",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path (default: <input-dir>/vocab_stats_aggregated.csv)",
    )
    parser.add_argument(
        "--add-formatted",
        action="store_true",
        default=True,
        help="Add columns with 'mean ± std' strings (default: True)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    csv_paths = find_vocab_stats_csvs(input_dir, recursive=args.recursive)
    if not csv_paths:
        print(f"No vocab_stats_*.csv found under {input_dir}")
        return

    print(f"Found {len(csv_paths)} CSV file(s)")
    df = load_and_combine(csv_paths)
    if df.empty:
        print("No data loaded.")
        return

    # Require fold column for aggregation; if missing, treat as single fold
    if "fold" not in df.columns:
        print("Warning: no 'fold' column; treating all rows as one group per (dataset, algorithm, mode)")

    df_agg = aggregate_across_folds(df)
    if args.add_formatted:
        df_agg = format_mean_std(df_agg)

    out_path = args.output
    if out_path is None:
        out_path = input_dir / "vocab_stats_aggregated.csv"
    else:
        out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_agg.to_csv(out_path, index=False)
    print(f"Saved aggregated statistics to {out_path} ({len(df_agg)} rows)")


if __name__ == "__main__":
    main()

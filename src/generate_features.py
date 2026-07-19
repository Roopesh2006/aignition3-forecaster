"""
Feature extraction pipeline — Step 1 of the forecasting pipeline.

Called by run.sh:
    python src/generate_features.py --data-dir ./data --out features.parquet

Reads all marketing CSVs from data_dir, preprocesses and aggregates to weekly
level, then writes a features.parquet file consumed by predict.py.
"""

import argparse
import os
import sys

import pandas as pd

# Ensure src/ on path regardless of CWD
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import load_all_data, to_weekly, get_baseline_budgets, summary_stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate features from raw marketing CSVs")
    p.add_argument("--data-dir", default="./data", help="Directory containing input CSVs")
    p.add_argument("--out", default="features.parquet", help="Output features file path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  AIgnition 3.0 — Feature Generation Pipeline")
    print("=" * 60)

    # ── 1. Load raw data ──
    data = load_all_data(args.data_dir)
    ads_df = data["ads"]

    # ── 2. Weekly aggregation ──
    print("\n[Features] Aggregating to weekly level...")
    weekly = to_weekly(ads_df)
    print(f"  Weekly rows: {len(weekly):,}")
    print(f"  Date range:  {weekly['week_start'].min().date()} → {weekly['week_start'].max().date()}")
    print(f"  Channels:    {sorted(weekly['channel'].unique().tolist())}")

    # ── 3. Baseline budgets (for default scenario) ──
    baseline_budgets = get_baseline_budgets(weekly)
    print(f"\n  Baseline 90-day budgets: {baseline_budgets}")

    # ── 4. Historical summary ──
    hist_summary = summary_stats(weekly)
    print("\n  Recent performance (last 90 days):")
    for _, row in hist_summary.iterrows():
        print(
            f"    {row['channel']:15s}: "
            f"Revenue ₹{row['total_revenue']:>12,.0f}  "
            f"Spend ₹{row['total_spend']:>10,.0f}  "
            f"ROAS {row['blended_roas']:.2f}x"
        )

    # ── 5. Save features ──
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    weekly.to_parquet(args.out, index=False)
    print(f"\n  ✓ Features saved → {args.out}")

    # Also save baseline budgets and historical summary as CSV sidecars
    base_dir = os.path.dirname(os.path.abspath(args.out))
    baselines_path = os.path.join(base_dir, "baseline_budgets.parquet")
    summary_path = os.path.join(base_dir, "historical_summary.parquet")

    pd.Series(baseline_budgets).to_frame("spend_90d").to_parquet(baselines_path)
    hist_summary.to_parquet(summary_path, index=False)
    print(f"  ✓ Baselines → {baselines_path}")
    print(f"  ✓ Summary   → {summary_path}")


if __name__ == "__main__":
    main()

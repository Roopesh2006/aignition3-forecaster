"""
Generate realistic sample marketing CSVs for demo / testing.

Usage:
    python scripts/generate_sample_data.py [--out-dir ./data] [--days 365] [--seed 42]
"""

import argparse
import os
import numpy as np
import pandas as pd
from datetime import date, timedelta


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="./data")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def seasonal_factor(d: date) -> float:
    """Q4 peak, Q1 dip, general sine curve."""
    w = d.isocalendar()[1]
    return 1.0 + 0.35 * np.sin((w - 10) * 2 * np.pi / 52)


def generate_google_ads(days, rng, out_dir):
    rows = []
    campaign_config = {
        "brand":     (0.25, 7.5),
        "non_brand": (0.30, 3.2),
        "shopping":  (0.25, 4.8),
        "pmax":      (0.20, 5.1),
    }
    for d in days:
        s = seasonal_factor(d)
        daily_budget = rng.uniform(8000, 14000) * s
        for ctype, (share, roas_base) in campaign_config.items():
            sp = daily_budget * share
            rev = sp * roas_base * rng.uniform(0.88, 1.12)
            clicks = max(1, int(sp / rng.uniform(18, 35)))
            impr = clicks * rng.integers(8, 20)
            conv = int(clicks * rng.uniform(0.03, 0.08))
            rows.append([
                d.isoformat(),
                f"Google_{ctype.replace('_', ' ').title()} Campaign",
                ctype,
                round(sp, 2), round(rev, 2), impr, clicks, conv,
            ])

    df = pd.DataFrame(rows, columns=[
        "date", "campaign_name", "campaign_type",
        "spend", "revenue", "impressions", "clicks", "conversions",
    ])
    path = os.path.join(out_dir, "google_ads.csv")
    df.to_csv(path, index=False)
    print(f"  ✓ {path}  ({len(df):,} rows | spend ₹{df.spend.sum():,.0f} | ROAS {df.revenue.sum()/df.spend.sum():.2f}x)")
    return df


def generate_meta_ads(days, rng, out_dir):
    rows = []
    campaign_config = {
        "retargeting": (0.35, 5.8),
        "prospecting": (0.40, 2.7),
        "catalog":     (0.25, 4.1),
    }
    for d in days:
        s = seasonal_factor(d)
        daily_budget = rng.uniform(5000, 9000) * s
        for ctype, (share, roas_base) in campaign_config.items():
            sp = daily_budget * share
            rev = sp * roas_base * rng.uniform(0.85, 1.15)
            clicks = max(1, int(sp / rng.uniform(12, 22)))
            impr = clicks * rng.integers(15, 40)
            conv = int(clicks * rng.uniform(0.02, 0.06))
            rows.append([
                d.isoformat(),
                f"Meta {ctype.title()} Ad Set",
                ctype,
                round(sp, 2), round(rev, 2), impr, clicks, conv,
            ])

    df = pd.DataFrame(rows, columns=[
        "date", "campaign_name", "campaign_type",
        "spend", "revenue", "impressions", "clicks", "conversions",
    ])
    path = os.path.join(out_dir, "meta_ads.csv")
    df.to_csv(path, index=False)
    print(f"  ✓ {path}  ({len(df):,} rows | spend ₹{df.spend.sum():,.0f} | ROAS {df.revenue.sum()/df.spend.sum():.2f}x)")
    return df


def generate_ms_ads(days, rng, out_dir):
    rows = []
    campaign_config = {
        "brand":     (0.55, 8.2),
        "non_brand": (0.45, 3.5),
    }
    for d in days:
        s = seasonal_factor(d)
        daily_budget = rng.uniform(1500, 3500) * s
        for ctype, (share, roas_base) in campaign_config.items():
            sp = daily_budget * share
            rev = sp * roas_base * rng.uniform(0.90, 1.10)
            clicks = max(1, int(sp / rng.uniform(10, 18)))
            impr = clicks * rng.integers(5, 12)
            conv = int(clicks * rng.uniform(0.04, 0.09))
            rows.append([
                d.isoformat(),
                f"MS {ctype.replace('_', ' ').title()} Campaign",
                ctype,
                round(sp, 2), round(rev, 2), impr, clicks, conv,
            ])

    df = pd.DataFrame(rows, columns=[
        "date", "campaign_name", "campaign_type",
        "spend", "revenue", "impressions", "clicks", "conversions",
    ])
    path = os.path.join(out_dir, "ms_ads.csv")
    df.to_csv(path, index=False)
    print(f"  ✓ {path}  ({len(df):,} rows | spend ₹{df.spend.sum():,.0f} | ROAS {df.revenue.sum()/df.spend.sum():.2f}x)")
    return df


def generate_ga4(days, rng, out_dir):
    rows = []
    sources = [
        ("google", "cpc"), ("meta", "paid_social"), ("bing", "cpc"),
        ("organic", "search"), ("direct", "none"), ("email", "email"),
    ]
    for d in days:
        s = seasonal_factor(d)
        for src, med in sources:
            sess = int(rng.uniform(200, 1800) * s)
            tx = int(sess * rng.uniform(0.015, 0.055))
            rev = tx * rng.uniform(800, 2200)
            rows.append([d.isoformat(), src, med, sess, tx, round(rev, 2)])

    df = pd.DataFrame(rows, columns=["date", "source", "medium", "sessions", "transactions", "revenue"])
    path = os.path.join(out_dir, "ga4_sessions.csv")
    df.to_csv(path, index=False)
    print(f"  ✓ {path}  ({len(df):,} rows | {df.sessions.sum():,} total sessions)")
    return df


def generate_shopify(days, rng, out_dir):
    rows = []
    for d in days:
        s = seasonal_factor(d)
        orders = int(rng.uniform(40, 180) * s)
        aov = rng.uniform(1100, 2800)
        rev = orders * aov
        rows.append([d.isoformat(), orders, round(aov, 2), round(rev, 2)])

    df = pd.DataFrame(rows, columns=["date", "orders", "aov", "revenue"])
    path = os.path.join(out_dir, "shopify_orders.csv")
    df.to_csv(path, index=False)
    print(f"  ✓ {path}  ({len(df):,} rows | {df.orders.sum():,} total orders)")
    return df


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    start = date(2023, 7, 1)
    days = [start + timedelta(d) for d in range(args.days)]

    print(f"\nGenerating {args.days} days of sample data → {args.out_dir}/\n")
    generate_google_ads(days, rng, args.out_dir)
    generate_meta_ads(days, rng, args.out_dir)
    generate_ms_ads(days, rng, args.out_dir)
    generate_ga4(days, rng, args.out_dir)
    generate_shopify(days, rng, args.out_dir)
    print("\nAll sample data files generated ✓")


if __name__ == "__main__":
    main()

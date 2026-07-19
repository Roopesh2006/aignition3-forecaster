"""
Data loading, schema detection, and preprocessing utilities.

Supports auto-detection of CSV files for:
  - Google Ads (google_ads.csv / *google*ads*.csv)
  - Meta / Facebook Ads (meta_ads.csv / *meta*ads*.csv / *facebook*ads*.csv)
  - Microsoft / Bing Ads (ms_ads.csv / *microsoft*ads*.csv / *bing*ads*.csv)
  - GA4 sessions (ga4_sessions.csv / *ga4*.csv)
  - Shopify orders (shopify_orders.csv / *shopify*.csv / *orders*.csv)
"""

import os
import glob
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Column alias maps
# ─────────────────────────────────────────────────────────────────────────────

_DATE_ALIASES = ["date", "day", "week", "week_start", "report_date", "date_start"]
_SPEND_ALIASES = [
    "spend", "cost", "amount_spent", "total_spend", "cost_inr",
    "ad_spend", "media_spend",
]
_REVENUE_ALIASES = [
    "revenue", "conversion_value", "purchase_value", "total_revenue",
    "conv_value", "total_conversion_value", "value",
]
_IMPRESSIONS_ALIASES = ["impressions", "impr", "impression"]
_CLICKS_ALIASES = ["clicks", "click"]
_CONVERSIONS_ALIASES = [
    "conversions", "purchases", "transactions", "conv", "purchase_events",
]
_CAMPAIGN_ALIASES = ["campaign_name", "campaign", "ad_campaign"]
_CAMPAIGN_TYPE_ALIASES = [
    "campaign_type", "type", "campaign_subtype", "match_type",
]


def _find_col(df: pd.DataFrame, aliases: list) -> str | None:
    df_lower = {c.lower(): c for c in df.columns}
    for alias in aliases:
        if alias.lower() in df_lower:
            return df_lower[alias.lower()]
    return None


def _rename(df: pd.DataFrame, aliases: list, target: str) -> pd.DataFrame:
    col = _find_col(df, aliases)
    if col and col != target:
        df = df.rename(columns={col: target})
    return df


# ─────────────────────────────────────────────────────────────────────────────
# File detection
# ─────────────────────────────────────────────────────────────────────────────

_CHANNEL_PATTERNS = {
    "google_ads": [
        "google_ads.csv", "*google*ads*.csv", "*google*adwords*.csv",
    ],
    "meta_ads": [
        "meta_ads.csv", "*meta*ads*.csv", "*facebook*ads*.csv",
        "*fb*ads*.csv",
    ],
    "ms_ads": [
        "ms_ads.csv", "*microsoft*ads*.csv", "*bing*ads*.csv",
        "*ms*ads*.csv",
    ],
}

_GA4_PATTERNS = ["ga4_sessions.csv", "*ga4*.csv", "*google_analytics*.csv"]
_SHOPIFY_PATTERNS = ["shopify_orders.csv", "*shopify*.csv", "*orders*.csv"]


def _find_file(data_dir: str, patterns: list) -> str | None:
    for pattern in patterns:
        matches = glob.glob(os.path.join(data_dir, pattern))
        if matches:
            return matches[0]
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Individual loaders
# ─────────────────────────────────────────────────────────────────────────────


def _load_ads_csv(path: str, channel: str) -> pd.DataFrame:
    """Load an ads CSV and normalise to common schema."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Date
    df = _rename(df, _DATE_ALIASES, "date")
    if "date" not in df.columns:
        raise ValueError(f"No date column found in {path}")
    df["date"] = pd.to_datetime(df["date"])

    # Core metrics
    df = _rename(df, _SPEND_ALIASES, "spend")
    df = _rename(df, _REVENUE_ALIASES, "revenue")
    df = _rename(df, _IMPRESSIONS_ALIASES, "impressions")
    df = _rename(df, _CLICKS_ALIASES, "clicks")
    df = _rename(df, _CONVERSIONS_ALIASES, "conversions")
    df = _rename(df, _CAMPAIGN_ALIASES, "campaign_name")
    df = _rename(df, _CAMPAIGN_TYPE_ALIASES, "campaign_type")

    # Ensure required cols exist
    for col in ["spend", "revenue"]:
        if col not in df.columns:
            df[col] = 0.0
    for col in ["impressions", "clicks", "conversions", "campaign_name", "campaign_type"]:
        if col not in df.columns:
            df[col] = "unknown" if df.empty or col in ["campaign_name", "campaign_type"] else 0.0

    df["channel"] = channel
    df["spend"] = pd.to_numeric(df["spend"], errors="coerce").fillna(0.0)
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0.0)
    df["clicks"] = pd.to_numeric(df["clicks"], errors="coerce").fillna(0.0)
    df["impressions"] = pd.to_numeric(df["impressions"], errors="coerce").fillna(0.0)
    df["conversions"] = pd.to_numeric(df["conversions"], errors="coerce").fillna(0.0)

    keep = [
        "date", "channel", "campaign_type", "campaign_name",
        "impressions", "clicks", "spend", "conversions", "revenue",
    ]
    return df[[c for c in keep if c in df.columns]]


def _load_ga4_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    df = _rename(df, _DATE_ALIASES, "date")
    df["date"] = pd.to_datetime(df["date"])

    for col_aliases, target in [
        (["sessions", "visits"], "sessions"),
        (["transactions", "purchases", "orders"], "transactions"),
        (_REVENUE_ALIASES, "revenue"),
        (["source", "utm_source"], "source"),
        (["medium", "utm_medium"], "medium"),
    ]:
        df = _rename(df, col_aliases, target)

    for col in ["sessions", "transactions", "revenue"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    for col in ["source", "medium"]:
        if col not in df.columns:
            df[col] = "unknown"

    return df


def _load_shopify_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    df = _rename(df, _DATE_ALIASES, "date")
    df["date"] = pd.to_datetime(df["date"])

    for col_aliases, target in [
        (["orders", "total_orders", "num_orders"], "orders"),
        (_REVENUE_ALIASES + ["gross_revenue", "net_revenue", "total_revenue"], "revenue"),
        (["average_order_value", "aov", "avg_order_value"], "aov"),
    ]:
        df = _rename(df, col_aliases, target)

    for col in ["orders", "revenue", "aov"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Master loader
# ─────────────────────────────────────────────────────────────────────────────


def load_all_data(data_dir: str) -> dict:
    """
    Auto-detect and load all marketing CSVs from data_dir.

    Returns:
        {
          "ads": pd.DataFrame,      # Combined ads data (all channels)
          "ga4": pd.DataFrame,      # GA4 sessions
          "shopify": pd.DataFrame,  # Shopify orders
          "channels_found": list,   # Which ad channels were loaded
        }
    """
    print(f"\n[DataLoader] Scanning {data_dir} ...")

    ads_frames = []
    channels_found = []

    for channel, patterns in _CHANNEL_PATTERNS.items():
        path = _find_file(data_dir, patterns)
        if path:
            try:
                df = _load_ads_csv(path, channel)
                ads_frames.append(df)
                channels_found.append(channel)
                print(
                    f"  ✓ {channel}: {len(df):,} rows "
                    f"({df['date'].min().date()} → {df['date'].max().date()})"
                )
            except Exception as e:
                print(f"  ✗ {channel}: {e}")
        else:
            print(f"  – {channel}: not found (optional)")

    ga4_path = _find_file(data_dir, _GA4_PATTERNS)
    ga4 = pd.DataFrame()
    if ga4_path:
        try:
            ga4 = _load_ga4_csv(ga4_path)
            print(f"  ✓ GA4 sessions: {len(ga4):,} rows")
        except Exception as e:
            print(f"  ✗ GA4: {e}")

    shopify_path = _find_file(data_dir, _SHOPIFY_PATTERNS)
    shopify = pd.DataFrame()
    if shopify_path:
        try:
            shopify = _load_shopify_csv(shopify_path)
            print(f"  ✓ Shopify orders: {len(shopify):,} rows")
        except Exception as e:
            print(f"  ✗ Shopify: {e}")

    if not ads_frames:
        raise ValueError(
            "No ads data found. Expected files: google_ads.csv, meta_ads.csv, ms_ads.csv"
        )

    ads = pd.concat(ads_frames, ignore_index=True)
    print(f"\n  Total ads rows: {len(ads):,} across {len(channels_found)} channel(s).")

    return {
        "ads": ads,
        "ga4": ga4,
        "shopify": shopify,
        "channels_found": channels_found,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Weekly aggregation
# ─────────────────────────────────────────────────────────────────────────────


def to_weekly(ads_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate daily ads data to ISO week level.

    Adds: week_start, week_of_year, year, roas, ctr, cvr columns.
    """
    df = ads_df.copy()
    df["week_start"] = df["date"].dt.to_period("W").dt.start_time
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["year"] = df["date"].dt.year

    agg_dict = {
        "revenue": "sum",
        "spend": "sum",
        "clicks": "sum",
        "impressions": "sum",
        "conversions": "sum",
    }
    agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}

    group_cols = [
        "week_start", "week_of_year", "year",
        "channel", "campaign_type", "campaign_name",
    ]
    group_cols = [c for c in group_cols if c in df.columns]

    weekly = df.groupby(group_cols).agg(agg_dict).reset_index()

    # Derived metrics
    if "revenue" in weekly.columns and "spend" in weekly.columns:
        weekly["roas"] = weekly["revenue"] / weekly["spend"].replace(0, np.nan)
        weekly["roas"] = weekly["roas"].fillna(0.0)

    if "clicks" in weekly.columns and "impressions" in weekly.columns:
        weekly["ctr"] = weekly["clicks"] / weekly["impressions"].replace(0, np.nan)
        weekly["ctr"] = weekly["ctr"].fillna(0.0)

    if "conversions" in weekly.columns and "clicks" in weekly.columns:
        weekly["cvr"] = weekly["conversions"] / weekly["clicks"].replace(0, np.nan)
        weekly["cvr"] = weekly["cvr"].fillna(0.0)

    return weekly.sort_values(["channel", "campaign_name", "week_start"]).reset_index(drop=True)


def get_baseline_budgets(weekly_df: pd.DataFrame, window_weeks: int = 13) -> dict:
    """
    Compute recent 13-week (90-day) total spend per channel.
    Used as default budget baseline for scenario simulations.
    """
    recent = (
        weekly_df.sort_values("week_start")
        .groupby("channel")
        .tail(window_weeks)
        .groupby("channel")["spend"]
        .sum()
    )
    return recent.to_dict()


def summary_stats(weekly_df: pd.DataFrame) -> pd.DataFrame:
    """Produce a human-readable summary of recent performance."""
    recent = (
        weekly_df.sort_values("week_start")
        .groupby("channel")
        .tail(13)  # last 13 weeks ≈ 90 days
    )
    return (
        recent.groupby("channel")
        .agg(
            total_revenue=("revenue", "sum"),
            total_spend=("spend", "sum"),
            avg_roas=("roas", "mean"),
            avg_weekly_revenue=("revenue", "mean"),
        )
        .assign(blended_roas=lambda d: d["total_revenue"] / d["total_spend"])
        .reset_index()
    )

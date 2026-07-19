"""
Inference pipeline — Step 2 of the forecasting pipeline.

Called by run.sh:
    python src/predict.py \
        --features features.parquet \
        --model ./pickle/model.pkl \
        --output ./output/predictions.csv

Loads the pre-serialised EcommerceForecaster, fits it to the historical features,
generates 30/60/90-day probabilistic forecasts (P10/P50/P90), runs budget
scenario simulations, calls the LLM for causal insights, and writes:

  output/predictions.csv    — Main forecast output (required by pipeline)
  output/scenarios.csv      — Budget scenario comparison
  output/ai_insights.txt    — Full LLM causal analysis
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Ensure src/ on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forecaster import EcommerceForecaster
from llm_insights import generate_insights, attach_insights_to_forecast
from budget_simulator import simulate_scenarios, scenario_summary_table, incremental_roas_table

load_dotenv()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate probabilistic e-commerce revenue forecasts")
    p.add_argument("--features", default="features.parquet", help="Input features parquet")
    p.add_argument("--model", default="./pickle/model.pkl", help="Pickled EcommerceForecaster")
    p.add_argument("--output", default="./output/predictions.csv", help="Output predictions CSV")
    p.add_argument(
        "--budgets",
        default=None,
        help=(
            'JSON string of future 90d budgets per channel. '
            'Example: \'{"google_ads": 150000, "meta_ads": 90000, "ms_ads": 30000}\''
        ),
    )
    p.add_argument("--periods", default="30,60,90", help="Comma-separated forecast horizons in days")
    p.add_argument("--skip-llm", action="store_true", help="Skip LLM insights generation")
    return p.parse_args()


def load_model(model_path: str) -> EcommerceForecaster:
    """Load the serialised forecaster from pickle."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run: python scripts/train_and_save.py"
        )
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    if not isinstance(model, EcommerceForecaster):
        raise TypeError(f"Expected EcommerceForecaster, got {type(model)}")

    return model


def load_sidecar(features_path: str, name: str) -> pd.DataFrame:
    """Load a sidecar parquet produced by generate_features.py."""
    base = os.path.dirname(os.path.abspath(features_path))
    path = os.path.join(base, name)
    if os.path.exists(path):
        return pd.read_parquet(path)
    return pd.DataFrame()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  AIgnition 3.0 — Probabilistic Forecast Engine")
    print("=" * 60)

    # ── 1. Load features ──
    print(f"\n[Predict] Loading features from {args.features}...")
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"Features file not found: {args.features}")

    features = pd.read_parquet(args.features)
    print(f"  Rows: {len(features):,}  |  Channels: {sorted(features['channel'].unique().tolist())}")

    # Load sidecars (produced by generate_features.py)
    baseline_df = load_sidecar(args.features, "baseline_budgets.parquet")
    baseline_budgets = baseline_df["spend_90d"].to_dict() if not baseline_df.empty else {}

    hist_summary = load_sidecar(args.features, "historical_summary.parquet")

    # ── 2. Load model ──
    print(f"\n[Predict] Loading model from {args.model}...")
    model = load_model(args.model)

    # ── 3. Fit model to current data (adapts to scale/baseline of test data) ──
    print("\n[Predict] Fitting model to historical features...")
    model.fit(features)

    # ── 4. Parse budget inputs ──
    budget_inputs = None
    if args.budgets:
        try:
            budget_inputs = json.loads(args.budgets)
            print(f"\n  Budget inputs provided: {budget_inputs}")
        except json.JSONDecodeError as e:
            print(f"  Warning: Could not parse --budgets JSON: {e}. Using baseline.")
    elif baseline_budgets:
        budget_inputs = baseline_budgets
        print(f"\n  Using baseline budgets from data: {budget_inputs}")

    # ── 5. Forecast periods ──
    forecast_periods = [int(d.strip()) for d in args.periods.split(",")]
    print(f"\n  Forecast horizons: {forecast_periods} days")

    # ── 6. Generate forecasts ──
    print("\n[Predict] Generating probabilistic forecasts...")
    forecast_df = model.predict(
        forecast_periods=forecast_periods,
        budget_inputs=budget_inputs,
    )

    n_rows = len(forecast_df)
    n_channels = forecast_df[forecast_df["level"] == "channel"]["channel"].nunique()
    print(f"  ✓ Generated {n_rows} forecast rows across {n_channels} channel(s)")

    # ── 7. Budget scenario simulation ──
    print("\n[Predict] Running budget scenario simulations...")
    if baseline_budgets:
        scenario_df = simulate_scenarios(model, baseline_budgets, forecast_days=30)
        scenario_table = scenario_summary_table(scenario_df)
        inc_roas = incremental_roas_table(scenario_df)
        print("  Budget scenarios: conservative / current / growth / aggressive")
    else:
        scenario_df = pd.DataFrame()
        scenario_table = pd.DataFrame()
        inc_roas = pd.DataFrame()

    # ── 8. LLM insights ──
    insights_text = ""
    if not args.skip_llm:
        # Determine demo-data path relative to script or CWD
        demo_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo-data")
        if not os.path.exists(demo_dir):
            demo_dir = "demo-data"

        insights_text = generate_insights(
            forecast_df=forecast_df,
            weekly_summary=hist_summary,
            baseline_budgets=baseline_budgets,
            demo_data_dir=demo_dir,
        )
        forecast_df = attach_insights_to_forecast(forecast_df, insights_text)

    # ── 9. Write outputs ──
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    # Main predictions CSV (required by pipeline)
    forecast_df.to_csv(args.output, index=False)
    print(f"\n  ✓ Predictions written → {args.output}")

    # Scenario comparison
    scenarios_path = os.path.join(out_dir, "scenarios.csv")
    if not scenario_table.empty:
        scenario_table.to_csv(scenarios_path, index=False)
        print(f"  ✓ Scenarios  written → {scenarios_path}")

    # Incremental ROAS
    inc_roas_path = os.path.join(out_dir, "incremental_roas.csv")
    if not inc_roas.empty:
        inc_roas.to_csv(inc_roas_path, index=False)
        print(f"  ✓ Incremental ROAS → {inc_roas_path}")

    # AI insights text
    if insights_text:
        insights_path = os.path.join(out_dir, "ai_insights.txt")
        with open(insights_path, "w") as f:
            f.write(insights_text)
        print(f"  ✓ AI Insights    → {insights_path}")

    # ── 10. Console summary ──
    _print_summary(forecast_df, scenario_table)
    print("\n" + "=" * 60)
    print("  Done. See output/ for all results.")
    print("=" * 60)


def _print_summary(forecast_df: pd.DataFrame, scenario_df: pd.DataFrame) -> None:
    """Print a human-readable forecast summary to the console."""
    print("\n" + "─" * 60)
    print("  FORECAST SUMMARY")
    print("─" * 60)

    agg = forecast_df[forecast_df["level"] == "aggregate"]
    for _, row in agg.iterrows():
        days = int(row["forecast_period_days"])
        print(
            f"\n  {days:2d}-Day Outlook:"
            f"\n    Revenue (P10/P50/P90): "
            f"₹{row['revenue_p10']:>10,.0f} / ₹{row['revenue_p50']:>10,.0f} / ₹{row['revenue_p90']:>10,.0f}"
            f"\n    ROAS   (P10/P50/P90):  "
            f"{row['roas_p10']:>7.2f}x / {row['roas_p50']:>7.2f}x / {row['roas_p90']:>7.2f}x"
            f"\n    Budget input:           ₹{row['budget_input']:>10,.0f}"
        )

    if not scenario_df.empty:
        print("\n  30-Day Budget Scenarios (Aggregate P50 Revenue):")
        for _, row in scenario_df[scenario_df["forecast_period_days"] == 30].iterrows():
            print(
                f"    {row['scenario']:12s} ({row['budget_multiplier']:.0%} budget): "
                f"₹{row['revenue_p50']:>10,.0f} @ {row['roas_p50']:.2f}x ROAS"
            )


if __name__ == "__main__":
    main()

"""
Budget scenario simulation for e-commerce marketing forecasting.

Runs forecasts under Conservative / Current / Growth / Aggressive budget scenarios
and produces a consolidated scenario comparison table.
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Scenario definitions
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_SCENARIOS = {
    "conservative": 0.75,   # 75% of current 90d spend
    "current":      1.00,   # maintain current spend
    "growth":       1.25,   # 25% budget increase
    "aggressive":   1.50,   # 50% budget increase
}


def simulate_scenarios(
    forecaster,
    baseline_budgets: dict,
    forecast_days: int = 30,
    scenarios: dict = None,
) -> pd.DataFrame:
    """
    Run multiple budget scenarios and return combined forecast DataFrame.

    Args:
        forecaster:        Fitted EcommerceForecaster instance
        baseline_budgets:  {channel: recent_90d_spend}
        forecast_days:     Horizon in days (30, 60, or 90)
        scenarios:         {name: multiplier} — defaults to DEFAULT_SCENARIOS

    Returns:
        DataFrame with scenario, channel-level, and aggregate forecasts
    """
    if scenarios is None:
        scenarios = DEFAULT_SCENARIOS

    all_rows = []

    for scenario_name, multiplier in scenarios.items():
        scaled = {ch: b * multiplier * (forecast_days / 90)
                  for ch, b in baseline_budgets.items()}

        df = forecaster.predict(
            forecast_periods=[forecast_days],
            budget_inputs={ch: b * 90 / forecast_days for ch, b in scaled.items()},
        )

        df["scenario"] = scenario_name
        df["budget_multiplier"] = multiplier
        all_rows.append(df)

    return pd.concat(all_rows, ignore_index=True)


def scenario_summary_table(scenario_df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce a clean comparison table: one row per scenario × forecast period.
    Shows aggregate-level metrics only.
    """
    agg = scenario_df[scenario_df["level"] == "aggregate"].copy()

    return (
        agg[[
            "scenario", "budget_multiplier", "forecast_period_days",
            "budget_input", "revenue_p10", "revenue_p50", "revenue_p90",
            "roas_p10", "roas_p50", "roas_p90",
        ]]
        .sort_values(["forecast_period_days", "budget_multiplier"])
        .reset_index(drop=True)
    )


def incremental_roas_table(scenario_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute incremental revenue and ROAS between scenarios.
    Compares each scenario against 'current' as the baseline.
    """
    agg = scenario_df[scenario_df["level"] == "aggregate"].copy()

    results = []
    for days in agg["forecast_period_days"].unique():
        period_df = agg[agg["forecast_period_days"] == days]
        current_row = period_df[period_df["scenario"] == "current"]
        if current_row.empty:
            continue
        base_rev = float(current_row["revenue_p50"].values[0])
        base_spend = float(current_row["budget_input"].values[0])

        for _, row in period_df.iterrows():
            delta_rev = row["revenue_p50"] - base_rev
            delta_spend = row["budget_input"] - base_spend
            inc_roas = delta_rev / delta_spend if abs(delta_spend) > 0 else np.nan

            results.append({
                "scenario": row["scenario"],
                "forecast_period_days": days,
                "budget_vs_current": row["budget_input"] - base_spend,
                "incremental_revenue_p50": delta_rev,
                "incremental_roas": round(inc_roas, 2) if not np.isnan(inc_roas) else "baseline",
            })

    return pd.DataFrame(results)

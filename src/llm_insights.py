"""
LLM-assisted causal inference and forecast explanation.

Supports:
  - Anthropic Claude (ANTHROPIC_API_KEY)
  - OpenAI (OPENAI_API_KEY)
  - Demo mode (no key required — uses cached sample response)

Generates:
  - Causal narratives explaining forecast drivers
  - Anomaly flags and risk factors
  - Budget optimisation recommendations
  - Per-channel business insights
"""

import json
import os
import re

import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior digital marketing analyst and data scientist
specialising in e-commerce performance forecasting. Your role is to interpret
probabilistic revenue forecasts and provide clear, actionable causal explanations.

Guidelines:
- Be specific about drivers (channel performance, seasonality, budget efficiency)
- Quantify where possible (e.g. "Google Ads drives ~52% of forecast revenue")
- Flag genuine risks with concrete mitigation steps
- Keep language professional but accessible to marketing managers
- Structure as: Executive Summary → Channel Analysis → Risks & Opportunities → Recommendations
- Respond only with the analysis text, no JSON or code blocks"""


def _build_prompt(
    forecast_df: pd.DataFrame,
    weekly_summary: pd.DataFrame,
    baseline_budgets: dict,
) -> str:
    """Build the LLM analysis prompt from forecast and historical data."""

    # Aggregate rows only
    agg = forecast_df[forecast_df["level"] == "aggregate"]
    ch_level = forecast_df[forecast_df["level"] == "channel"]

    sections = []

    # ── Historical context ──
    if not weekly_summary.empty:
        lines = ["RECENT 90-DAY HISTORICAL PERFORMANCE:"]
        for _, row in weekly_summary.iterrows():
            lines.append(
                f"  {row['channel']}: Revenue ₹{row['total_revenue']:,.0f} | "
                f"Spend ₹{row['total_spend']:,.0f} | "
                f"Blended ROAS {row['blended_roas']:.2f}x | "
                f"Avg Weekly Revenue ₹{row['avg_weekly_revenue']:,.0f}"
            )
        sections.append("\n".join(lines))

    # ── Forecast summary ──
    lines = ["PROBABILISTIC REVENUE FORECAST (P10 / P50 / P90):"]
    for _, row in agg.iterrows():
        days = int(row["forecast_period_days"])
        lines.append(
            f"\n  {days}-Day Aggregate:"
            f"\n    Revenue: ₹{row['revenue_p10']:,.0f} – ₹{row['revenue_p50']:,.0f} – ₹{row['revenue_p90']:,.0f}"
            f"\n    ROAS:    {row['roas_p10']:.2f}x – {row['roas_p50']:.2f}x – {row['roas_p90']:.2f}x"
            f"\n    Budget:  ₹{row['budget_input']:,.0f}"
        )
    sections.append("\n".join(lines))

    # ── Channel breakdown ──
    if not ch_level.empty:
        lines = ["CHANNEL-LEVEL FORECAST (30-DAY, P50):"]
        ch_30 = ch_level[ch_level["forecast_period_days"] == 30]
        for _, row in ch_30.iterrows():
            lines.append(
                f"  {row['channel']}: ₹{row['revenue_p50']:,.0f} revenue "
                f"@ {row['roas_p50']:.2f}x ROAS (Budget: ₹{row['budget_input']:,.0f})"
            )
        sections.append("\n".join(lines))

    # ── Budget context ──
    if baseline_budgets:
        lines = ["CURRENT 90-DAY BASELINE BUDGETS:"]
        for ch, budget in baseline_budgets.items():
            lines.append(f"  {ch}: ₹{budget:,.0f}")
        sections.append("\n".join(lines))

    prompt = "\n\n".join(sections)
    prompt += (
        "\n\nBased on the above data, provide a comprehensive forecast analysis covering:\n"
        "1. Executive Summary (2-3 sentences on key forecast outlook)\n"
        "2. Channel Analysis (performance drivers for each channel)\n"
        "3. Seasonality & External Factors (what's likely driving the projections)\n"
        "4. Risks & Opportunities (with confidence levels)\n"
        "5. Budget Recommendations (which channels to prioritise and why)\n"
        "\nFocus on actionable insights a marketing manager can act on immediately."
    )

    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# LLM callers
# ─────────────────────────────────────────────────────────────────────────────


def _call_anthropic(prompt: str, api_key: str) -> str:
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text
    except Exception as e:
        print(f"  [LLM] Anthropic error: {e}")
        return None


def _call_openai(prompt: str, api_key: str) -> str:
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=1500,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"  [LLM] OpenAI error: {e}")
        return None


def _load_demo_response(demo_data_dir: str) -> str:
    """Load pre-cached demo LLM response for offline mode."""
    path = os.path.join(demo_data_dir, "sample_llm_response.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        return data.get("analysis", "")
    return _default_fallback()


def _default_fallback() -> str:
    return (
        "## Forecast Analysis (Demo Mode)\n\n"
        "### Executive Summary\n"
        "The 30-day blended revenue forecast projects moderate growth aligned with "
        "seasonal patterns. Paid search (Google Ads) remains the primary revenue driver "
        "at ~52% of total forecast, while Meta Ads contributes ~32% with higher ROAS "
        "variance.\n\n"
        "### Channel Analysis\n"
        "**Google Ads**: Brand campaigns continue to deliver highest ROAS (~7-8x). "
        "Non-brand and Shopping campaigns show stable performance with slight upward "
        "trend as quality scores mature.\n\n"
        "**Meta Ads**: Retargeting campaigns are the efficiency engine (5-6x ROAS) "
        "while prospecting maintains a healthy 2.5-3x range. Audience saturation "
        "risk is moderate.\n\n"
        "**Microsoft Ads**: Strong brand coverage at lower CPCs. Recommend incremental "
        "budget increase of 15-20% given under-penetration.\n\n"
        "### Risks & Opportunities\n"
        "- **Risk**: Q3 historically shows 10-15% softer ROAS — build in conservative "
        "P10 scenario as planning baseline.\n"
        "- **Opportunity**: Non-brand Google Ads shows improving Quality Scores — "
        "budget reallocation here could improve blended ROAS by 0.2-0.3x.\n\n"
        "### Budget Recommendations\n"
        "1. Maintain Google Ads brand budget; shift 10% of spend from display to PMAX\n"
        "2. Increase Microsoft Ads by ₹50K/month — high incremental ROAS\n"
        "3. Meta: Reduce prospecting in favour of retargeting pool expansion\n\n"
        "*Note: Set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env for live LLM analysis.*"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public interface
# ─────────────────────────────────────────────────────────────────────────────


def generate_insights(
    forecast_df: pd.DataFrame,
    weekly_summary: pd.DataFrame,
    baseline_budgets: dict,
    demo_data_dir: str = "demo-data",
) -> str:
    """
    Generate AI-assisted causal insights for the forecast.

    Tries Anthropic → OpenAI → demo response (in that order).

    Args:
        forecast_df:     Output from EcommerceForecaster.predict()
        weekly_summary:  Output from utils.summary_stats()
        baseline_budgets: {channel: total_90d_spend}
        demo_data_dir:   Path to directory with sample_llm_response.json

    Returns:
        Markdown-formatted analysis string
    """
    print("\n[LLM Insights] Generating AI-assisted causal analysis...")

    prompt = _build_prompt(forecast_df, weekly_summary, baseline_budgets)

    # Try Anthropic
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    if anthropic_key and anthropic_key != "YOUR_ANTHROPIC_API_KEY_HERE":
        print("  Using Anthropic Claude...")
        result = _call_anthropic(prompt, anthropic_key)
        if result:
            print("  ✓ Anthropic insights generated.")
            return result

    # Try OpenAI
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if openai_key and openai_key != "YOUR_OPENAI_API_KEY_HERE":
        print("  Using OpenAI...")
        result = _call_openai(prompt, openai_key)
        if result:
            print("  ✓ OpenAI insights generated.")
            return result

    # Fall back to demo
    print("  No API key found — using demo response. Set ANTHROPIC_API_KEY to enable live analysis.")
    return _load_demo_response(demo_data_dir)


def attach_insights_to_forecast(
    forecast_df: pd.DataFrame,
    insights_text: str,
) -> pd.DataFrame:
    """
    Attach a causal_insight column to the aggregate rows of the forecast.
    Campaign-level rows get a brief placeholder.
    """
    df = forecast_df.copy()
    df["causal_insight"] = ""

    # Summarise insight to one short sentence for non-aggregate rows
    first_line = insights_text.split("\n")[0].strip().replace("#", "").strip()
    if len(first_line) < 10:
        first_line = insights_text.split("\n")[2].strip() if len(insights_text.split("\n")) > 2 else "See ai_insights.txt for full analysis."

    summary = first_line[:200] + "..." if len(first_line) > 200 else first_line

    df.loc[df["level"] == "aggregate", "causal_insight"] = summary
    df.loc[df["level"] != "aggregate", "causal_insight"] = "See ai_insights.txt"

    return df

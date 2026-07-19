"""
Core probabilistic forecasting engine for e-commerce marketing.

Architecture:
    EcommerceForecaster
    └── ChannelForecaster  (one per channel: google_ads, meta_ads, ms_ads)
         ├── QuantileRegressor x3  (P10, P50, P90)
         ├── Fourier seasonality features (52-week cycle)
         ├── Budget elasticity model (log-log linear)
         └── Campaign proportional allocation

Usage:
    model = EcommerceForecaster()
    model.fit(weekly_features_df)
    forecasts = model.predict(forecast_periods=[30, 60, 90])
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor, LinearRegression
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

FORECAST_PERIODS = [30, 60, 90]
QUANTILES = [0.1, 0.5, 0.9]
QUANTILE_LABELS = {0.1: "p10", 0.5: "p50", 0.9: "p90"}


# ─────────────────────────────────────────────────────────────────────────────
# Feature helpers
# ─────────────────────────────────────────────────────────────────────────────


def make_fourier_features(week_of_year: np.ndarray, n_terms: int = 4) -> np.ndarray:
    """
    Annual Fourier features for a 52-week cycle.

    Each term adds sin + cos pair, so returns shape (n, 2*n_terms).
    n_terms=4 captures up to 13-week sub-cycles within the year.
    """
    feats = []
    for k in range(1, n_terms + 1):
        angle = 2 * np.pi * k * week_of_year / 52.0
        feats.append(np.sin(angle))
        feats.append(np.cos(angle))
    return np.column_stack(feats)


def build_feature_matrix(
    week_of_year: np.ndarray,
    trend: np.ndarray,
    log_spend: np.ndarray,
    n_fourier_terms: int = 4,
) -> np.ndarray:
    """Combine trend + Fourier + budget features into a single matrix."""
    fourier = make_fourier_features(week_of_year, n_fourier_terms)
    return np.column_stack(
        [trend.reshape(-1, 1), fourier, log_spend.reshape(-1, 1)]
    )


# ─────────────────────────────────────────────────────────────────────────────
# ChannelForecaster
# ─────────────────────────────────────────────────────────────────────────────


class ChannelForecaster:
    """
    Probabilistic revenue and ROAS forecaster for a single marketing channel.

    Model: Quantile regression with:
        - Linear trend component
        - Fourier annual seasonality (4 harmonics = 8 features)
        - Log(spend) budget effect
    """

    def __init__(self, channel: str, n_fourier_terms: int = 4):
        self.channel = channel
        self.n_fourier_terms = n_fourier_terms

        # Fitted attributes
        self.q_models: dict = {}          # quantile → QuantileRegressor
        self.scaler = StandardScaler()
        self.budget_elasticity: float = 1.0

        self.baseline_weekly_revenue: float = 0.0
        self.baseline_weekly_spend: float = 0.0
        self.baseline_roas: float = 2.0

        self.campaign_rev_share: dict = {}       # campaign_name → fraction
        self.campaign_type_rev_share: dict = {}  # campaign_type → fraction
        self.campaign_type_map: dict = {}        # campaign_name → campaign_type

        self.n_train_weeks: int = 0
        self.last_week_of_year: int = 1
        self.is_fitted: bool = False

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        weekly_df: pd.DataFrame,
        campaign_df: pd.DataFrame = None,
    ) -> "ChannelForecaster":
        """
        Fit the channel model on weekly aggregated channel data.

        Args:
            weekly_df: Columns: week_start, week_of_year, revenue, spend
            campaign_df: Campaign-level detail for allocation proportions
        """
        df = weekly_df.sort_values("week_start").reset_index(drop=True)
        n = len(df)

        # ── Baseline stats from recent 8 weeks ──
        recent = df.tail(min(8, n))
        self.baseline_weekly_revenue = float(recent["revenue"].mean())
        self.baseline_weekly_spend = float(recent["spend"].mean())
        total_r = recent["revenue"].sum()
        total_s = recent["spend"].sum()
        self.baseline_roas = (total_r / total_s) if total_s > 0 else 2.0
        self.last_week_of_year = int(df["week_of_year"].iloc[-1])
        self.n_train_weeks = n

        # ── Campaign allocation proportions ──
        if campaign_df is not None and not campaign_df.empty:
            total_rev = campaign_df["revenue"].sum()
            if total_rev > 0:
                by_camp = campaign_df.groupby("campaign_name")["revenue"].sum()
                self.campaign_rev_share = (by_camp / total_rev).to_dict()

                by_type = campaign_df.groupby("campaign_type")["revenue"].sum()
                self.campaign_type_rev_share = (by_type / total_rev).to_dict()

                # map campaign → type
                self.campaign_type_map = (
                    campaign_df.groupby("campaign_name")["campaign_type"]
                    .first()
                    .to_dict()
                )

        # ── Skip quantile models if too little data ──
        if n < 6:
            self.is_fitted = True
            return self

        # ── Build features ──
        woy = df["week_of_year"].values.astype(float)
        trend = np.linspace(0.0, 1.0, n)
        log_spend = np.log1p(df["spend"].values.astype(float))

        X = build_feature_matrix(woy, trend, log_spend, self.n_fourier_terms)
        X_scaled = self.scaler.fit_transform(X)
        y = df["revenue"].values.astype(float)

        # ── Quantile regression (P10, P50, P90) ──
        for q in QUANTILES:
            qr = QuantileRegressor(quantile=q, alpha=0.05, solver="highs")
            qr.fit(X_scaled, y)
            self.q_models[q] = qr

        # ── Budget elasticity via log-log regression ──
        log_rev = np.log1p(y)
        lr = LinearRegression()
        lr.fit(log_spend.reshape(-1, 1), log_rev)
        self.budget_elasticity = float(np.clip(lr.coef_[0], 0.3, 2.0))

        self.is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, forecast_days: int, future_spend: float = None) -> dict:
        """
        Generate probabilistic revenue/ROAS forecast.

        Args:
            forecast_days: 30, 60, or 90
            future_spend:  Total spend budget for the period (optional;
                           defaults to scaling from recent weekly baseline)

        Returns:
            {
              revenue: {p10, p50, p90},
              roas:    {p10, p50, p90},
              total_spend: float,
            }
        """
        if not self.is_fitted:
            raise RuntimeError(f"Channel {self.channel} not fitted.")

        n_weeks = int(np.ceil(forecast_days / 7))

        # ── Weekly spend ──
        if future_spend is not None:
            weekly_spend = future_spend / n_weeks
        else:
            weekly_spend = self.baseline_weekly_spend

        total_spend = weekly_spend * n_weeks

        # ── Simple baseline path (not enough history for model) ──
        if not self.q_models:
            base = self.baseline_weekly_revenue * n_weeks
            vol = 0.18
            rev = {"p10": base * (1 - vol), "p50": base, "p90": base * (1 + vol)}
            roas = {
                k: rev[k] / max(total_spend, 1.0) for k in ["p10", "p50", "p90"]
            }
            return {"revenue": rev, "roas": roas, "total_spend": total_spend}

        # ── Future week-of-year indices ──
        future_woy = np.array(
            [(self.last_week_of_year + i) % 52 + 1 for i in range(1, n_weeks + 1)],
            dtype=float,
        )

        # Trend continues slightly past training
        future_trend = np.linspace(1.0, 1.08, n_weeks)
        log_spend_arr = np.log1p(np.full(n_weeks, weekly_spend))

        X_future = build_feature_matrix(
            future_woy, future_trend, log_spend_arr, self.n_fourier_terms
        )
        X_future_scaled = self.scaler.transform(X_future)

        # ── Quantile predictions ──
        weekly_preds = {
            q: np.maximum(m.predict(X_future_scaled), 0.0)
            for q, m in self.q_models.items()
        }

        totals_raw = {q: float(preds.sum()) for q, preds in weekly_preds.items()}

        # Enforce monotonicity P10 ≤ P50 ≤ P90
        vals = sorted(totals_raw.values())
        rev = {"p10": vals[0], "p50": vals[1], "p90": vals[2]}

        # Apply budget elasticity adjustment
        if future_spend is not None and self.baseline_weekly_spend > 0:
            budget_ratio = weekly_spend / self.baseline_weekly_spend
            adjustment = budget_ratio ** self.budget_elasticity
            rev = {k: v * adjustment for k, v in rev.items()}

        # Clip negatives
        rev = {k: max(v, 0.0) for k, v in rev.items()}

        roas = {k: rev[k] / max(total_spend, 1.0) for k in rev}

        return {"revenue": rev, "roas": roas, "total_spend": total_spend}


# ─────────────────────────────────────────────────────────────────────────────
# EcommerceForecaster
# ─────────────────────────────────────────────────────────────────────────────


class EcommerceForecaster:
    """
    Probabilistic e-commerce revenue forecaster across marketing channels.

    Combines per-channel QuantileRegressor models into blended aggregate
    forecasts, with campaign-type and campaign-level revenue allocation.
    """

    def __init__(self, n_fourier_terms: int = 4):
        self.n_fourier_terms = n_fourier_terms
        self.channel_forecasters: dict[str, ChannelForecaster] = {}
        self.all_channels: list = []
        self.is_fitted: bool = False

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, features: pd.DataFrame) -> "EcommerceForecaster":
        """
        Fit all channel models from weekly feature data.

        Args:
            features: DataFrame with columns:
                week_start, week_of_year, channel, campaign_type,
                campaign_name, revenue, spend
        """
        print("[Forecaster] Fitting channel models...")

        # Aggregate to weekly channel level
        weekly = (
            features.groupby(["week_start", "week_of_year", "channel"])[
                ["revenue", "spend"]
            ]
            .sum()
            .reset_index()
        )

        self.all_channels = sorted(features["channel"].unique().tolist())

        for ch in self.all_channels:
            ch_weekly = weekly[weekly["channel"] == ch].copy()
            ch_campaigns = features[features["channel"] == ch].copy()

            cf = ChannelForecaster(ch, self.n_fourier_terms)
            cf.fit(ch_weekly, ch_campaigns)
            self.channel_forecasters[ch] = cf
            print(
                f"  ✓ {ch}: {len(ch_weekly)} weeks | "
                f"baseline ROAS {cf.baseline_roas:.2f}x"
            )

        self.is_fitted = True
        print(f"[Forecaster] Ready — {len(self.all_channels)} channel(s) fitted.")
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self,
        forecast_periods: list = None,
        budget_inputs: dict = None,
    ) -> pd.DataFrame:
        """
        Generate full probabilistic forecast output.

        Args:
            forecast_periods: List of day horizons, e.g. [30, 60, 90]
            budget_inputs: {channel: total_90d_budget_INR, ...}
                           If supplied, budgets are scaled per period.

        Returns:
            DataFrame with one row per (period × level × channel × campaign_type × campaign)
        """
        if not self.is_fitted:
            raise RuntimeError("Forecaster not fitted. Call fit() first.")

        if forecast_periods is None:
            forecast_periods = FORECAST_PERIODS

        rows = []

        for days in forecast_periods:
            channel_results: dict = {}

            # ── Per-channel forecast ──
            for ch, cf in self.channel_forecasters.items():
                if budget_inputs and ch in budget_inputs:
                    # Scale 90d budget to current period
                    future_spend = float(budget_inputs[ch]) * (days / 90)
                else:
                    future_spend = None

                result = cf.predict(days, future_spend=future_spend)
                channel_results[ch] = result

                rev = result["revenue"]
                roas_r = result["roas"]
                spend = result["total_spend"]

                # ── Channel row ──
                rows.append(
                    _row(days, "channel", ch, "all", "all", spend, rev, roas_r)
                )

                # ── Campaign-type rows ──
                for ctype, share in cf.campaign_type_rev_share.items():
                    rows.append(
                        _row(
                            days, "campaign_type", ch, ctype, "all",
                            spend * share,
                            _scale(rev, share),
                            roas_r,  # ROAS stays same (same efficiency assumption)
                        )
                    )

                # ── Campaign rows ──
                for camp, share in cf.campaign_rev_share.items():
                    ctype = cf.campaign_type_map.get(camp, "unknown")
                    rows.append(
                        _row(
                            days, "campaign", ch, ctype, camp,
                            spend * share,
                            _scale(rev, share),
                            roas_r,
                        )
                    )

            # ── Aggregate row ──
            agg_rev = {"p10": 0.0, "p50": 0.0, "p90": 0.0}
            agg_spend = 0.0
            for res in channel_results.values():
                for k in agg_rev:
                    agg_rev[k] += res["revenue"][k]
                agg_spend += res["total_spend"]

            agg_roas = {k: agg_rev[k] / max(agg_spend, 1.0) for k in agg_rev}
            rows.append(
                _row(days, "aggregate", "all", "all", "all", agg_spend, agg_rev, agg_roas)
            )

        df = pd.DataFrame(rows)

        # Sort cleanly
        level_order = {"aggregate": 0, "channel": 1, "campaign_type": 2, "campaign": 3}
        df["_sort"] = df["level"].map(level_order)
        df = (
            df.sort_values(["forecast_period_days", "_sort", "channel", "campaign_type"])
            .drop(columns=["_sort"])
            .reset_index(drop=True)
        )
        return df


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _row(
    days: int,
    level: str,
    channel: str,
    campaign_type: str,
    campaign_name: str,
    spend: float,
    rev: dict,
    roas: dict,
) -> dict:
    return {
        "forecast_period_days": days,
        "level": level,
        "channel": channel,
        "campaign_type": campaign_type,
        "campaign_name": campaign_name,
        "budget_input": round(spend, 2),
        "revenue_p10": round(rev["p10"], 2),
        "revenue_p50": round(rev["p50"], 2),
        "revenue_p90": round(rev["p90"], 2),
        "roas_p10": round(roas["p10"], 3),
        "roas_p50": round(roas["p50"], 3),
        "roas_p90": round(roas["p90"], 3),
    }


def _scale(rev: dict, share: float) -> dict:
    return {k: v * share for k, v in rev.items()}

"""
Training pipeline — fits EcommerceForecaster on sample data and saves to pickle.

Run this once to generate pickle/model.pkl:
    python scripts/train_and_save.py
    OR
    python src/train.py --data-dir ./data --model-out ./pickle/model.pkl
"""

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forecaster import EcommerceForecaster
from utils import load_all_data, to_weekly


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and save the forecasting model")
    p.add_argument("--data-dir", default="./data", help="Directory with training CSVs")
    p.add_argument("--model-out", default="./pickle/model.pkl", help="Output model pickle path")
    p.add_argument("--fourier-terms", type=int, default=4, help="Fourier harmonics (default: 4)")
    return p.parse_args()


def train(data_dir: str, n_fourier_terms: int = 4) -> EcommerceForecaster:
    """Load data, fit and return EcommerceForecaster."""
    print("\n[Train] Loading data...")
    data = load_all_data(data_dir)
    ads_df = data["ads"]

    print("\n[Train] Aggregating to weekly level...")
    weekly = to_weekly(ads_df)
    print(f"  Weeks: {weekly['week_start'].nunique()} | Channels: {sorted(weekly['channel'].unique().tolist())}")

    print("\n[Train] Fitting EcommerceForecaster...")
    model = EcommerceForecaster(n_fourier_terms=n_fourier_terms)
    model.fit(weekly)

    return model


def save_model(model: EcommerceForecaster, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_kb = os.path.getsize(path) / 1024
    print(f"\n[Train] Model saved → {path} ({size_kb:.1f} KB)")


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  AIgnition 3.0 — Model Training")
    print("=" * 60)

    model = train(args.data_dir, args.fourier_terms)
    save_model(model, args.model_out)

    print("\n[Train] Training complete.")
    print(f"  Channels fitted: {list(model.channel_forecasters.keys())}")
    for ch, cf in model.channel_forecasters.items():
        print(
            f"    {ch}: {cf.n_train_weeks} training weeks | "
            f"baseline ROAS {cf.baseline_roas:.2f}x | "
            f"budget elasticity {cf.budget_elasticity:.2f}"
        )


if __name__ == "__main__":
    main()

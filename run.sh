#!/usr/bin/env bash
# AIgnition 3.0 — NetElixir Hackathon Submission
# Usage: ./run.sh [DATA_DIR] [MODEL_PATH] [OUTPUT_PATH]
# Example (pipeline): ./run.sh ./data ./pickle/model.pkl ./output/predictions.csv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

echo "============================================================"
echo "  AIgnition 3.0 — Revenue Forecasting Pipeline"
echo "  DATA_DIR:    $DATA_DIR"
echo "  MODEL_PATH:  $MODEL_PATH"
echo "  OUTPUT_PATH: $OUTPUT_PATH"
echo "============================================================"

mkdir -p "$(dirname "$OUTPUT_PATH")"

# Step 1: Feature generation
echo ""
echo "[Step 1/2] Generating features from $DATA_DIR ..."
python3 src/generate_features.py \
    --data-dir "$DATA_DIR" \
    --out features.parquet

# Step 2: Predict (--skip-llm: no network calls at test time)
echo ""
echo "[Step 2/2] Generating probabilistic forecasts ..."
python3 src/predict.py \
    --features features.parquet \
    --model    "$MODEL_PATH" \
    --output   "$OUTPUT_PATH" \
    --skip-llm

echo ""
echo "Done. Predictions written to $OUTPUT_PATH"

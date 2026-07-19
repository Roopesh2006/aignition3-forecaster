# AIgnition 3.0 — Probabilistic E-Commerce Revenue Forecaster

**Python version: 3.12**

Multi-channel paid media forecasting engine producing P10/P50/P90 revenue and ROAS predictions across 30/60/90-day horizons, with budget scenario simulation and LLM-assisted causal insights.

## Architecture

```
Raw CSVs (Google/Meta/MS Ads, GA4, Shopify)
    │
    ▼ generate_features.py
features.parquet + baseline_budgets.parquet
    │
    ▼ predict.py  (loads pickle/model.pkl)
output/predictions.csv      ← main forecast
output/scenarios.csv        ← Conservative/Current/Growth/Aggressive
output/incremental_roas.csv ← ∆Revenue per ∆Budget
output/ai_insights.txt      ← LLM causal narrative (if API key set)
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Set API key for live LLM insights
```bash
cp .env.example .env
# Edit .env — add ANTHROPIC_API_KEY or OPENAI_API_KEY
# Leave blank for demo mode (cached response used)
```

### 3. Add your data
Place CSVs in `./data/`. Supported filenames:
- `google_ads.csv` — columns: date, campaign_name, campaign_type, spend, revenue, impressions, clicks, conversions
- `meta_ads.csv` — same schema
- `ms_ads.csv` — same schema
- `ga4_sessions.csv` — date, source, medium, sessions, transactions, revenue
- `shopify_orders.csv` — date, orders, aov, revenue

**No data yet?** Use the included sample data (already in `./data/`):
```bash
python scripts/generate_sample_data.py --out-dir ./data
```

### 4. Run the full pipeline
```bash
# No-args (uses defaults):
bash run.sh

# Explicit (pipeline form — same as NetElixir test runner):
./run.sh ./data ./pickle/model.pkl ./output/predictions.csv
```

Outputs appear in `./output/`.

### 5. Custom budgets
```bash
bash run.sh --budgets '{"google_ads": 150000, "meta_ads": 90000, "ms_ads": 50000}'
```

---

## Manual step-by-step

```bash
# Step 1: Extract features
python src/generate_features.py --data-dir ./data --out features.parquet

# Step 2: Train model (creates pickle/model.pkl)
python src/train.py --data-dir ./data --model-out ./pickle/model.pkl

# Step 3: Forecast
python src/predict.py \
    --features features.parquet \
    --model    ./pickle/model.pkl \
    --output   ./output/predictions.csv \
    --periods  30,60,90

# Skip LLM (demo mode):
python src/predict.py --features features.parquet --model ./pickle/model.pkl \
    --output ./output/predictions.csv --skip-llm
```

---

## Output schema (`predictions.csv`)

| Column | Description |
|---|---|
| `forecast_period_days` | 30, 60, or 90 |
| `level` | aggregate / channel / campaign_type / campaign |
| `channel` | google_ads / meta_ads / ms_ads / all |
| `campaign_type` | brand / non_brand / shopping / retargeting / etc. |
| `campaign_name` | individual campaign |
| `budget_input` | spend assumed for the period |
| `revenue_p10/p50/p90` | probabilistic revenue bounds |
| `roas_p10/p50/p90` | ROAS bounds |
| `causal_insight` | LLM summary (aggregate rows only) |

---

## Model details

- **ChannelForecaster per channel** — QuantileRegressor (P10/P50/P90)
- **Features:** linear trend + 8 Fourier terms (4 harmonics × 52-week cycle) + log(spend)
- **Budget elasticity:** log-log regression, clipped to [0.3, 2.0]
- **Campaign allocation:** proportional revenue shares from training data
- **Minimum training data:** 6 weeks per channel

---

## Project structure

```
aignition3/
├── run.sh                    ← one-command pipeline
├── requirements.txt
├── .env.example
├── README.md
├── src/
│   ├── forecaster.py         ← EcommerceForecaster + ChannelForecaster
│   ├── utils.py              ← data loading + weekly aggregation
│   ├── generate_features.py  ← Step 1: raw CSV → parquet
│   ├── train.py              ← Step 2: fit + pickle model
│   ├── predict.py            ← Step 3: forecast + scenarios + LLM
│   ├── budget_simulator.py   ← scenario engine
│   └── llm_insights.py       ← Anthropic/OpenAI/demo fallback
├── scripts/
│   ├── train_and_save.py     ← convenience wrapper
│   └── generate_sample_data.py
├── data/                     ← input CSVs
├── pickle/
│   └── model.pkl             ← pre-trained model
├── output/                   ← forecast outputs
└── demo-data/
    └── sample_llm_response.json  ← cached LLM response (offline demo)
```

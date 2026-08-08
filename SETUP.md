# CABG Discharge Readiness Dashboard — Setup

## Prerequisites
- Python 3.9+
- MySQL 8.0+ running locally

## Steps

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the synthetic dataset
```bash
python pipeline/generate_data.py
```
This creates `patients.csv` (3,050 patients — 3,000 historical + 50 active, across 8 archetypes) and `daily_vitals.csv` (~27,000 rows). Age distribution: 45–54 (15%), 55–64 (35%), 65–74 (30%), 75+ (20%).

### 3. Set up MySQL database
```bash
mysql -u root -p < schema.sql
```
Creates the `cabg_patients` database with `patients` and `daily_vitals` tables.

### 4. Load data into MySQL
```bash
python pipeline/load_data.py --host localhost --user root --password YOUR_PASSWORD --database cabg_patients
```

### 5. Train the XGBoost models
```bash
python pipeline/train_models.py
```
Trains 5 binary classification models (discharge readiness, 30-day readmission, AF, AKI, SSI) using gradient-boosted decision trees. Outputs saved to `models/`. Uses patient-level 80/20 train/test split to prevent data leakage.

### 6. Configure Streamlit secrets
```bash
mkdir -p .streamlit
cp secrets_template.toml .streamlit/secrets.toml
# Edit .streamlit/secrets.toml with your MySQL password
```

### 7. Run the dashboard
```bash
streamlit run app.py
```
Opens at http://localhost:8501

## Project structure

```
├── app.py                  # Dashboard orchestrator — layout and section ordering
├── config.py               # Central config: thresholds, colors, chart definitions
├── database.py             # MySQL connection management and cached queries
├── components.py           # Reusable Streamlit UI blocks (HTML/CSS rendering)
├── charts.py               # Plotly chart builders with normal/percentile bands
├── clinical_logic.py       # Discharge criteria, alerts, projected discharge, risk scores
├── predictions.py          # XGBoost inference + TreeSHAP explanations
├── feature_engineering.py  # 117-feature pipeline (static + temporal + composite)
├── schema.sql              # MySQL DDL (cabg_patients database)
├── requirements.txt        # Python dependencies
├── SETUP.md                # This file
├── models/                 # Trained XGBoost model files (JSON)
│   ├── discharge_readiness.json
│   ├── readmitted_30d.json
│   ├── had_af_complication.json
│   ├── had_aki_complication.json
│   ├── had_ssi_complication.json
│   └── feature_columns.json
└── pipeline/               # Data generation and training scripts
    ├── generate_data.py    # Synthetic data: 3,050 patients, 8 archetypes
    ├── load_data.py        # CSV → MySQL loader
    └── train_models.py     # Model training with evaluation metrics
```

## Architecture

### Prediction system
The dashboard uses 5 XGBoost gradient-boosted decision tree models for binary classification. The primary discharge readiness model predicts a forward-looking `ready_within_2d` label — for each vitals row at day D, the label is 1 if `discharge_day - D ≤ 2`.

The displayed discharge readiness score blends two signals: `criteria_pct * 0.6 + model_pct * 0.4`, where `criteria_pct` is the percentage of 14 clinical criteria currently met, and `model_pct` is the model's predicted probability.

Readiness labels: **Ready** (score ≥ 75 AND ≥ 13/14 criteria met), **Borderline** (score ≥ 50), **Not ready** (score < 50).

### Explanations
SHAP explanations use XGBoost's native `pred_contribs` (built-in TreeSHAP), not the external SHAP library. This avoids the compatibility issues between the SHAP library and XGBoost ≥ 2.0.

### Feature engineering
117 features per patient-day row: 7 static patient features, 16 raw vitals, 72 temporal features (deltas, rolling means, slopes, min/max), 6 binary flag features, 2 special streaks, and 14 composite features (criteria counts + distance-to-threshold).

### Projected discharge
Per-criterion linear extrapolation with a 7-day cap. Met-ratio scaling compresses the cap: ≥ 85% criteria met → cap 3 days, ≥ 70% → cap 5 days.

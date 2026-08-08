"""
retrain.py — Retrain all 5 XGBoost models from the MySQL database.

Unlike pipeline/train_models.py (which reads CSVs), this pulls all historical
patients directly from the database — including patients discharged via the
dashboard. This means models improve as more patients flow through the system.

Can be run standalone:
    python retrain.py

Or called from the Streamlit dashboard via the "Retrain Models" button.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from io import StringIO
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from feature_engineering import build_features, get_feature_columns

MODELS_DIR = os.path.join(ROOT_DIR, "models")
RANDOM_STATE = 42
TEST_SIZE = 0.2


def _get_engine(host="localhost", user="root", password="", database="cabg_patients"):
    """Build a SQLAlchemy engine (standalone mode)."""
    url = f"mysql+mysqlconnector://{user}:{password}@{host}/{database}"
    return create_engine(url, pool_pre_ping=True)


def load_training_data(engine):
    """Pull historical patients and their vitals from the database."""
    patients = pd.read_sql(
        "SELECT * FROM patients WHERE status = 'historical' ORDER BY patient_id",
        engine,
    )
    vitals = pd.read_sql(
        "SELECT v.* FROM daily_vitals v "
        "JOIN patients p ON v.patient_id = p.patient_id "
        "WHERE p.status = 'historical' "
        "ORDER BY v.patient_id, v.post_op_day",
        engine,
    )
    return patients, vitals


def _train_one(name, X_train, y_train, X_test, y_test, n_estimators=200, max_depth=6):
    """Train a single XGBoost model and return (model, metrics_dict)."""
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_weight = neg / pos if pos > 0 else 1

    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba) if len(set(y_test)) > 1 else 0.0
    f1 = f1_score(y_test, (y_proba >= 0.5).astype(int), zero_division=0)

    return model, {"name": name, "auc": round(auc, 4), "f1": round(f1, 4),
                   "train_samples": len(X_train), "test_samples": len(X_test),
                   "positive_rate": round(pos / (pos + neg) * 100, 1) if (pos + neg) > 0 else 0}


def retrain_all(engine, log_fn=print):
    """
    Retrain all 5 models from the database.

    Args:
        engine: SQLAlchemy engine (or None to use Streamlit's cached engine)
        log_fn: callable for progress messages (print or st.write)

    Returns:
        dict with 'success' bool, 'metrics' list, 'total_patients' int, 'message' str
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── Load data ───────────────────────────────────────────────────────────
    log_fn("Loading historical patients from database...")
    patients, vitals = load_training_data(engine)

    if len(patients) < 20:
        return {"success": False, "message": f"Only {len(patients)} historical patients — need at least 20 for training."}

    log_fn(f"Found {len(patients)} historical patients, {len(vitals)} vitals rows")

    # ── Feature engineering ─────────────────────────────────────────────────
    log_fn("Building features...")
    features_df = build_features(patients, vitals)
    feature_cols = get_feature_columns()

    # ── Train/test split (patient-level) ────────────────────────────────────
    train_ids, test_ids = train_test_split(
        patients["patient_id"].values,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_mask = features_df["patient_id"].isin(train_ids)
    test_mask = features_df["patient_id"].isin(test_ids)

    metrics = []

    # ── Model 1: Discharge readiness ────────────────────────────────────────
    log_fn("Training discharge readiness model...")
    label_col = "ready_within_2d" if "ready_within_2d" in features_df.columns else "discharge_ready"
    model, m = _train_one(
        "Discharge Readiness",
        features_df.loc[train_mask, feature_cols], features_df.loc[train_mask, label_col],
        features_df.loc[test_mask, feature_cols], features_df.loc[test_mask, label_col],
        n_estimators=200, max_depth=6,
    )
    model.save_model(os.path.join(MODELS_DIR, "discharge_readiness.json"))
    metrics.append(m)

    # ── Models 2–5: Outcome models ──────────────────────────────────────────
    last_day = features_df.groupby("patient_id").tail(1).copy()

    for display_name, label_col in [
        ("30-Day Readmission", "readmitted_30d"),
        ("AF Complication", "had_af_complication"),
        ("AKI Complication", "had_aki_complication"),
        ("SSI Complication", "had_ssi_complication"),
    ]:
        log_fn(f"Training {display_name.lower()} model...")
        labels = patients[["patient_id", label_col]].dropna(subset=[label_col])
        merged = last_day.merge(labels, on="patient_id", how="inner")

        t_mask = merged["patient_id"].isin(train_ids)
        e_mask = merged["patient_id"].isin(test_ids)

        model, m = _train_one(
            display_name,
            merged.loc[t_mask, feature_cols], merged.loc[t_mask, label_col].astype(int),
            merged.loc[e_mask, feature_cols], merged.loc[e_mask, label_col].astype(int),
            n_estimators=150, max_depth=5,
        )
        model.save_model(os.path.join(MODELS_DIR, f"{label_col}.json"))
        metrics.append(m)

    # ── Save feature columns ────────────────────────────────────────────────
    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f)

    log_fn("All 5 models retrained successfully.")

    return {
        "success": True,
        "total_patients": len(patients),
        "metrics": metrics,
        "message": f"Retrained on {len(patients)} historical patients.",
    }


# ── Standalone CLI ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Retrain models from MySQL database")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--user", default="root")
    parser.add_argument("--password", default="")
    parser.add_argument("--database", default="cabg_patients")
    args = parser.parse_args()

    engine = _get_engine(args.host, args.user, args.password, args.database)
    result = retrain_all(engine)

    if result["success"]:
        print(f"\n{'='*50}")
        print(f"  Retrained on {result['total_patients']} patients")
        print(f"{'='*50}")
        for m in result["metrics"]:
            print(f"  {m['name']:.<30} AUC={m['auc']:.4f}  F1={m['f1']:.4f}")
    else:
        print(f"FAILED: {result['message']}")

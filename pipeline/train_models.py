"""
train_models.py — Train all 5 XGBoost models from CSV data.

Models trained:
    1. discharge_readiness  — per-day binary: is this patient discharge-ready today?
    2. readmission_30d      — per-patient binary: will they be readmitted within 30 days?
    3. af_complication       — per-patient binary: will they develop new-onset AF?
    4. aki_complication      — per-patient binary: will they develop AKI?
    5. ssi_complication      — per-patient binary: will they develop SSI?

Splitting strategy:
    - Split by patient_id (80/20) to prevent data leakage
    - Discharge model trains on ALL daily rows from training patients
    - Complication/readmission models train on ONE row per patient (discharge-day snapshot)

Output:
    - models/discharge_readiness.json
    - models/readmission_30d.json
    - models/af_complication.json
    - models/aki_complication.json
    - models/ssi_complication.json

Usage:
    python pipeline/train_models.py  (from project root)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

# Add parent directory to path for imports
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from feature_engineering import build_features, get_feature_columns

MODELS_DIR = os.path.join(ROOT_DIR, "models")
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data():
    """Load CSVs and return patients + vitals DataFrames."""
    patients = pd.read_csv(os.path.join(ROOT_DIR, "patients.csv"))
    vitals = pd.read_csv(os.path.join(ROOT_DIR, "daily_vitals.csv"))
    return patients, vitals


def split_patients(patients, test_size=TEST_SIZE):
    """
    Split historical patient IDs into train/test sets.
    Split is at the patient level — all days for a patient go into
    the same set.
    """
    hist = patients[patients["status"] == "historical"]
    train_ids, test_ids = train_test_split(
        hist["patient_id"].values,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )
    return train_ids, test_ids


def print_metrics(name, y_true, y_pred_proba, threshold=0.5):
    """Print evaluation metrics for a binary classifier."""
    y_pred = (y_pred_proba >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_pred_proba)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  AUC:       {auc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  Confusion matrix:")
    print(f"    TN={cm[0,0]:>5}  FP={cm[0,1]:>5}")
    print(f"    FN={cm[1,0]:>5}  TP={cm[1,1]:>5}")
    print(f"  Test samples: {len(y_true)} ({y_true.sum()} positive, "
          f"{len(y_true) - y_true.sum()} negative)")


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 1: DISCHARGE READINESS (per-day prediction)
# ═══════════════════════════════════════════════════════════════════════════════

def train_discharge_model(features_df, train_ids, test_ids, feature_cols):
    """
    Train the discharge readiness model using the forward-looking label
    (ready_within_2d) instead of the deterministic current-state label.
    This gives the model trajectory signal — a patient trending toward
    readiness will score higher even before all 14 criteria are met.
    """
    print("\n" + "="*60)
    print("  TRAINING: Discharge Readiness Model (forward-looking)")
    print("="*60)

    # Use ready_within_2d as training target (forward-looking label)
    label_col = "ready_within_2d" if "ready_within_2d" in features_df.columns else "discharge_ready"
    print(f"  Training label: {label_col}")

    train_mask = features_df["patient_id"].isin(train_ids)
    test_mask = features_df["patient_id"].isin(test_ids)

    X_train = features_df.loc[train_mask, feature_cols]
    y_train = features_df.loc[train_mask, label_col]
    X_test = features_df.loc[test_mask, feature_cols]
    y_test = features_df.loc[test_mask, label_col]

    print(f"  Train: {len(X_train)} rows ({y_train.sum()} positive)")
    print(f"  Test:  {len(X_test)} rows ({y_test.sum()} positive)")

    # Class imbalance: discharge_ready is ~11%, so set scale_pos_weight
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / pos_count if pos_count > 0 else 1

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,

    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_proba = model.predict_proba(X_test)[:, 1]
    print_metrics("Discharge Readiness", y_test.values, y_proba)

    # Save
    path = os.path.join(MODELS_DIR, "discharge_readiness.json")
    model.save_model(path)
    print(f"  Saved: {path}")

    return model


# ═══════════════════════════════════════════════════════════════════════════════
# MODELS 2–5: OUTCOME MODELS (per-patient prediction)
# ═══════════════════════════════════════════════════════════════════════════════

def train_outcome_model(
    name,
    label_col,
    features_df,
    patients_df,
    train_ids,
    test_ids,
    feature_cols,
):
    """
    Train a per-patient outcome model (readmission, AF, AKI, SSI).

    Uses the LAST day of each patient's stay as the feature snapshot —
    this represents the clinical state at/near discharge, which is
    when these predictions matter most.
    """
    print(f"\n{'='*60}")
    print(f"  TRAINING: {name}")
    print(f"{'='*60}")

    # Get last-day features for each historical patient
    last_day = features_df.groupby("patient_id").tail(1).copy()

    # Merge outcome labels from patients table
    labels = patients_df[["patient_id", label_col]].dropna(subset=[label_col])
    last_day = last_day.merge(labels, on="patient_id", how="inner")

    train_mask = last_day["patient_id"].isin(train_ids)
    test_mask = last_day["patient_id"].isin(test_ids)

    X_train = last_day.loc[train_mask, feature_cols]
    y_train = last_day.loc[train_mask, label_col].astype(int)
    X_test = last_day.loc[test_mask, feature_cols]
    y_test = last_day.loc[test_mask, label_col].astype(int)

    print(f"  Train: {len(X_train)} patients ({y_train.sum()} positive)")
    print(f"  Test:  {len(X_test)} patients ({y_test.sum()} positive)")

    # Handle class imbalance
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / pos_count if pos_count > 0 else 1

    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,

    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_proba = model.predict_proba(X_test)[:, 1]
    print_metrics(name, y_test.values, y_proba)

    # Save
    filename = label_col + ".json"
    path = os.path.join(MODELS_DIR, filename)
    model.save_model(path)
    print(f"  Saved: {path}")

    return model


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading data...")
    patients, vitals = load_data()

    # Only use historical patients for training
    hist_patients = patients[patients["status"] == "historical"]
    hist_vitals = vitals[vitals["patient_id"].isin(hist_patients["patient_id"])]

    print(f"Historical patients: {len(hist_patients)}")
    print(f"Historical vitals rows: {len(hist_vitals)}")

    print("\nBuilding features...")
    features_df = build_features(hist_patients, hist_vitals)
    feature_cols = get_feature_columns()
    print(f"Feature matrix: {features_df.shape[0]} rows x {len(feature_cols)} features")

    # Patient-level train/test split
    train_ids, test_ids = split_patients(patients)
    print(f"\nTrain patients: {len(train_ids)}, Test patients: {len(test_ids)}")

    # Save feature column order (needed by predictions.py at inference time)
    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f)

    # ── Train all 5 models ───────────────────────────────────────────────────

    # Model 1: Discharge readiness
    train_discharge_model(features_df, train_ids, test_ids, feature_cols)

    # Model 2: 30-day readmission
    train_outcome_model(
        "30-Day Readmission", "readmitted_30d",
        features_df, hist_patients, train_ids, test_ids, feature_cols,
    )

    # Model 3: AF complication
    train_outcome_model(
        "AF Complication", "had_af_complication",
        features_df, hist_patients, train_ids, test_ids, feature_cols,
    )

    # Model 4: AKI complication
    train_outcome_model(
        "AKI Complication", "had_aki_complication",
        features_df, hist_patients, train_ids, test_ids, feature_cols,
    )

    # Model 5: SSI complication
    train_outcome_model(
        "SSI Complication", "had_ssi_complication",
        features_df, hist_patients, train_ids, test_ids, feature_cols,
    )

    print(f"\n{'='*60}")
    print(f"  All 5 models trained and saved to {MODELS_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

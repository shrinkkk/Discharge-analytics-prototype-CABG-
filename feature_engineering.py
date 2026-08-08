"""
feature_engineering.py — Temporal feature engineering for XGBoost models.

Transforms raw patient demographics + daily vitals into model-ready features.
Used by both the training pipeline and live inference in the dashboard.

No Streamlit imports — this module is pure pandas/numpy, testable independently.

Feature categories:
    A. Static patient features (age, gender, comorbidities)
    B. Current-day raw values (all 15 metrics + post_op_day)
    C. Temporal features (deltas, rolling stats, slopes, streaks)
    D. Composite features (criteria met, distance to thresholds)

Total: ~120 features per patient-day row.
"""

import pandas as pd
import numpy as np
from config import DISCHARGE_CRITERIA


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

# Continuous metrics for temporal feature engineering
CONTINUOUS_METRICS = [
    "heart_rate", "bp_systolic", "bp_diastolic", "temperature", "spo2",
    "wbc", "creatinine", "hemoglobin", "pain_score", "mobility_score",
    "urine_output", "chest_tube_output",
]

# Binary flags for streak counting
BINARY_FLAGS = ["af_active", "supplemental_o2", "iv_medications"]

# Threshold targets for distance features (metric -> (target_val, direction))
# direction: "below" means lower is better, "above" means higher is better,
# "range" means within a range is best
THRESHOLD_TARGETS = {
    "heart_rate":        {"type": "range", "low": 60, "high": 100},
    "bp_systolic":       {"type": "range", "low": 100, "high": 140},
    "bp_diastolic":      {"type": "range", "low": 60, "high": 90},
    "temperature":       {"type": "below", "threshold": 99.5},
    "spo2":              {"type": "above", "threshold": 95},
    "wbc":               {"type": "range", "low": 4, "high": 11},
    "creatinine":        {"type": "below", "threshold": 1.3},
    "hemoglobin":        {"type": "above", "threshold": 8.5},
    "pain_score":        {"type": "below", "threshold": 4},
    "mobility_score":    {"type": "above", "threshold": 5},
    "urine_output":      {"type": "above", "threshold": 800},
    "chest_tube_output": {"type": "below", "threshold": 20},
}


# ═══════════════════════════════════════════════════════════════════════════════
# A. STATIC PATIENT FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def build_static_features(patients_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract static features from the patients table.

    Input: patients DataFrame with columns [patient_id, age, gender, comorbidities]
    Output: DataFrame with columns [patient_id, age, is_male, comorbidity_count,
            has_diabetes, has_hypertension, has_copd, has_ckd]
    """
    df = patients_df[["patient_id", "age"]].copy()

    df["is_male"] = (patients_df["gender"] == "Male").astype(int)

    comorb = patients_df["comorbidities"].fillna("None").astype(str)
    df["comorbidity_count"] = comorb.apply(
        lambda x: 0 if x == "None" else x.count(";") + 1
    )
    df["has_diabetes"] = comorb.str.contains("Diabetes", case=False).astype(int)
    df["has_hypertension"] = comorb.str.contains("Hypertension", case=False).astype(int)
    df["has_copd"] = comorb.str.contains("COPD", case=False).astype(int)
    df["has_ckd"] = comorb.str.contains("CKD", case=False).astype(int)

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# C. TEMPORAL FEATURES (per-patient, computed over the vitals time series)
# ═══════════════════════════════════════════════════════════════════════════════

def _add_temporal_features_for_patient(vitals: pd.DataFrame) -> pd.DataFrame:
    """
    Add temporal features for a single patient's vitals DataFrame.
    Assumes vitals is sorted by post_op_day and belongs to one patient.

    Features per continuous metric:
        - {metric}_delta_1d:       change from yesterday
        - {metric}_rolling_mean_2d: 2-day rolling mean
        - {metric}_rolling_mean_3d: 3-day rolling mean
        - {metric}_slope_3d:       linear trend slope over last 3 days
        - {metric}_min_3d:         minimum in last 3 days
        - {metric}_max_3d:         maximum in last 3 days

    Features per binary flag:
        - {flag}_consecutive_off:  consecutive days where flag == 0 (ending today)
        - {flag}_days_on_total:    cumulative days with flag == 1
    """
    df = vitals.copy()

    # ── Continuous metric temporal features ──────────────────────────────────
    for metric in CONTINUOUS_METRICS:
        col = df[metric]

        # Delta from yesterday
        df[f"{metric}_delta_1d"] = col.diff(1).fillna(0)

        # Rolling means
        df[f"{metric}_rolling_mean_2d"] = col.rolling(2, min_periods=1).mean()
        df[f"{metric}_rolling_mean_3d"] = col.rolling(3, min_periods=1).mean()

        # Rolling min/max over 3-day window
        df[f"{metric}_min_3d"] = col.rolling(3, min_periods=1).min()
        df[f"{metric}_max_3d"] = col.rolling(3, min_periods=1).max()

        # 3-day linear slope (rate of change)
        # Vectorized: slope over 3-point window = regression coefficient
        # For window [y0, y1, y2] with x=[0,1,2]: slope = (y2 - y0) / 2
        # This is the OLS slope for evenly spaced x with n=3
        shifted_0 = col.shift(2)
        shifted_1 = col.shift(1)
        # n=3 OLS slope: (1*y2 + 0*y1 - 1*y0) / (0+1+4 - (0+1+2)^2/3) = (y2-y0)/2
        slope_3 = (col - shifted_0) / 2.0
        # Fallback for first 2 rows
        slope_2 = col.diff(1)  # simple 2-point slope
        df[f"{metric}_slope_3d"] = slope_3.fillna(slope_2).fillna(0)

    # ── Binary flag features ─────────────────────────────────────────────────
    for flag in BINARY_FLAGS:
        col = df[flag].values

        # Consecutive days OFF (flag == 0) ending at current row
        streaks = []
        current_streak = 0
        for val in col:
            if val == 0:
                current_streak += 1
            else:
                current_streak = 0
            streaks.append(current_streak)
        df[f"{flag}_consecutive_off"] = streaks

        # Cumulative days ON
        df[f"{flag}_days_on_total"] = np.cumsum(col)

    # ── Temperature-specific: afebrile streak ────────────────────────────────
    temps = df["temperature"].values
    afebrile_streak = []
    streak = 0
    for t in temps:
        if t < 99.5:
            streak += 1
        else:
            streak = 0
        afebrile_streak.append(streak)
    df["afebrile_streak_days"] = afebrile_streak

    # ── Creatinine-specific: improving flag ──────────────────────────────────
    cr_vals = df["creatinine"].values
    cr_improving = [0]
    for i in range(1, len(cr_vals)):
        cr_improving.append(1 if cr_vals[i] <= cr_vals[i-1] else 0)
    df["creatinine_improving"] = cr_improving

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# D. COMPOSITE FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def _add_composite_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add composite features that combine multiple metrics.
    Operates on the full DataFrame (all patients, after temporal features).
    Uses pd.concat to avoid PerformanceWarning from column-by-column insertion.
    """
    new_cols = {}

    # ── Criteria met count ───────────────────────────────────────────────────
    criteria_met = pd.Series(0, index=df.index)
    for c in DISCHARGE_CRITERIA:
        col = c["column"]
        op = c["op"]
        if col not in df.columns:
            continue
        if op == "<":
            criteria_met += (df[col] < c["threshold"]).astype(int)
        elif op == "<=":
            criteria_met += (df[col] <= c["threshold"]).astype(int)
        elif op == ">=":
            criteria_met += (df[col] >= c["threshold"]).astype(int)
        elif op == "==":
            criteria_met += (df[col] == c["threshold"]).astype(int)
        elif op == "range":
            criteria_met += ((df[col] >= c["low"]) & (df[col] <= c["high"])).astype(int)
    new_cols["criteria_met_count"] = criteria_met
    new_cols["criteria_met_pct"] = criteria_met / len(DISCHARGE_CRITERIA)

    # ── Distance to threshold (normalized) ───────────────────────────────────
    for metric, target in THRESHOLD_TARGETS.items():
        if metric not in df.columns:
            continue
        if target["type"] == "below":
            new_cols[f"{metric}_dist_to_threshold"] = df[metric] - target["threshold"]
        elif target["type"] == "above":
            new_cols[f"{metric}_dist_to_threshold"] = target["threshold"] - df[metric]
        elif target["type"] == "range":
            low, high = target["low"], target["high"]
            below = (low - df[metric]).clip(lower=0)
            above = (df[metric] - high).clip(lower=0)
            new_cols[f"{metric}_dist_to_threshold"] = below + above

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def _add_temporal_features_vectorized(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all temporal features using raw pandas rolling on a sorted DataFrame.
    Patient boundaries are handled by nulling out cross-boundary values.

    ~0.1s for 27,000 rows (vs ~18s with groupby.transform(lambda)).
    """
    df = df.sort_values(["patient_id", "post_op_day"]).copy()

    # Mask: True at the first row of each new patient
    boundaries = df["patient_id"] != df["patient_id"].shift(1)
    boundary_idx = df.index[boundaries]

    # ── Continuous metric features ───────────────────────────────────────────
    for metric in CONTINUOUS_METRICS:
        col = df[metric]

        # Delta from yesterday (0 at patient boundaries)
        df[f"{metric}_delta_1d"] = col.diff(1).fillna(0)
        df.loc[boundary_idx, f"{metric}_delta_1d"] = 0

        # Rolling means, min, max (raw rolling, then fix boundaries)
        df[f"{metric}_rolling_mean_2d"] = col.rolling(2, min_periods=1).mean()
        df[f"{metric}_rolling_mean_3d"] = col.rolling(3, min_periods=1).mean()
        df[f"{metric}_min_3d"] = col.rolling(3, min_periods=1).min()
        df[f"{metric}_max_3d"] = col.rolling(3, min_periods=1).max()

        # Fix first row of each patient: rolling picked up previous patient's data
        df.loc[boundary_idx, f"{metric}_rolling_mean_2d"] = df.loc[boundary_idx, metric]
        df.loc[boundary_idx, f"{metric}_rolling_mean_3d"] = df.loc[boundary_idx, metric]
        df.loc[boundary_idx, f"{metric}_min_3d"] = df.loc[boundary_idx, metric]
        df.loc[boundary_idx, f"{metric}_max_3d"] = df.loc[boundary_idx, metric]

        # Slope: (current - 2_days_ago) / 2
        slope_3 = (col - col.shift(2)) / 2.0
        slope_2 = col.diff(1)
        df[f"{metric}_slope_3d"] = slope_3.fillna(slope_2).fillna(0)
        df.loc[boundary_idx, f"{metric}_slope_3d"] = 0

    # ── Binary flag features (simple loops — fast for 27k rows) ──────────────
    pids = df["patient_id"].values
    for flag in BINARY_FLAGS:
        vals = df[flag].values

        cumsum = []
        running = 0
        prev_pid = None
        for i in range(len(vals)):
            if pids[i] != prev_pid:
                running = 0
                prev_pid = pids[i]
            running += int(vals[i])
            cumsum.append(running)
        df[f"{flag}_days_on_total"] = cumsum

        streaks = []
        streak = 0
        prev_pid = None
        for i in range(len(vals)):
            if pids[i] != prev_pid:
                streak = 0
                prev_pid = pids[i]
            if vals[i] == 0:
                streak += 1
            else:
                streak = 0
            streaks.append(streak)
        df[f"{flag}_consecutive_off"] = streaks

    # ── Afebrile streak ──────────────────────────────────────────────────────
    temps = df["temperature"].values
    afebrile_streak = []
    streak = 0
    prev_pid = None
    for i in range(len(temps)):
        if pids[i] != prev_pid:
            streak = 0
            prev_pid = pids[i]
        if temps[i] < 99.5:
            streak += 1
        else:
            streak = 0
        afebrile_streak.append(streak)
    df["afebrile_streak_days"] = afebrile_streak

    # ── Creatinine improving ─────────────────────────────────────────────────
    cr_diff = df["creatinine"].diff(1).fillna(0)
    cr_diff[boundaries] = 0
    df["creatinine_improving"] = (cr_diff <= 0).astype(int)

    return df


def build_features(
    patients_df: pd.DataFrame,
    vitals_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Full feature engineering pipeline: static + temporal + composite.

    Args:
        patients_df: patients table (needs patient_id, age, gender, comorbidities)
        vitals_df: daily_vitals table sorted by patient_id, post_op_day

    Returns:
        DataFrame with one row per patient-day, containing all engineered features
        plus patient_id, post_op_day, and discharge_ready label.
    """
    # Step 1: Static patient features
    static = build_static_features(patients_df)

    # Step 2: Temporal features (vectorized, all patients at once)
    vitals_enriched = _add_temporal_features_vectorized(vitals_df)

    # Step 3: Merge static features into vitals
    merged = vitals_enriched.merge(static, on="patient_id", how="left")

    # Step 4: Composite features
    merged = _add_composite_features(merged)

    # Defragment DataFrame to avoid PerformanceWarning from column-by-column insertion
    merged = merged.copy()

    return merged


def build_features_for_single_patient(
    patient: pd.Series,
    vitals_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Feature engineering for a single patient (used during live inference).
    Same pipeline as build_features() but optimized for one patient.

    Args:
        patient: single row from patients table
        vitals_df: that patient's daily vitals, sorted by post_op_day

    Returns:
        DataFrame with one row per day, containing all features.
        The last row is the one you'd feed to model.predict().
    """
    # Static features
    patient_df = pd.DataFrame([patient])
    static = build_static_features(patient_df)

    # Temporal features
    enriched = _add_temporal_features_for_patient(vitals_df.copy())

    # Merge static
    for col in static.columns:
        if col != "patient_id":
            enriched[col] = static[col].iloc[0]

    # Composite features
    enriched = _add_composite_features(enriched)

    # Defragment DataFrame
    enriched = enriched.copy()

    return enriched


def get_feature_columns() -> list[str]:
    """
    Return the ordered list of feature column names the model expects.
    Excludes identifiers (patient_id, post_op_day, date) and labels
    (discharge_ready).

    Call this to know which columns to select from build_features() output
    before passing to model.fit() or model.predict().
    """
    # Static features
    static = ["age", "is_male", "comorbidity_count",
              "has_diabetes", "has_hypertension", "has_copd", "has_ckd"]

    # Raw vitals (current day values)
    raw = CONTINUOUS_METRICS + BINARY_FLAGS

    # Post-op day (important temporal context)
    time = ["post_op_day"]

    # Temporal features per continuous metric
    temporal = []
    for m in CONTINUOUS_METRICS:
        temporal.extend([
            f"{m}_delta_1d", f"{m}_rolling_mean_2d", f"{m}_rolling_mean_3d",
            f"{m}_slope_3d", f"{m}_min_3d", f"{m}_max_3d",
        ])

    # Binary flag features
    flag_feats = []
    for f in BINARY_FLAGS:
        flag_feats.extend([f"{f}_consecutive_off", f"{f}_days_on_total"])

    # Special streaks
    special = ["afebrile_streak_days", "creatinine_improving"]

    # Composite
    composite = ["criteria_met_count", "criteria_met_pct"]
    distance = [f"{m}_dist_to_threshold" for m in THRESHOLD_TARGETS]

    return static + raw + time + temporal + flag_feats + special + composite + distance

"""
predictions.py — XGBoost model inference + SHAP explanations.

Uses XGBoost's native pred_contribs (built-in TreeSHAP) for explanations.
No external SHAP library dependency needed.
"""
import os, json, numpy as np, pandas as pd, xgboost as xgb

def clamp(val, lo, hi):
    return max(lo, min(hi, val))

from feature_engineering import build_features_for_single_patient, get_feature_columns
from config import DISCHARGE_CRITERIA

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Hard blockers: criteria that physically prevent discharge regardless of score.
# If ANY of these are unmet, label cannot be "Ready".
HARD_BLOCKERS = {"chest_tube_output", "iv_medications", "af_active", "supplemental_o2"}
_models = {}       # key -> XGBClassifier
_boosters = {}     # key -> Booster (for pred_contribs)
_feature_cols = None


def _load_models():
    global _models, _boosters, _feature_cols
    if _models:
        return
    model_files = {
        "discharge": "discharge_readiness.json",
        "readmission": "readmitted_30d.json",
        "af": "had_af_complication.json",
        "aki": "had_aki_complication.json",
        "ssi": "had_ssi_complication.json",
    }
    for key, filename in model_files.items():
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            clf = xgb.XGBClassifier()
            clf.load_model(path)
            _models[key] = clf
            booster = xgb.Booster()
            booster.load_model(path)
            _boosters[key] = booster
    fc_path = os.path.join(MODELS_DIR, "feature_columns.json")
    if os.path.exists(fc_path):
        with open(fc_path) as f:
            _feature_cols = json.load(f)
    else:
        _feature_cols = get_feature_columns()


def _get_features(patient, vitals_df):
    _load_models()
    features_df = build_features_for_single_patient(patient, vitals_df)
    if features_df.empty:
        return None, None
    for col in _feature_cols:
        if col not in features_df.columns:
            features_df[col] = 0
    return features_df, features_df[_feature_cols].iloc[[-1]]


def get_prediction(patient, vitals_df):
    """
    Predict discharge readiness using the XGBoost model.

    Returns:
        {"score": int, "confidence": int, "label": str, "class": str,
         "met": int, "total": int}
    """
    if vitals_df.empty:
        return {"score": 0, "confidence": 0, "label": "No data",
                "class": "red", "met": 0, "total": 0}
    _load_models()
    if "discharge" not in _models:
        return _fallback_prediction(vitals_df)
    features_df, X = _get_features(patient, vitals_df)
    if X is None:
        return _fallback_prediction(vitals_df)
    proba = _models["discharge"].predict_proba(X)[0, 1]

    # Count how many discharge criteria are currently met and track hard blockers
    latest = vitals_df.iloc[-1]
    met = 0
    has_hard_blocker = False
    for c in DISCHARGE_CRITERIA:
        col, op = c["column"], c["op"]
        criterion_met = False
        if op == "<" and latest[col] < c["threshold"]:
            criterion_met = True
        elif op == "<=" and latest[col] <= c["threshold"]:
            criterion_met = True
        elif op == ">=" and latest[col] >= c["threshold"]:
            criterion_met = True
        elif op == "==" and latest[col] == c["threshold"]:
            criterion_met = True
        elif op == "range" and c["low"] <= latest[col] <= c["high"]:
            criterion_met = True
        if criterion_met:
            met += 1
        elif col in HARD_BLOCKERS:
            has_hard_blocker = True
    total = len(DISCHARGE_CRITERIA)

    # ── Blended score ──────────────────────────────────────────────────────
    # Criteria weight increases as more criteria are met.
    # At 14/14, criteria dominate (90/10). At 7/14, it's 60/40.
    # This prevents the model from overriding clear clinical reality.
    criteria_pct = met / total * 100
    model_pct = proba * 100
    criteria_ratio = met / total
    cw = 0.6 + 0.3 * max(0, (criteria_ratio - 0.5) / 0.5)  # 0.6 → 0.9
    score = round(criteria_pct * cw + model_pct * (1 - cw))

    # ── Confidence ──────────────────────────────────────────────────────
    model_certainty = abs(proba - 0.5) * 2
    agreement = 1.0 - abs(proba - criteria_ratio)
    confidence = round(55 + model_certainty * 20 + agreement * 20)
    confidence = clamp(confidence, 55, 97)

    # ── Label logic ─────────────────────────────────────────────────────
    # Rule 1: All criteria met + no hard blockers → clinically ready.
    #         The model can lower confidence but cannot override this.
    # Rule 2: Nearly all met (≥13/14), high score, no hard blockers → Ready.
    # Rule 3: Hard blockers prevent "Ready" even with high score.
    if met == total and not has_hard_blocker:
        label, cls = "Ready", "green"
    elif score >= 75 and met >= total - 1 and not has_hard_blocker:
        label, cls = "Ready", "green"
    elif score >= 50:
        label, cls = "Borderline", "amber"
    else:
        label, cls = "Not ready", "red"
    return {"score": score, "confidence": confidence, "label": label,
            "class": cls, "met": met, "total": total}


def _fallback_prediction(vitals_df):
    """Simple threshold-count fallback if model isn't available."""
    latest = vitals_df.iloc[-1]
    # (criterion_met, is_hard_blocker_column)
    checks = [
        (60 <= latest["heart_rate"] <= 100, False),
        (100 <= latest["bp_systolic"] <= 140, False),
        (60 <= latest["bp_diastolic"] <= 90, False),
        (latest["temperature"] < 99.5, False),
        (latest["spo2"] >= 95, False),
        (latest["supplemental_o2"] == 0, True),
        (4 <= latest["wbc"] <= 11, False),
        (latest["creatinine"] <= 1.3, False),
        (latest["hemoglobin"] >= 8.5, False),
        (latest["pain_score"] <= 4, False),
        (latest["mobility_score"] >= 5, False),
        (latest["chest_tube_output"] <= 20, True),
        (latest["af_active"] == 0, True),
        (latest["iv_medications"] == 0, True),
        (latest["urine_output"] >= 800, False),
    ]
    met = sum(c for c, _ in checks)
    total = len(checks)
    has_hard_blocker = any(not c and hb for c, hb in checks)
    score = round((met / total) * 100)
    confidence = min(95, 70 + score // 5)
    if score >= 75 and met >= total - 1 and not has_hard_blocker:
        label, cls = "Ready", "green"
    elif score >= 50:
        label, cls = "Borderline", "amber"
    else:
        label, cls = "Not ready", "red"
    return {"score": score, "confidence": confidence, "label": label,
            "class": cls, "met": met, "total": total}


# ═══════════════════════════════════════════════════════════════════════════════
# SHAP EXPLANATIONS (using XGBoost native pred_contribs)
# ═══════════════════════════════════════════════════════════════════════════════

_FEATURE_LABELS = {
    "heart_rate": "Heart rate", "bp_systolic": "Systolic BP",
    "bp_diastolic": "Diastolic BP", "temperature": "Temperature",
    "spo2": "SpO2", "wbc": "WBC count", "creatinine": "Creatinine",
    "hemoglobin": "Hemoglobin", "pain_score": "Pain score",
    "mobility_score": "Mobility score", "urine_output": "Urine output",
    "chest_tube_output": "Chest tube output", "af_active": "AF active",
    "supplemental_o2": "Supplemental O2", "iv_medications": "IV medications",
    "post_op_day": "Post-op day", "age": "Age", "is_male": "Gender (male)",
    "comorbidity_count": "Comorbidities", "has_diabetes": "Diabetes",
    "has_hypertension": "Hypertension", "has_copd": "COPD", "has_ckd": "CKD",
    "criteria_met_count": "Criteria met", "criteria_met_pct": "Criteria met %",
    "afebrile_streak_days": "Afebrile streak",
    "creatinine_improving": "Creatinine improving",
}

_SUFFIX_MAP = {
    "delta_1d": "daily change", "rolling_mean_2d": "2-day avg",
    "rolling_mean_3d": "3-day avg", "slope_3d": "3-day trend",
    "min_3d": "3-day min", "max_3d": "3-day max",
    "consecutive_off": "days off", "days_on_total": "total days on",
    "dist_to_threshold": "vs target",
}


def _feature_to_label(feat_name):
    """Convert a feature column name to a human-readable label."""
    if feat_name in _FEATURE_LABELS:
        return _FEATURE_LABELS[feat_name]
    for metric, label in _FEATURE_LABELS.items():
        if feat_name.startswith(metric + "_"):
            suffix = feat_name[len(metric) + 1:]
            if suffix in _SUFFIX_MAP:
                return label + " (" + _SUFFIX_MAP[suffix] + ")"
            return label + " (" + suffix + ")"
    return feat_name.replace("_", " ").title()


def _get_shap_contribs(booster, X):
    """Get SHAP values using XGBoost's native TreeSHAP (pred_contribs)."""
    dm = xgb.DMatrix(X)
    contribs = booster.predict(dm, pred_contribs=True)
    # Shape: (1, n_features+1). Last column is bias.
    return contribs[0, :-1]


def get_shap_factors(patient, vitals_df):
    """
    Get top contributing factors for discharge readiness using TreeSHAP.

    Returns:
        List of (status, explanation) tuples.
        status is "ok" (pushes toward ready) or "warn" (pushes away).
    """
    if vitals_df.empty:
        return []
    _load_models()
    if "discharge" not in _boosters:
        return _fallback_shap_factors(vitals_df)
    features_df, X = _get_features(patient, vitals_df)
    if X is None:
        return _fallback_shap_factors(vitals_df)
    try:
        vals = _get_shap_contribs(_boosters["discharge"], X)
        indices = np.argsort(np.abs(vals))[::-1][:5]
        factors = []
        for idx in indices:
            feat = _feature_cols[idx]
            shap_val = vals[idx]
            feat_val = X.iloc[0][feat]
            label = _feature_to_label(feat)
            if shap_val > 0:
                status, direction = "ok", "supports readiness"
            else:
                status, direction = "warn", "delaying readiness"
            if isinstance(feat_val, (int, np.integer)):
                val_str = str(int(feat_val))
            elif isinstance(feat_val, (float, np.floating)):
                val_str = (f"{feat_val:.1f}" if abs(feat_val) >= 1
                           else f"{feat_val:.2f}")
            else:
                val_str = str(feat_val)
            factors.append((status,
                            label + " = " + val_str + " — " + direction))
        return factors
    except Exception:
        return _fallback_shap_factors(vitals_df)


def _fallback_shap_factors(vitals_df):
    """Hand-coded fallback if models aren't available."""
    if vitals_df.empty:
        return []
    latest = vitals_df.iloc[-1]
    factors = []
    if latest["temperature"] < 99.0:
        streak = 0
        for _, row in vitals_df.iloc[::-1].iterrows():
            if row["temperature"] < 99.5:
                streak += 1
            else:
                break
        s = "s" if streak != 1 else ""
        factors.append(("ok", f"Temperature stable for {streak} day{s}"))
    else:
        factors.append(("warn",
                        f"Temperature elevated at {latest['temperature']:.1f}°F"))
    if latest["mobility_score"] >= 5:
        factors.append(("ok",
                        f"Mobility improved to {int(latest['mobility_score'])}/10"))
    else:
        factors.append(("warn",
                        f"Mobility low at {int(latest['mobility_score'])}/10"))
    if len(vitals_df) >= 2:
        prev_cr = vitals_df.iloc[-2]["creatinine"]
        curr_cr = latest["creatinine"]
        if curr_cr > prev_cr + 0.05:
            factors.append(("warn",
                            f"Creatinine rising ({prev_cr:.2f} → {curr_cr:.2f})"))
        elif curr_cr <= 1.2:
            factors.append(("ok", f"Creatinine normal ({curr_cr:.2f})"))
        else:
            factors.append(("ok", f"Creatinine stable ({curr_cr:.2f})"))
    af_free = 0
    for _, row in vitals_df.iloc[::-1].iterrows():
        if row["af_active"] == 0:
            af_free += 1
        else:
            break
    if af_free > 0 and latest["af_active"] == 0:
        factors.append(("ok", f"No AF in {af_free * 24} hrs"))
    else:
        factors.append(("warn", "Atrial fibrillation detected"))
    if latest["pain_score"] <= 4:
        factors.append(("ok",
                        f"Pain controlled ({int(latest['pain_score'])}/10)"))
    else:
        factors.append(("warn",
                        f"Pain elevated ({int(latest['pain_score'])}/10)"))
    return factors[:5]


# ═══════════════════════════════════════════════════════════════════════════════
# COMPLICATION RISK PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def get_complication_risks(patient, vitals_df):
    """
    Predict complication risks using trained XGBoost models.

    Returns same structure as clinical_logic.compute_risk_scores():
        [{"name", "level", "score_pct", "factors"}]
    """
    if vitals_df.empty:
        return []
    _load_models()
    complications = [
        ("af", "Atrial fibrillation"),
        ("aki", "Acute kidney injury"),
        ("ssi", "Surgical site infection"),
        ("readmission", "30-day readmission"),
    ]
    features_df, X = _get_features(patient, vitals_df)
    results = []
    for model_key, display_name in complications:
        if model_key not in _models or X is None:
            from clinical_logic import compute_risk_scores
            rule_risks = compute_risk_scores(patient, vitals_df)
            for r in rule_risks:
                if r["name"] == display_name:
                    results.append(r)
                    break
            continue
        proba = _models[model_key].predict_proba(X)[0, 1]
        score_pct = round(proba * 100)
        if score_pct >= 60:
            level = "high"
        elif score_pct >= 30:
            level = "moderate"
        else:
            level = "low"
        factors = _get_risk_factors(model_key, X)
        results.append({"name": display_name, "level": level,
                        "score_pct": score_pct, "factors": factors})
    return results


def _get_risk_factors(model_key, X):
    """Top 3 risk-increasing factors using native pred_contribs."""
    if model_key not in _boosters:
        return []
    try:
        vals = _get_shap_contribs(_boosters[model_key], X)
        indices = np.argsort(vals)[::-1][:3]
        factors = []
        for idx in indices:
            if vals[idx] > 0:
                factors.append(_feature_to_label(_feature_cols[idx]))
        return factors
    except Exception:
        return []


def get_readmission_risk(patient, vitals_df):
    """
    Get 30-day readmission risk standalone (for donut gauge display).
    """
    risks = get_complication_risks(patient, vitals_df)
    for r in risks:
        if r["name"] == "30-day readmission":
            return r
    return {"name": "30-day readmission", "level": "low",
            "score_pct": 0, "factors": []}
"""
clinical_logic.py — Clinical decision logic for discharge readiness.

Contains:
  - Discharge criteria checklist evaluation
  - Alert generation from vitals trends
  - Projected discharge date (linear extrapolation)
  - Age-group recovery comparison (percentile bands)
  - Day-over-day change summary
  - Complication risk scoring (AF, AKI, infection, readmission)

All functions take DataFrames as input and return plain Python structures.
No Streamlit imports — this module is pure logic, testable independently.
"""

import pandas as pd
import numpy as np
from config import AGE_GROUPS, DISCHARGE_CRITERIA, RISK_LEVELS


# ═══════════════════════════════════════════════════════════════════════════════
# DISCHARGE CRITERIA CHECKLIST
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_checklist(vitals_df: pd.DataFrame) -> list[tuple[str, bool]]:
    """
    Check each discharge criterion against the latest vitals.

    Returns:
        List of (criterion_name, is_met) tuples.
    """
    if vitals_df.empty:
        return []

    latest = vitals_df.iloc[-1]
    prev = vitals_df.iloc[-2] if len(vitals_df) >= 2 else latest
    results = []

    for c in DISCHARGE_CRITERIA:
        col = c["column"]
        op = c["op"]
        met = False

        if op == "<":
            met = latest[col] < c["threshold"]
        elif op == "<=":
            met = latest[col] <= c["threshold"]
        elif op == ">=":
            met = latest[col] >= c["threshold"]
        elif op == "==":
            met = latest[col] == c["threshold"]
        elif op == "range":
            met = c["low"] <= latest[col] <= c["high"]

        # Lookback: criterion must also hold for previous days
        lookback = c.get("lookback_days", 0)
        if lookback >= 1 and len(vitals_df) >= 2:
            if op == "<":
                met = met and prev[col] < c["threshold"]
            elif op == "==":
                met = met and prev[col] == c["threshold"]

        # Additional requirements (e.g., SpO2 also needs supplemental_o2 == 0)
        also = c.get("also_requires", {})
        for req_col, req_val in also.items():
            if latest[req_col] != req_val:
                met = False

        results.append((c["name"], bool(met)))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# ALERTS
# ═══════════════════════════════════════════════════════════════════════════════

def generate_alerts(vitals_df: pd.DataFrame) -> list[str]:
    """
    Detect concerning trends by comparing the latest 2 days of vitals.

    Returns:
        List of plain-language alert strings.
    """
    if len(vitals_df) < 2:
        return []

    latest = vitals_df.iloc[-1]
    prev = vitals_df.iloc[-2]
    alerts = []

    # Creatinine rising (today vs yesterday)
    if latest["creatinine"] > prev["creatinine"] + 0.05:
        alerts.append(
            f"Creatinine rising since yesterday "
            f"({prev['creatinine']:.2f} → {latest['creatinine']:.2f} mg/dL)"
        )

    # Still on IV
    if latest["iv_medications"] == 1:
        alerts.append("Still on IV medications — oral transition pending")

    # SpO2 dropping
    if latest["spo2"] < prev["spo2"] - 1 and latest["spo2"] < 95:
        alerts.append(f"SpO2 declining ({prev['spo2']:.0f}% → {latest['spo2']:.0f}%)")

    # Temperature spike
    if latest["temperature"] >= 100.0 and prev["temperature"] < 99.5:
        alerts.append(f"New temperature spike to {latest['temperature']:.1f}°F")

    # WBC spike
    if latest["wbc"] > prev["wbc"] + 1.5 and latest["wbc"] > 11:
        alerts.append(f"WBC count rising ({prev['wbc']:.1f} → {latest['wbc']:.1f})")

    # Low hemoglobin
    if latest["hemoglobin"] < 8.5:
        alerts.append(f"Hemoglobin below threshold ({latest['hemoglobin']:.1f} g/dL)")

    return alerts


# ═══════════════════════════════════════════════════════════════════════════════
# DAY-OVER-DAY CHANGE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def day_over_day_changes(vitals_df: pd.DataFrame) -> list[dict]:
    """
    Compare the latest two days for key metrics and classify each as
    improved, worsened, or stable.

    Returns:
        List of dicts: {metric, prev, curr, direction, unit}
        direction is one of: "improved", "worsened", "stable"
    """
    if len(vitals_df) < 2:
        return []

    latest = vitals_df.iloc[-1]
    prev = vitals_df.iloc[-2]

    # For each metric, define: (display_name, column, unit, "lower_is_better" flag)
    tracked = [
        ("Heart rate",   "heart_rate",        "bpm",    None),     # range-based, handled below
        ("BP systolic",  "bp_systolic",       "mmHg",   None),
        ("Temperature",  "temperature",       "°F",     True),
        ("SpO2",         "spo2",              "%",      False),    # higher is better
        ("WBC",          "wbc",               "x10³",   None),     # range-based
        ("Creatinine",   "creatinine",        "mg/dL",  True),
        ("Hemoglobin",   "hemoglobin",        "g/dL",   False),
        ("Pain",         "pain_score",        "/10",    True),
        ("Mobility",     "mobility_score",    "/10",    False),
    ]

    # Range-based metrics: improvement = moving toward normal range center
    range_centers = {
        "heart_rate": 80, "bp_systolic": 120, "wbc": 7.5,
    }

    changes = []
    for name, col, unit, lower_better in tracked:
        curr_val = latest[col]
        prev_val = prev[col]
        delta = curr_val - prev_val

        if abs(delta) < 0.05:  # effectively unchanged
            direction = "stable"
        elif col in range_centers:
            # Improvement = moving closer to the ideal center
            center = range_centers[col]
            if abs(curr_val - center) < abs(prev_val - center):
                direction = "improved"
            else:
                direction = "worsened"
        elif lower_better is True:
            direction = "improved" if delta < 0 else "worsened"
        elif lower_better is False:
            direction = "improved" if delta > 0 else "worsened"
        else:
            direction = "stable"

        # Format values based on type
        if col in ("pain_score", "mobility_score"):
            prev_str = str(int(prev_val))
            curr_str = str(int(curr_val))
        elif col in ("heart_rate", "bp_systolic", "spo2", "urine_output"):
            prev_str = f"{prev_val:.0f}"
            curr_str = f"{curr_val:.0f}"
        else:
            prev_str = f"{prev_val:.1f}"
            curr_str = f"{curr_val:.1f}"

        changes.append({
            "metric": name,
            "prev": prev_str,
            "curr": curr_str,
            "delta": delta,
            "direction": direction,
            "unit": unit,
        })

    return changes


# ═══════════════════════════════════════════════════════════════════════════════
# PROJECTED DISCHARGE DATE
# ═══════════════════════════════════════════════════════════════════════════════

def project_discharge_date(vitals_df: pd.DataFrame) -> dict:
    """
    Estimate when the patient will meet all discharge criteria.

    Uses a hybrid approach:
      1. Linear extrapolation of each unmet metric's recent trend
      2. Sensible per-criterion caps (binary flags get small defaults
         instead of "unknown")
      3. Overall cap based on how many criteria are already met

    Returns:
        {
            "current_day": int,
            "projected_day": int or None,
            "criteria_projections": [{"name": str, "days_remaining": float, "met": bool}],
            "confidence": "high" | "moderate" | "low",
        }
    """
    if len(vitals_df) < 2:
        return {"current_day": 1, "projected_day": None, "criteria_projections": [], "confidence": "low"}

    latest = vitals_df.iloc[-1]
    current_day = int(latest["post_op_day"])
    window = vitals_df.tail(min(3, len(vitals_df)))
    projections = []
    total_criteria = len(DISCHARGE_CRITERIA)

    for c in DISCHARGE_CRITERIA:
        col = c["column"]
        op = c["op"]

        # Check if criterion is already met
        met = False
        if op == "<":
            met = latest[col] < c["threshold"]
        elif op == "<=":
            met = latest[col] <= c["threshold"]
        elif op == ">=":
            met = latest[col] >= c["threshold"]
        elif op == "==":
            met = latest[col] == c["threshold"]
        elif op == "range":
            met = c["low"] <= latest[col] <= c["high"]

        if met:
            projections.append({"name": c["name"], "days_remaining": 0, "met": True})
            continue

        # Binary flags (af_active==0, iv_meds==0, supplemental_o2==0):
        # These typically resolve within 1-2 days as meds are weaned.
        # Don't leave as "unknown" — use a small clinical default.
        if op == "==":
            projections.append({"name": c["name"], "days_remaining": 1.5, "met": False})
            continue

        # Linear extrapolation for continuous metrics
        if col in window.columns and len(window) >= 2:
            values = window[col].values
            days = window["post_op_day"].values
            if len(days) >= 2:
                slope = np.polyfit(days, values, 1)[0]
            else:
                slope = 0
        else:
            slope = 0

        current_val = float(latest[col])
        days_needed = None

        if op in ("<", "<="):
            target = c["threshold"]
            gap = current_val - target
            if slope < -0.001:
                days_needed = gap / abs(slope)
            else:
                # Not improving — estimate based on gap size
                # Small gap (<20% over threshold) = likely 2-3 days
                # Larger gap = 3-5 days
                relative_gap = gap / max(abs(target), 1)
                days_needed = 2 + min(relative_gap * 5, 4)

        elif op in (">=",):
            target = c["threshold"]
            gap = target - current_val
            if slope > 0.001:
                days_needed = gap / slope
            else:
                relative_gap = gap / max(abs(target), 1)
                days_needed = 2 + min(relative_gap * 5, 4)

        elif op == "range":
            low, high = c["low"], c["high"]
            if current_val < low:
                gap = low - current_val
                if slope > 0.001:
                    days_needed = gap / slope
                else:
                    relative_gap = gap / max(abs(low), 1)
                    days_needed = 2 + min(relative_gap * 5, 4)
            elif current_val > high:
                gap = current_val - high
                if slope < -0.001:
                    days_needed = gap / abs(slope)
                else:
                    relative_gap = gap / max(abs(high), 1)
                    days_needed = 2 + min(relative_gap * 5, 4)

        if days_needed is not None:
            days_needed = max(0.5, min(days_needed, 7))  # cap per criterion at 7 days

        projections.append({
            "name": c["name"],
            "days_remaining": days_needed,
            "met": False,
        })

    # Projected day = current day + max days remaining across all unmet criteria
    met_count = sum(1 for p in projections if p["met"])
    unmet_days = [p["days_remaining"] for p in projections
                  if not p["met"] and p["days_remaining"] is not None]

    if met_count == total_criteria:
        projected_day = current_day
        confidence = "high"
    elif unmet_days:
        max_remaining = max(unmet_days)
        # Scale down if most criteria are already met — things are on track
        met_ratio = met_count / total_criteria
        if met_ratio >= 0.85:  # 12+/14 met
            max_remaining = min(max_remaining, 3)
        elif met_ratio >= 0.7:  # 10+/14 met
            max_remaining = min(max_remaining, 5)
        projected_day = current_day + round(max_remaining)
        confidence = "high" if met_ratio >= 0.7 else "moderate"
    else:
        projected_day = None
        confidence = "low"

    return {
        "current_day": current_day,
        "projected_day": projected_day,
        "criteria_projections": projections,
        "confidence": confidence,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# AGE-GROUP RECOVERY COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def get_age_group(age: int) -> str:
    """Return the age group label for a given age."""
    for label, lo, hi in AGE_GROUPS:
        if lo <= age <= hi:
            return label
    return "Unknown"


def compute_percentile_bands(
    all_vitals_with_age: pd.DataFrame,
    age_group_label: str,
    metric: str,
) -> pd.DataFrame:
    """
    Compute 25th, 50th, and 75th percentile of a metric at each post-op day
    for patients in the given age group.

    Args:
        all_vitals_with_age: Merged patients+vitals DataFrame (must have 'age' column).
        age_group_label: One of the labels from AGE_GROUPS (e.g., "55–64").
        metric: Column name (e.g., "heart_rate").

    Returns:
        DataFrame with columns: post_op_day, p25, p50, p75
    """
    # Filter to the age group
    age_range = None
    for label, lo, hi in AGE_GROUPS:
        if label == age_group_label:
            age_range = (lo, hi)
            break

    if age_range is None or all_vitals_with_age.empty:
        return pd.DataFrame(columns=["post_op_day", "p25", "p50", "p75"])

    group_df = all_vitals_with_age[
        (all_vitals_with_age["age"] >= age_range[0]) &
        (all_vitals_with_age["age"] <= age_range[1])
    ]

    if group_df.empty:
        return pd.DataFrame(columns=["post_op_day", "p25", "p50", "p75"])

    bands = group_df.groupby("post_op_day")[metric].quantile([0.25, 0.5, 0.75]).unstack()
    bands.columns = ["p25", "p50", "p75"]
    bands = bands.reset_index()
    return bands


# ═══════════════════════════════════════════════════════════════════════════════
# COMPLICATION RISK SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def compute_risk_scores(patient: pd.Series, vitals_df: pd.DataFrame) -> list[dict]:
    """
    Compute complication-specific risk scores using rule-based heuristics.

    CURRENT METHOD: Weighted point system based on known clinical risk factors.
    FUTURE REPLACEMENT: Separate trained models for each complication type.

    Each risk score is based on a point system where different risk factors
    contribute points. The total is mapped to low / moderate / high.

    Args:
        patient: Single patient row from the patients table.
        vitals_df: That patient's daily vitals DataFrame.

    Returns:
        List of {"name", "level", "score_pct", "factors"} dicts.
    """
    if vitals_df.empty:
        return []

    latest = vitals_df.iloc[-1]
    age = int(patient["age"])
    comorbidities = str(patient.get("comorbidities", ""))
    has_diabetes = "Diabetes" in comorbidities
    has_copd = "COPD" in comorbidities
    has_ckd = "CKD" in comorbidities
    has_hypertension = "Hypertension" in comorbidities

    risks = []

    # ── Atrial fibrillation risk ─────────────────────────────────────────
    af_points = 0
    af_factors = []
    if age >= 70:
        af_points += 3; af_factors.append("Age ≥70")
    elif age >= 60:
        af_points += 1; af_factors.append("Age 60–69")
    if has_hypertension:
        af_points += 2; af_factors.append("Hypertension")
    if latest["heart_rate"] > 95:
        af_points += 2; af_factors.append(f"Elevated HR ({latest['heart_rate']:.0f})")
    # Check for AF history in this stay
    af_days = vitals_df["af_active"].sum()
    if af_days >= 2:
        af_points += 3; af_factors.append(f"AF detected on {int(af_days)} days")
    elif af_days == 1:
        af_points += 1; af_factors.append("AF detected on 1 day")

    af_pct = min(100, round(af_points / 10 * 100))
    af_level = "high" if af_points >= 6 else ("moderate" if af_points >= 3 else "low")
    risks.append({"name": "Atrial fibrillation", "level": af_level, "score_pct": af_pct, "factors": af_factors})

    # ── Acute kidney injury risk ─────────────────────────────────────────
    aki_points = 0
    aki_factors = []
    if age >= 70:
        aki_points += 2; aki_factors.append("Age ≥70")
    if has_diabetes:
        aki_points += 2; aki_factors.append("Diabetes")
    if has_ckd:
        aki_points += 3; aki_factors.append("Chronic kidney disease")
    if latest["creatinine"] > 1.3:
        aki_points += 2; aki_factors.append(f"Creatinine elevated ({latest['creatinine']:.2f})")
    # Creatinine trend
    if len(vitals_df) >= 2:
        creat_delta = latest["creatinine"] - vitals_df.iloc[-2]["creatinine"]
        if creat_delta > 0.2:
            aki_points += 3; aki_factors.append("Creatinine rising rapidly")
        elif creat_delta > 0.05:
            aki_points += 1; aki_factors.append("Creatinine trending up")
    if latest["urine_output"] < 800:
        aki_points += 2; aki_factors.append(f"Low urine output ({int(latest['urine_output'])} mL)")

    aki_pct = min(100, round(aki_points / 12 * 100))
    aki_level = "high" if aki_points >= 7 else ("moderate" if aki_points >= 4 else "low")
    risks.append({"name": "Acute kidney injury", "level": aki_level, "score_pct": aki_pct, "factors": aki_factors})

    # ── Surgical site infection risk ─────────────────────────────────────
    ssi_points = 0
    ssi_factors = []
    if has_diabetes:
        ssi_points += 3; ssi_factors.append("Diabetes")
    if age >= 70:
        ssi_points += 1; ssi_factors.append("Age ≥70")
    if latest["temperature"] >= 100.0:
        ssi_points += 3; ssi_factors.append(f"Fever ({latest['temperature']:.1f}°F)")
    elif latest["temperature"] >= 99.5:
        ssi_points += 1; ssi_factors.append(f"Low-grade fever ({latest['temperature']:.1f}°F)")
    if latest["wbc"] > 12:
        ssi_points += 2; ssi_factors.append(f"Elevated WBC ({latest['wbc']:.1f})")
    # WBC trend
    if len(vitals_df) >= 2 and latest["wbc"] > vitals_df.iloc[-2]["wbc"] + 1:
        ssi_points += 2; ssi_factors.append("WBC rising")

    ssi_pct = min(100, round(ssi_points / 10 * 100))
    ssi_level = "high" if ssi_points >= 6 else ("moderate" if ssi_points >= 3 else "low")
    risks.append({"name": "Surgical site infection", "level": ssi_level, "score_pct": ssi_pct, "factors": ssi_factors})

    # ── 30-day readmission risk ──────────────────────────────────────────
    readm_points = 0
    readm_factors = []
    comorbidity_count = sum([has_diabetes, has_copd, has_ckd, has_hypertension])
    if comorbidity_count >= 3:
        readm_points += 3; readm_factors.append(f"{comorbidity_count} comorbidities")
    elif comorbidity_count >= 2:
        readm_points += 2; readm_factors.append(f"{comorbidity_count} comorbidities")
    elif comorbidity_count == 1:
        readm_points += 1; readm_factors.append("1 comorbidity")
    if age >= 75:
        readm_points += 2; readm_factors.append("Age ≥75")
    # Prolonged stay
    current_day = int(latest["post_op_day"])
    if current_day > 8:
        readm_points += 2; readm_factors.append(f"Extended stay (day {current_day})")
    elif current_day > 6:
        readm_points += 1; readm_factors.append(f"Longer stay (day {current_day})")
    # Complications during stay
    if af_days >= 2:
        readm_points += 1; readm_factors.append("AF during stay")
    if latest["creatinine"] > 1.5:
        readm_points += 1; readm_factors.append("Elevated creatinine at current day")

    readm_pct = min(100, round(readm_points / 9 * 100))
    readm_level = "high" if readm_points >= 6 else ("moderate" if readm_points >= 3 else "low")
    risks.append({"name": "30-day readmission", "level": readm_level, "score_pct": readm_pct, "factors": readm_factors})

    return risks


def extract_readmission_risk(patient: pd.Series, vitals_df: pd.DataFrame) -> dict:
    """
    Extract the 30-day readmission risk as a standalone result for the
    prominent donut gauge display.

    Returns:
        {"score_pct": int, "level": str, "factors": list[str]}
    """
    all_risks = compute_risk_scores(patient, vitals_df)
    for r in all_risks:
        if r["name"] == "30-day readmission":
            return r
    # Fallback if somehow missing
    return {"name": "30-day readmission", "score_pct": 0, "level": "low", "factors": []}

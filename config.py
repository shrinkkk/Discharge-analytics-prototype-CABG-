"""
config.py — Central configuration for the CABG Discharge Readiness Dashboard.

All thresholds, chart colors, age-group definitions, and layout constants
live here so they can be tuned in one place.
"""

# ── Age groups for recovery comparison ───────────────────────────────────────
# Each group: (label, min_age, max_age)
AGE_GROUPS = [
    ("45–54", 45, 54),
    ("55–64", 55, 64),
    ("65–74", 65, 74),
    ("75+",   75, 100),
]

# ── Discharge criteria thresholds ────────────────────────────────────────────
# Each criterion: (name, metric_column, operator, threshold, lookback_note)
# These are used by clinical_logic.py to evaluate readiness and by predictions.py
# for the dummy score. When XGBoost replaces the dummy score, these still power
# the checklist and projected-discharge extrapolation.
DISCHARGE_CRITERIA = [
    {"name": "Afebrile ≥48 hrs",                    "column": "temperature",       "op": "<",  "threshold": 99.5,  "lookback_days": 2},
    {"name": "Heart rate 60–100 bpm",                "column": "heart_rate",        "op": "range", "low": 60, "high": 100},
    {"name": "SpO2 ≥95% on room air",                "column": "spo2",              "op": ">=", "threshold": 95,    "also_requires": {"supplemental_o2": 0}},
    {"name": "Pain ≤4/10 on oral meds",              "column": "pain_score",        "op": "<=", "threshold": 4},
    {"name": "Ambulating independently (mobility ≥5)","column": "mobility_score",   "op": ">=", "threshold": 5},
    {"name": "No AF in 24 hrs",                      "column": "af_active",         "op": "==", "threshold": 0,     "lookback_days": 1},
    {"name": "Chest tubes removed",                  "column": "chest_tube_output", "op": "<=", "threshold": 20},
    {"name": "Adequate urine output (≥800 mL)",      "column": "urine_output",      "op": ">=", "threshold": 800},
    {"name": "WBC normalising (4–11)",               "column": "wbc",               "op": "range", "low": 4, "high": 11},
    {"name": "Hemoglobin stable (≥8.5)",             "column": "hemoglobin",        "op": ">=", "threshold": 8.5},
    {"name": "Creatinine stable/improving (≤1.3)",   "column": "creatinine",        "op": "<=", "threshold": 1.3},
    {"name": "Off IV medications",                   "column": "iv_medications",    "op": "==", "threshold": 0},
    {"name": "BP systolic 100–140",                  "column": "bp_systolic",       "op": "range", "low": 100, "high": 140},
    {"name": "BP diastolic 60–90",                   "column": "bp_diastolic",      "op": "range", "low": 60,  "high": 90},
]

# ── Chart colors (Tidepool palette) ──────────────────────────────────────────
COLORS = {
    "blue":   "#2a78d6",
    "teal":   "#1baf7a",
    "coral":  "#eb6834",
    "purple": "#4a3aa7",
    "red":    "#e34948",
    "amber":  "#eda100",
    "green":  "#008300",
    "pink":   "#d55181",
}

# ── Chart metric definitions ─────────────────────────────────────────────────
# Each chart: (title, unit, columns, colors, y_range, normal_band)
VITAL_CHARTS = [
    {"title": "Heart rate",      "unit": "bpm",   "columns": ["heart_rate"],                  "colors": ["blue"],          "y_range": [55, 120],  "normal_band": [60, 100]},
    {"title": "Blood pressure",  "unit": "mmHg",  "columns": ["bp_systolic", "bp_diastolic"], "colors": ["blue", "teal"],  "y_range": [55, 170],  "normal_band": None, "names": ["Systolic", "Diastolic"]},
    {"title": "Temperature",     "unit": "°F",    "columns": ["temperature"],                 "colors": ["coral"],         "y_range": [97, 103],  "normal_band": [97, 99.5]},
    {"title": "SpO2",            "unit": "%",     "columns": ["spo2"],                        "colors": ["teal"],          "y_range": [86, 101],  "normal_band": [95, 100]},
]

LAB_CHARTS = [
    {"title": "WBC",             "unit": "x10³/µL", "columns": ["wbc"],            "colors": ["purple"], "y_range": [3, 20],   "normal_band": [4, 11]},
    {"title": "Creatinine",      "unit": "mg/dL",   "columns": ["creatinine"],     "colors": ["red"],    "y_range": [0.3, 2.5],"normal_band": [0.6, 1.3]},
    {"title": "Pain score",      "unit": "0–10",    "columns": ["pain_score"],     "colors": ["amber"],  "y_range": [0, 10],   "normal_band": None},
    {"title": "Mobility score",  "unit": "0–10",    "columns": ["mobility_score"], "colors": ["teal"],   "y_range": [0, 10],   "normal_band": None},
]

# ── Risk score thresholds ────────────────────────────────────────────────────
RISK_LEVELS = {
    "low":      {"color": "#0f6e56", "bg": "#e1f5ee", "label": "Low"},
    "moderate": {"color": "#854f0b", "bg": "#faeeda", "label": "Moderate"},
    "high":     {"color": "#a32d2d", "bg": "#fcebeb", "label": "High"},
}

# ── CSS badge/flag color classes ─────────────────────────────────────────────
STATUS_STYLES = {
    "green":  {"bg": "#e1f5ee", "color": "#0f6e56"},
    "amber":  {"bg": "#faeeda", "color": "#854f0b"},
    "red":    {"bg": "#fcebeb", "color": "#a32d2d"},
}

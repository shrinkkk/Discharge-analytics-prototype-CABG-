"""
app.py — CABG Patient Discharge Readiness Dashboard (entry point).

This file is a thin orchestrator. All logic lives in:
  - config.py          → thresholds, colors, chart definitions
  - database.py        → MySQL connection and queries
  - predictions.py     → discharge score & SHAP factors (swap with XGBoost later)
  - clinical_logic.py  → criteria, alerts, risk scores, projections, comparisons
  - charts.py          → Plotly chart builders
  - components.py      → reusable Streamlit UI blocks
"""

import streamlit as st
import pandas as pd

from config import VITAL_CHARTS, LAB_CHARTS, COLORS
from database import (load_patient_list, load_vitals, load_patients_with_vitals,
                      load_investigations, load_treatment_log, reconnect_with_config,
                      get_connection, clear_all_caches)
from predictions import get_prediction, get_shap_factors, get_complication_risks, get_readmission_risk
from clinical_logic import (
    evaluate_checklist, generate_alerts, day_over_day_changes,
    project_discharge_date, get_age_group, compute_percentile_bands,
)
from charts import make_line_chart
from components import (
    render_patient_header, render_prediction_card, render_shap_factors,
    render_alerts, render_day_over_day, render_projected_discharge,
    render_risk_scores, render_status_flags, render_checklist,
    render_readmission_gauge, render_gap_analysis,
)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Discharge Readiness Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 3.5rem; padding-left: 2.5rem; padding-right: 2.5rem; max-width: 100%; }
    h1, h2, h3 { font-weight: 500; }
    [data-testid="collapsedControl"] { display: none; }

    .patient-bar {
        background: #f8f8f7; border-radius: 12px; padding: 16px 24px;
        display: flex; align-items: center; gap: 16px;
        margin-bottom: 8px; border: 1px solid #e8e7e4;
    }
    .patient-avatar {
        width: 52px; height: 52px; border-radius: 50%;
        background: #e6f1fb; color: #185fa5;
        display: flex; align-items: center; justify-content: center;
        font-weight: 500; font-size: 17px; flex-shrink: 0;
    }
    .patient-name { font-size: 18px; font-weight: 500; margin: 0; color: #1a1a1a; }
    .patient-sub { font-size: 13px; color: #6b6b68; margin: 2px 0 0; }
    .patient-meta { display: flex; gap: 28px; margin-left: auto; font-size: 12px; color: #6b6b68; }
    .patient-meta .meta-item { text-align: center; }
    .patient-meta .meta-val { font-size: 16px; font-weight: 500; color: #1a1a1a; display: block; }

    .score-card {
        background: #f8f8f7; border-radius: 12px; padding: 20px 24px;
        border: 1px solid #e8e7e4; height: 100%;
    }
    .score-label {
        font-size: 11px; color: #898781; text-transform: uppercase;
        letter-spacing: 0.5px; margin: 0 0 10px;
    }
    .score-num { font-size: 36px; font-weight: 500; line-height: 1; }
    .score-green { color: #0f6e56; }
    .score-amber { color: #854f0b; }
    .score-red { color: #a32d2d; }

    .badge { display: inline-block; padding: 4px 14px; border-radius: 8px; font-size: 13px; font-weight: 500; margin-top: 6px; }
    .badge-green { background: #e1f5ee; color: #0f6e56; }
    .badge-amber { background: #faeeda; color: #854f0b; }
    .badge-red { background: #fcebeb; color: #a32d2d; }

    .factor-list { list-style: none; padding: 0; margin: 0; }
    .factor-list li { font-size: 13px; padding: 8px 0; border-bottom: 1px solid #f0efec; color: #52514e; display: flex; align-items: center; gap: 8px; }
    .factor-list li:last-child { border-bottom: none; }
    .factor-icon { font-size: 15px; flex-shrink: 0; }
    .factor-ok { color: #0f6e56; }
    .factor-warn { color: #854f0b; }

    .alert-box { background: #faeeda; border: 1px solid #f0d9a8; border-radius: 12px; padding: 14px 20px; margin-bottom: 12px; }
    .alert-box h4 { font-size: 13px; font-weight: 500; color: #854f0b; margin: 0 0 6px; }
    .alert-box p { font-size: 13px; color: #854f0b; margin: 3px 0; }

    .flag-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
    .flag { padding: 6px 14px; border-radius: 8px; font-size: 13px; font-weight: 500; }
    .flag-green { background: #e1f5ee; color: #0f6e56; }
    .flag-amber { background: #faeeda; color: #854f0b; }
    .flag-red { background: #fcebeb; color: #a32d2d; }

    .checklist { list-style: none; padding: 0; margin: 0; }
    .checklist li { font-size: 13px; padding: 5px 0; border-bottom: 1px solid #f0efec; display: flex; align-items: center; gap: 8px; color: #52514e; }
    .checklist li:last-child { border-bottom: none; }
    .check-met { color: #0f6e56; }
    .check-unmet { color: #a32d2d; }

    .section-head { font-size: 15px; font-weight: 500; color: #1a1a1a; margin: 20px 0 10px; padding: 0; }
    .conf-text { font-size: 12px; color: #898781; margin: 4px 0 0; }

    .donut-ring {
        width: 110px; height: 110px; border-radius: 50%; flex-shrink: 0;
        display: flex; align-items: center; justify-content: center;
        position: relative;
    }
    .donut-ring .donut-val { font-size: 26px; font-weight: 500; }
    .donut-ring .donut-unit { font-size: 10px; color: #898781; position: absolute; bottom: 28px; }

    .progress-bar-wrap { height: 8px; background: #f0efec; border-radius: 4px; overflow: hidden; margin-bottom: 8px; }
    .progress-bar-fill { height: 100%; border-radius: 4px; transition: width 0.3s ease; }
    .criteria-count { font-size: 12px; font-weight: 500; color: #898781; margin-bottom: 6px; }

    .gap-item {
        display: flex; align-items: center; gap: 10px; padding: 7px 0;
        border-bottom: 1px solid #f0efec; font-size: 13px;
    }
    .gap-item:last-child { border-bottom: none; }
    .gap-icon { width: 20px; height: 20px; border-radius: 6px; display: flex;
        align-items: center; justify-content: center; font-size: 11px;
        font-weight: 600; flex-shrink: 0; }
    .gap-icon-met { background: #e1f5ee; color: #0f6e56; }
    .gap-icon-unmet { background: #fcebeb; color: #a32d2d; }
    .gap-icon-unknown { background: #faeeda; color: #854f0b; }
    .gap-label { flex: 1; color: #52514e; font-weight: 500; }
    .gap-eta { font-size: 12px; font-weight: 500; white-space: nowrap; }

    /* ── Investigations table ──────────────────────────────── */
    .inv-table { width: 100%; border-collapse: collapse; font-size: 13px; }
    .inv-table th {
        text-align: left; padding: 8px 12px; font-size: 11px;
        text-transform: uppercase; letter-spacing: 0.5px;
        color: #898781; border-bottom: 2px solid #e8e7e4; font-weight: 500;
    }
    .inv-table td { padding: 8px 12px; border-bottom: 1px solid #f0efec; color: #52514e; vertical-align: top; }
    .inv-table tr:last-child td { border-bottom: none; }
    .inv-flag {
        display: inline-block; padding: 2px 8px; border-radius: 6px;
        font-size: 11px; font-weight: 600; text-transform: uppercase;
    }
    .inv-flag-normal   { background: #e1f5ee; color: #0f6e56; }
    .inv-flag-high     { background: #fcebeb; color: #a32d2d; }
    .inv-flag-low      { background: #faeeda; color: #854f0b; }
    .inv-flag-critical { background: #a32d2d; color: #fff; }
    .inv-flag-info     { background: #e6f1fb; color: #185fa5; }
    .inv-cat {
        display: inline-block; padding: 2px 8px; border-radius: 6px;
        font-size: 11px; font-weight: 500; background: #f0efec; color: #52514e;
    }

    /* ── Treatment timeline ────────────────────────────────── */
    .tl-day {
        margin-bottom: 0; padding: 14px 0;
        border-bottom: 1px solid #f0efec;
    }
    .tl-day:last-child { border-bottom: none; }
    .tl-day-header {
        display: flex; align-items: center; gap: 12px; margin-bottom: 8px;
    }
    .tl-day-badge {
        display: inline-flex; align-items: center; justify-content: center;
        width: 60px; height: 28px; border-radius: 8px;
        font-size: 12px; font-weight: 600; background: #e6f1fb; color: #185fa5;
    }
    .tl-phase {
        display: inline-block; padding: 3px 10px; border-radius: 6px;
        font-size: 11px; font-weight: 600;
    }
    .tl-phase-icu      { background: #fcebeb; color: #a32d2d; }
    .tl-phase-stepdown { background: #faeeda; color: #854f0b; }
    .tl-phase-ward     { background: #e1f5ee; color: #0f6e56; }
    .tl-items { margin: 0; padding: 0 0 0 16px; list-style: none; }
    .tl-items li {
        font-size: 13px; color: #52514e; padding: 3px 0;
        display: flex; align-items: flex-start; gap: 8px;
    }
    .tl-cat-icon { flex-shrink: 0; width: 18px; text-align: center; }
    .tl-status {
        display: inline-block; padding: 1px 6px; border-radius: 4px;
        font-size: 10px; font-weight: 500; margin-left: 6px;
    }
    .tl-status-started   { background: #e6f1fb; color: #185fa5; }
    .tl-status-continued { background: #f0efec; color: #898781; }
    .tl-status-stopped   { background: #fcebeb; color: #a32d2d; }
    .tl-status-completed { background: #e1f5ee; color: #0f6e56; }
    .tl-status-active    { background: #faeeda; color: #854f0b; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
patients_df = load_patient_list()

if patients_df.empty:
    st.error("No patients found. Check database connection.")
    st.markdown("---")
    st.markdown("**Database settings**")
    db_host = st.text_input("Host", value="localhost")
    db_user = st.text_input("User", value="root")
    db_pass = st.text_input("Password", type="password")
    db_name = st.text_input("Database", value="cabg_patients")
    if st.button("Connect"):
        reconnect_with_config(db_host, db_user, db_pass, db_name)
        st.rerun()
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# PATIENT SELECTOR (searchable, with readiness label)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=600)
def _compute_patient_labels(_patients_df):
    """Compute readiness labels for all patients (cached 10 min)."""
    labels = {}
    for _, row in _patients_df.iterrows():
        pid = row["patient_id"]
        try:
            vdf = load_vitals(pid)
            if vdf.empty:
                labels[pid] = "?"
                continue
            pred = get_prediction(row, vdf)
            lbl = pred.get("label", "?")
            if lbl == "Ready":
                labels[pid] = "R"
            elif lbl == "Borderline":
                labels[pid] = "B"
            elif lbl == "Not ready":
                labels[pid] = "N"
            else:
                labels[pid] = "?"
        except Exception:
            labels[pid] = "?"
    return labels

readiness_labels = _compute_patient_labels(patients_df)

# Emoji-style indicators for the dropdown
_LABEL_ICONS = {"R": "🟢", "B": "🟡", "N": "🔴", "?": "⚪"}

patient_options = {
    row["patient_id"]: (
        f"{_LABEL_ICONS.get(readiness_labels.get(row['patient_id'], '?'), '⚪')} "
        f"{row['first_name']} {row['last_name']} "
        f"(MRN: {row['mrn']}) — Bed {row['ward']}-{row['bed_number']}"
    )
    for _, row in patients_df.iterrows()
}

# Deep-link support: if ?patient_id=XXXX is in the URL, pre-select that patient
_qp = st.query_params
_linked_pid = None
if "patient_id" in _qp:
    try:
        _linked_pid = int(_qp["patient_id"])
    except (ValueError, TypeError):
        pass

_all_ids = list(patient_options.keys())
_default_index = 0
if _linked_pid and _linked_pid in _all_ids:
    _default_index = _all_ids.index(_linked_pid)

title_col, selector_col = st.columns([3, 2])
with title_col:
    st.markdown(
        '<h2 style="margin:0;font-size:20px;font-weight:500;">Discharge readiness dashboard</h2>',
        unsafe_allow_html=True,
    )
with selector_col:
    selected_id = st.selectbox(
        "Search by name, MRN, or bed",
        options=_all_ids,
        index=_default_index,
        format_func=lambda x: patient_options[x],
        label_visibility="collapsed",
    )


# ══════════════════════════════════════════════════════════════════════════════
# LOAD SELECTED PATIENT
# ══════════════════════════════════════════════════════════════════════════════
patient = patients_df[patients_df["patient_id"] == selected_id].iloc[0]
vitals_df = load_vitals(selected_id)

if vitals_df.empty:
    st.error("No vitals data found for this patient.")
    st.stop()

latest = vitals_df.iloc[-1]
current_post_op_day = int(latest["post_op_day"])


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: PATIENT HEADER
# ══════════════════════════════════════════════════════════════════════════════
render_patient_header(patient, current_post_op_day)

# Consistent vertical spacing between all top sections
SECTION_GAP = "<div style='margin-top:14px;'></div>"

st.markdown(SECTION_GAP, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: DAY-OVER-DAY CHANGES (since yesterday)
# ══════════════════════════════════════════════════════════════════════════════
changes = day_over_day_changes(vitals_df)
render_day_over_day(changes)

st.markdown(SECTION_GAP, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: PREDICTION + READMISSION RISK + SHAP + PROJECTED DISCHARGE
# ══════════════════════════════════════════════════════════════════════════════
pred = get_prediction(patient, vitals_df)
factors = get_shap_factors(patient, vitals_df)
projection = project_discharge_date(vitals_df)
readmission = get_readmission_risk(patient, vitals_df)

col_left, col_right = st.columns(2)
with col_left:
    render_prediction_card(pred)
    st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
    render_readmission_gauge(readmission)
    st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
    render_projected_discharge(projection)
with col_right:
    render_shap_factors(factors)
    st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
    render_gap_analysis(projection)

st.markdown(SECTION_GAP, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: ALERTS
# ══════════════════════════════════════════════════════════════════════════════
alerts = generate_alerts(vitals_df)
render_alerts(alerts)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: COMPLICATION RISK SCORES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Complication risk assessment</p>', unsafe_allow_html=True)
risks = get_complication_risks(patient, vitals_df)
# Filter out 30-day readmission — it's shown prominently in the donut gauge above
complication_risks = [r for r in risks if r["name"] != "30-day readmission"]
render_risk_scores(complication_risks)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: INVESTIGATIONS & TESTS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Investigations & tests</p>', unsafe_allow_html=True)

inv_df = load_investigations(selected_id)
if inv_df.empty:
    st.info("No investigation records available for this patient.")
else:
    # Filter by day
    inv_days = sorted(inv_df["post_op_day"].unique())
    inv_day_filter = st.selectbox(
        "Filter by post-op day",
        options=["All days"] + [f"POD {d}" for d in inv_days],
        key="inv_day_filter",
    )
    if inv_day_filter != "All days":
        sel_day = int(inv_day_filter.replace("POD ", ""))
        filtered_inv = inv_df[inv_df["post_op_day"] == sel_day]
    else:
        filtered_inv = inv_df

    # Build HTML table
    _CAT_ICONS = {"imaging": "📷", "cardiac": "❤️", "lab": "🧪", "micro": "🔬", "bedside": "🩺"}
    rows_html = ""
    for _, r in filtered_inv.iterrows():
        cat_icon = _CAT_ICONS.get(r["category"], "📋")
        flag_cls = f"inv-flag-{r['flag']}"
        rows_html += (
            f"<tr>"
            f"<td><strong>POD {r['post_op_day']}</strong></td>"
            f"<td>{r['test_name']}</td>"
            f"<td><span class='inv-cat'>{cat_icon} {r['category']}</span></td>"
            f"<td>{r['result']}</td>"
            f"<td><span class='inv-flag {flag_cls}'>{r['flag']}</span></td>"
            f"</tr>"
        )

    st.markdown(
        f"""<div class="score-card" style="overflow-x:auto;">
        <table class="inv-table">
            <thead><tr>
                <th>Day</th><th>Test</th><th>Category</th><th>Result</th><th>Flag</th>
            </tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown(SECTION_GAP, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: TREATMENT & COURSE (day-by-day timeline)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Treatment & course — day by day</p>', unsafe_allow_html=True)

tx_df = load_treatment_log(selected_id)
if tx_df.empty:
    st.info("No treatment records available for this patient.")
else:
    _PHASE_CLS = {"ICU": "tl-phase-icu", "Step-down": "tl-phase-stepdown", "Ward": "tl-phase-ward"}
    _CAT_TX_ICONS = {"medication": "💊", "procedure": "🔧", "milestone": "🏁", "observation": "👁️"}
    _STATUS_CLS = {
        "started": "tl-status-started", "continued": "tl-status-continued",
        "stopped": "tl-status-stopped", "completed": "tl-status-completed",
        "active": "tl-status-active",
    }

    tx_days = sorted(tx_df["post_op_day"].unique())

    timeline_html = ""
    for day_num in tx_days:
        day_rows = tx_df[tx_df["post_op_day"] == day_num]
        phase = day_rows.iloc[0]["phase"] if not day_rows.empty else "Ward"
        phase_cls = _PHASE_CLS.get(phase, "tl-phase-ward")

        items_html = ""
        for _, r in day_rows.iterrows():
            cat_icon = _CAT_TX_ICONS.get(r["category"], "📋")
            status_cls = _STATUS_CLS.get(r["status"], "tl-status-active")
            items_html += (
                f"<li>"
                f"<span class='tl-cat-icon'>{cat_icon}</span>"
                f"<span>{r['item_text']}"
                f"<span class='tl-status {status_cls}'>{r['status']}</span>"
                f"</span></li>"
            )

        timeline_html += (
            f"<div class='tl-day'>"
            f"<div class='tl-day-header'>"
            f"<span class='tl-day-badge'>POD {day_num}</span>"
            f"<span class='tl-phase {phase_cls}'>{phase}</span>"
            f"</div>"
            f"<ul class='tl-items'>{items_html}</ul>"
            f"</div>"
        )

    st.markdown(
        f'<div class="score-card">{timeline_html}</div>',
        unsafe_allow_html=True,
    )

st.markdown(SECTION_GAP, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: VITAL SIGNS CHARTS (with age-group comparison)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Vital signs — post-op trend</p>', unsafe_allow_html=True)

# Load age-group comparison data
age_group = get_age_group(int(patient["age"]))
all_data = load_patients_with_vitals()

# Toggle for showing comparison bands
show_comparison = st.checkbox(
    f"Show {age_group} age group comparison bands",
    value=True,
    help="Shaded band = 25th–75th percentile for patients in the same age group. Dashed line = median.",
)

for i in range(0, len(VITAL_CHARTS), 2):
    cols = st.columns(2)
    for j, col in enumerate(cols):
        idx = i + j
        if idx >= len(VITAL_CHARTS):
            break
        chart_def = VITAL_CHARTS[idx]
        with col:
            st.markdown(f"**{chart_def['title']}** ({chart_def['unit']})")

            # Compute percentile bands if enabled and it's a single-metric chart
            bands = None
            if show_comparison and len(chart_def["columns"]) == 1 and not all_data.empty:
                bands = compute_percentile_bands(all_data, age_group, chart_def["columns"][0])

            fig = make_line_chart(
                vitals_df, "post_op_day",
                chart_def["columns"],
                chart_def["colors"],
                y_range=chart_def.get("y_range"),
                normal_band=chart_def.get("normal_band"),
                names=chart_def.get("names"),
                percentile_bands=bands,
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9: LAB VALUES & CLINICAL SCORES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Lab values & clinical scores</p>', unsafe_allow_html=True)

for i in range(0, len(LAB_CHARTS), 2):
    cols = st.columns(2)
    for j, col in enumerate(cols):
        idx = i + j
        if idx >= len(LAB_CHARTS):
            break
        chart_def = LAB_CHARTS[idx]
        with col:
            st.markdown(f"**{chart_def['title']}** ({chart_def['unit']})")

            bands = None
            if show_comparison and len(chart_def["columns"]) == 1 and not all_data.empty:
                bands = compute_percentile_bands(all_data, age_group, chart_def["columns"][0])

            fig = make_line_chart(
                vitals_df, "post_op_day",
                chart_def["columns"],
                chart_def["colors"],
                y_range=chart_def.get("y_range"),
                normal_band=chart_def.get("normal_band"),
                names=chart_def.get("names"),
                percentile_bands=bands,
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10: STATUS FLAGS + CHECKLIST
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Current status & discharge criteria</p>', unsafe_allow_html=True)

col_a, col_b = st.columns(2)
with col_a:
    render_status_flags(latest)
with col_b:
    checklist = evaluate_checklist(vitals_df)
    render_checklist(checklist)


# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
footer1, footer2 = st.columns([4, 1])
with footer1:
    st.markdown(
        '<p style="font-size:11px;color:#898781;">'
        'CABG Discharge Readiness Dashboard — Prototype v1.0 — '
        'Predictions are for demonstration purposes only<br>'
        f'Model: XGBoost v1.0 (placeholder) · Data: live from MySQL · '
        f'Age group: {age_group}</p>',
        unsafe_allow_html=True,
    )
with footer2:
    _ft_col1, _ft_col2 = st.columns(2)
    with _ft_col1:
        with st.popover("⚙ Database settings"):
            db_host = st.text_input("Host", value="localhost", key="db_host_pop")
            db_user = st.text_input("User", value="root", key="db_user_pop")
            db_pass = st.text_input("Password", type="password", key="db_pass_pop")
            db_name = st.text_input("Database", value="cabg_patients", key="db_name_pop")
            if st.button("Reconnect"):
                reconnect_with_config(db_host, db_user, db_pass, db_name)
                st.rerun()
    with _ft_col2:
        with st.popover("🔄 Retrain models"):
            st.markdown(
                "Retrain all 5 XGBoost models using **all historical patients** "
                "in the database (including patients discharged from the dashboard)."
            )
            st.caption(f"Current model files in: `models/`")
            if st.button("Retrain now", type="primary", key="retrain_btn"):
                from retrain import retrain_all
                engine = get_connection()
                if engine is None:
                    st.error("No database connection.")
                else:
                    with st.spinner("Retraining models — this may take a minute..."):
                        result = retrain_all(engine, log_fn=lambda msg: None)
                    if result["success"]:
                        st.success(result["message"])
                        for m in result["metrics"]:
                            st.markdown(
                                f"**{m['name']}** — AUC: `{m['auc']}` · F1: `{m['f1']}` · "
                                f"Samples: {m['train_samples']+m['test_samples']}"
                            )
                        # Clear caches so predictions use new models
                        clear_all_caches()
                    else:
                        st.error(result["message"])

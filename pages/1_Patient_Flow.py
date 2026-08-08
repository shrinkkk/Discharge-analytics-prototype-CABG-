"""
Patient Flow & Bed Management Dashboard.

Provides ward-level overview of bed occupancy, discharge pipeline,
capacity forecasting, and patient admit/discharge operations.
"""

import streamlit as st
import pandas as pd
from datetime import date, timedelta

from database import (
    load_patient_list, load_vitals, load_ward_capacity, load_bed_occupancy,
    get_next_patient_id, discharge_patient, admit_patient, clear_all_caches,
    reconnect_with_config, get_connection,
)
from predictions import get_prediction
from clinical_logic import project_discharge_date
from patient_management import generate_synthetic_patient


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Patient Flow & Bed Management",
    page_icon="🛏️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 3.5rem; padding-left: 2.5rem; padding-right: 2.5rem; max-width: 100%; }
    h1, h2, h3 { font-weight: 500; }

    /* Ward occupancy cards */
    .ward-card {
        border-radius: 12px; padding: 16px 20px;
        border: 1px solid #e8e7e4; text-align: center;
        height: 100%;
    }
    .ward-card-green { background: #e1f5ee; border-color: #0f6e56; }
    .ward-card-amber { background: #faeeda; border-color: #eda100; }
    .ward-card-red   { background: #fcebeb; border-color: #e34948; }
    .ward-name { font-size: 16px; font-weight: 600; margin: 0 0 4px; color: #1a1a1a; }
    .ward-type { font-size: 11px; color: #898781; text-transform: uppercase; letter-spacing: 0.5px; margin: 0 0 8px; }
    .ward-count { font-size: 28px; font-weight: 500; margin: 0; }
    .ward-count-green { color: #0f6e56; }
    .ward-count-amber { color: #854f0b; }
    .ward-count-red   { color: #a32d2d; }
    .ward-bar-wrap { height: 6px; background: #f0efec; border-radius: 3px; overflow: hidden; margin-top: 8px; }
    .ward-bar-fill { height: 100%; border-radius: 3px; }
    .ward-bar-green { background: #0f6e56; }
    .ward-bar-amber { background: #eda100; }
    .ward-bar-red   { background: #e34948; }

    /* Bed map */
    .bed-grid { display: flex; flex-wrap: wrap; gap: 6px; }
    .bed-cell {
        width: 48px; height: 48px; border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        font-size: 11px; font-weight: 600; cursor: default;
        border: 1px solid #e8e7e4; position: relative;
    }
    .bed-empty  { background: #f8f8f7; color: #898781; }
    .bed-ready  { background: #e1f5ee; color: #0f6e56; border-color: #0f6e56; }
    .bed-border { background: #faeeda; color: #854f0b; border-color: #eda100; }
    .bed-notready { background: #fcebeb; color: #a32d2d; border-color: #e34948; }
    .bed-tooltip {
        visibility: hidden; position: absolute; bottom: 110%; left: 50%;
        transform: translateX(-50%); background: #1a1a1a; color: #fff;
        padding: 4px 8px; border-radius: 6px; font-size: 10px;
        white-space: nowrap; z-index: 10;
    }
    .bed-cell:hover .bed-tooltip { visibility: visible; }

    /* Summary cards */
    .summary-card {
        background: #f8f8f7; border-radius: 12px; padding: 16px 20px;
        border: 1px solid #e8e7e4; text-align: center;
    }
    .summary-label { font-size: 11px; color: #898781; text-transform: uppercase; letter-spacing: 0.5px; margin: 0 0 4px; }
    .summary-val { font-size: 32px; font-weight: 500; margin: 0; color: #1a1a1a; }
    .summary-sub { font-size: 12px; color: #898781; margin: 2px 0 0; }

    /* Pipeline buckets */
    .pipeline-bucket {
        background: #f8f8f7; border-radius: 12px; padding: 14px 18px;
        border: 1px solid #e8e7e4; height: 100%;
    }
    .pipeline-title { font-size: 13px; font-weight: 600; margin: 0 0 6px; display: flex; align-items: center; gap: 6px; }
    .pipeline-count { display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px; border-radius: 50%; font-size: 11px; font-weight: 600; }
    .pipeline-patient { font-size: 12px; color: #52514e; padding: 3px 0; border-bottom: 1px solid #f0efec; }
    .pipeline-patient:last-child { border-bottom: none; }

    /* Alerts */
    .flow-alert {
        padding: 10px 16px; border-radius: 10px; margin-bottom: 8px;
        font-size: 13px; display: flex; align-items: center; gap: 8px;
    }
    .flow-alert-warn { background: #faeeda; border: 1px solid #f0d9a8; color: #854f0b; }
    .flow-alert-crit { background: #fcebeb; border: 1px solid #e8b4b4; color: #a32d2d; }
    .flow-alert-info { background: #e6f1fb; border: 1px solid #b8d4f0; color: #185fa5; }

    .section-head { font-size: 15px; font-weight: 500; color: #1a1a1a; margin: 20px 0 10px; padding: 0; }

    /* Patient table */
    .pt-table { width: 100%; border-collapse: collapse; font-size: 13px; }
    .pt-table th {
        text-align: left; padding: 8px 12px; font-size: 11px;
        text-transform: uppercase; letter-spacing: 0.5px;
        color: #898781; border-bottom: 2px solid #e8e7e4; font-weight: 500;
    }
    .pt-table td { padding: 8px 12px; border-bottom: 1px solid #f0efec; color: #52514e; vertical-align: middle; }
    .pt-table tr:last-child td { border-bottom: none; }
    .pt-label {
        display: inline-block; padding: 2px 10px; border-radius: 6px;
        font-size: 11px; font-weight: 600; text-transform: uppercase;
    }
    .pt-label-ready { background: #e1f5ee; color: #0f6e56; }
    .pt-label-borderline { background: #faeeda; color: #854f0b; }
    .pt-label-notready { background: #fcebeb; color: #a32d2d; }

    /* Patient name links */
    a.pt-link {
        color: #2a78d6; text-decoration: none; font-weight: 500;
    }
    a.pt-link:hover { text-decoration: underline; }
</style>
""", unsafe_allow_html=True)


# ── Helper: build a link to a patient's dashboard profile ────────────────────
def _patient_link(pid, name):
    """Return an HTML <a> tag linking to the main dashboard with this patient selected."""
    return f'<a class="pt-link" href="/?patient_id={pid}" target="_self">{name}</a>'


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
patients_df = load_patient_list()
ward_cap_df = load_ward_capacity()
occupancy_df = load_bed_occupancy()

if patients_df.empty:
    st.error("No patients found. Check database connection.")
    st.markdown("---")
    db_host = st.text_input("Host", value="localhost")
    db_user = st.text_input("User", value="root")
    db_pass = st.text_input("Password", type="password")
    db_name = st.text_input("Database", value="cabg_patients")
    if st.button("Connect"):
        reconnect_with_config(db_host, db_user, db_pass, db_name)
        st.rerun()
    st.stop()

if ward_cap_df.empty:
    st.warning(
        "Ward capacity table not found. Run the updated `schema.sql` to create it:\n\n"
        "```\nmysql -u root -p < schema.sql\n```"
    )
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE ALL PATIENT PREDICTIONS (cached)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=600)
def _compute_all_predictions(_patients_df):
    """Compute discharge predictions for all active patients. Cached 10 min."""
    results = {}
    for _, row in _patients_df.iterrows():
        pid = row["patient_id"]
        try:
            vdf = load_vitals(pid)
            if vdf.empty:
                results[pid] = {"label": "?", "score": 0, "confidence": 0, "post_op_day": 0, "projected_day": None}
                continue
            pred = get_prediction(row, vdf)
            proj = project_discharge_date(vdf)
            current_day = int(vdf.iloc[-1]["post_op_day"])
            results[pid] = {
                "label": pred.get("label", "?"),
                "score": pred.get("score", 0),
                "confidence": pred.get("confidence", 0),
                "post_op_day": current_day,
                "projected_day": proj.get("projected_day"),
                "proj_confidence": proj.get("confidence", "low"),
            }
        except Exception:
            results[pid] = {"label": "?", "score": 0, "confidence": 0, "post_op_day": 0, "projected_day": None}
    return results


predictions = _compute_all_predictions(patients_df)


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    '<h2 style="margin:0 0 8px;font-size:20px;font-weight:500;">Patient flow & bed management</h2>',
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: SUMMARY METRICS
# ══════════════════════════════════════════════════════════════════════════════
total_beds = int(ward_cap_df["total_beds"].sum())
occupied = len(patients_df)
available = total_beds - occupied
occupancy_pct = round(100 * occupied / total_beds) if total_beds > 0 else 0

ready_count = sum(1 for p in predictions.values() if p["label"] == "Ready")
borderline_count = sum(1 for p in predictions.values() if p["label"] == "Borderline")

today = date.today()
discharge_next_3d = 0
for pid, pred in predictions.items():
    proj_day = pred.get("projected_day")
    pod = pred.get("post_op_day", 0)
    if proj_day is not None and (proj_day - pod) <= 3:
        discharge_next_3d += 1

cols = st.columns(5)
metrics = [
    ("Total beds", total_beds, f"{len(ward_cap_df)} wards"),
    ("Occupied", occupied, f"{occupancy_pct}% occupancy"),
    ("Available", available, "beds free now"),
    ("Ready to discharge", ready_count, f"+{borderline_count} borderline"),
    ("Discharge ≤3 days", discharge_next_3d, "projected"),
]
for col, (label, val, sub) in zip(cols, metrics):
    with col:
        st.markdown(
            f'<div class="summary-card">'
            f'<p class="summary-label">{label}</p>'
            f'<p class="summary-val">{val}</p>'
            f'<p class="summary-sub">{sub}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: WARD OCCUPANCY CARDS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Ward occupancy</p>', unsafe_allow_html=True)

ward_type_labels = {"icu": "ICU", "stepdown": "Step-down", "general": "General ward"}

# Compute per-ward occupancy
ward_stats = {}
for _, wrow in ward_cap_df.iterrows():
    w = wrow["ward"]
    total = int(wrow["total_beds"])
    occ = len(occupancy_df[occupancy_df["ward"] == w]) if not occupancy_df.empty else 0
    pct = round(100 * occ / total) if total > 0 else 0
    if pct >= 90:
        color = "red"
    elif pct >= 70:
        color = "amber"
    else:
        color = "green"
    ward_stats[w] = {"total": total, "occupied": occ, "pct": pct, "color": color,
                     "type": wrow.get("ward_type", "general")}

# Render ward cards in groups of 4
ward_list = list(ward_stats.items())
for i in range(0, len(ward_list), 4):
    cols = st.columns(4)
    for j, col in enumerate(cols):
        idx = i + j
        if idx >= len(ward_list):
            break
        ward_name, ws = ward_list[idx]
        with col:
            st.markdown(
                f'<div class="ward-card ward-card-{ws["color"]}">'
                f'<p class="ward-name">Ward {ward_name}</p>'
                f'<p class="ward-type">{ward_type_labels.get(ws["type"], ws["type"])}</p>'
                f'<p class="ward-count ward-count-{ws["color"]}">{ws["occupied"]}/{ws["total"]}</p>'
                f'<div class="ward-bar-wrap">'
                f'<div class="ward-bar-fill ward-bar-{ws["color"]}" style="width:{ws["pct"]}%;"></div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: BED MAP
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Bed map</p>', unsafe_allow_html=True)

# Build a lookup: (ward, bed_number) → patient info
bed_patient_map = {}
if not occupancy_df.empty:
    for _, orow in occupancy_df.iterrows():
        key = (orow["ward"], int(orow["bed_number"]))
        pid = int(orow["patient_id"])
        label = predictions.get(pid, {}).get("label", "?")
        bed_patient_map[key] = {
            "pid": pid,
            "name": f"{orow['first_name']} {orow['last_name']}",
            "label": label,
        }

_BED_LABEL_CLS = {"Ready": "bed-ready", "Borderline": "bed-border", "Not ready": "bed-notready"}

for ward_name, ws in ward_stats.items():
    # Show beds up to max(capacity, highest occupied bed) so no patient is invisible
    max_occupied_bed = max(
        (bed for (w, bed) in bed_patient_map if w == ward_name),
        default=0,
    )
    num_beds_to_show = max(ws["total"], max_occupied_bed)

    beds_html = ""
    for bed_num in range(1, num_beds_to_show + 1):
        key = (ward_name, bed_num)
        if key in bed_patient_map:
            info = bed_patient_map[key]
            cls = _BED_LABEL_CLS.get(info["label"], "bed-notready")
            beds_html += (
                f'<a href="/?patient_id={info["pid"]}" target="_self" style="text-decoration:none;">'
                f'<div class="bed-cell {cls}">'
                f'{bed_num}'
                f'<span class="bed-tooltip">{info["name"]} — {info["label"]}</span>'
                f'</div></a>'
            )
        else:
            beds_html += f'<div class="bed-cell bed-empty">{bed_num}</div>'

    st.markdown(
        f'<div style="margin-bottom:12px;">'
        f'<span style="font-size:12px;font-weight:600;color:#52514e;">Ward {ward_name}</span>'
        f'<div class="bed-grid" style="margin-top:4px;">{beds_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

# Legend
st.markdown(
    '<div style="display:flex;gap:16px;font-size:11px;color:#898781;margin-top:4px;">'
    '<span><span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:#e1f5ee;border:1px solid #0f6e56;"></span> Ready</span>'
    '<span><span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:#faeeda;border:1px solid #eda100;"></span> Borderline</span>'
    '<span><span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:#fcebeb;border:1px solid #e34948;"></span> Not ready</span>'
    '<span><span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:#f8f8f7;border:1px solid #e8e7e4;"></span> Empty</span>'
    '</div>',
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: DISCHARGE PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Discharge pipeline</p>', unsafe_allow_html=True)

# Bucket patients by projected days to discharge
buckets = {"today": [], "1_2": [], "3_5": [], "5_plus": []}
for _, row in patients_df.iterrows():
    pid = int(row["patient_id"])
    pred = predictions.get(pid, {})
    proj_day = pred.get("projected_day")
    pod = pred.get("post_op_day", 0)
    name = f"{row['first_name']} {row['last_name']}"
    label = pred.get("label", "?")
    entry = (pid, name)

    if label == "Ready":
        buckets["today"].append(entry)
    elif proj_day is not None:
        days_left = proj_day - pod
        if days_left <= 2:
            buckets["1_2"].append(entry)
        elif days_left <= 5:
            buckets["3_5"].append(entry)
        else:
            buckets["5_plus"].append(entry)
    else:
        buckets["5_plus"].append(entry)

bucket_defs = [
    ("today", "Discharge today", "#0f6e56", "#e1f5ee"),
    ("1_2", "1–2 days", "#185fa5", "#e6f1fb"),
    ("3_5", "3–5 days", "#854f0b", "#faeeda"),
    ("5_plus", "5+ days", "#a32d2d", "#fcebeb"),
]

cols = st.columns(4)
for col, (key, title, fg, bg) in zip(cols, bucket_defs):
    with col:
        patients_in_bucket = buckets[key]
        count = len(patients_in_bucket)
        items_html = "".join(
            f'<div class="pipeline-patient">{_patient_link(pid, n)}</div>'
            for pid, n in patients_in_bucket[:8]
        )
        if count > 8:
            items_html += f'<div class="pipeline-patient" style="color:#898781;">+{count - 8} more</div>'
        st.markdown(
            f'<div class="pipeline-bucket">'
            f'<p class="pipeline-title">'
            f'<span class="pipeline-count" style="background:{bg};color:{fg};">{count}</span>'
            f'{title}</p>'
            f'{items_html}'
            f'</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: CAPACITY FORECAST (next 14 days)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Capacity forecast — next 14 days</p>', unsafe_allow_html=True)

import plotly.graph_objects as go

# Build forecast: for each future day, count how many patients are projected to have discharged
forecast_days = list(range(15))
available_optimistic = []   # all projected discharges happen on time
available_expected = []     # weighted by confidence
available_conservative = [] # only high-confidence discharges

for fd in forecast_days:
    discharged_opt = 0
    discharged_exp = 0.0
    discharged_con = 0
    for pid, pred in predictions.items():
        proj_day = pred.get("projected_day")
        pod = pred.get("post_op_day", 0)
        conf = pred.get("confidence", 0)
        if proj_day is None:
            continue
        days_to_discharge = proj_day - pod
        if days_to_discharge <= fd:
            discharged_opt += 1
            # Weight by confidence (scale 0-100 → 0-1)
            discharged_exp += min(1.0, conf / 100.0) if conf else 0.3
            if conf and conf >= 75:
                discharged_con += 1
    available_optimistic.append(available + discharged_opt)
    available_expected.append(available + round(discharged_exp))
    available_conservative.append(available + discharged_con)

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=forecast_days, y=available_optimistic,
    mode="lines", name="Optimistic",
    line=dict(color="#0f6e56", width=1, dash="dot"),
    fill=None,
))
fig.add_trace(go.Scatter(
    x=forecast_days, y=available_expected,
    mode="lines+markers", name="Expected",
    line=dict(color="#2a78d6", width=2.5),
    marker=dict(size=4),
    fill="tonexty",
    fillcolor="rgba(42, 120, 214, 0.08)",
))
fig.add_trace(go.Scatter(
    x=forecast_days, y=available_conservative,
    mode="lines", name="Conservative",
    line=dict(color="#a32d2d", width=1, dash="dash"),
    fill="tonexty",
    fillcolor="rgba(42, 120, 214, 0.05)",
))
fig.add_hline(y=total_beds, line_dash="dot", line_color="#898781",
              annotation_text=f"Total capacity ({total_beds})",
              annotation_position="top right",
              annotation_font_size=10, annotation_font_color="#898781")
fig.update_layout(
    height=300,
    margin=dict(l=40, r=20, t=20, b=40),
    xaxis_title="Days from now",
    yaxis_title="Available beds",
    yaxis_range=[0, total_beds + 5],
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font_size=11),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#f0efec", zeroline=False),
    yaxis=dict(gridcolor="#f0efec", zeroline=False),
)
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: BOTTLENECK ALERTS
# ══════════════════════════════════════════════════════════════════════════════
alerts_html = ""

# Check for wards at or near capacity
for ward_name, ws in ward_stats.items():
    if ws["pct"] >= 100:
        alerts_html += (
            f'<div class="flow-alert flow-alert-crit">'
            f'<strong>⚠️ Ward {ward_name} at full capacity</strong> — '
            f'{ws["occupied"]}/{ws["total"]} beds occupied. No beds available for new admissions.'
            f'</div>'
        )
    elif ws["pct"] >= 85:
        alerts_html += (
            f'<div class="flow-alert flow-alert-warn">'
            f'<strong>⚡ Ward {ward_name} near capacity</strong> — '
            f'{ws["occupied"]}/{ws["total"]} beds ({ws["pct"]}%). Only {ws["total"] - ws["occupied"]} bed(s) available.'
            f'</div>'
        )

# Check for overdue discharges (Ready patients still admitted)
if ready_count > 0:
    alerts_html += (
        f'<div class="flow-alert flow-alert-info">'
        f'<strong>ℹ️ {ready_count} patient(s) ready for discharge</strong> — '
        f'Discharging these patients would free {ready_count} bed(s) immediately.'
        f'</div>'
    )

# Low capacity forecast
if available_expected[7] <= 5:
    alerts_html += (
        f'<div class="flow-alert flow-alert-warn">'
        f'<strong>📉 Low capacity projected</strong> — '
        f'Only ~{available_expected[7]} beds expected to be available in 7 days.'
        f'</div>'
    )

if alerts_html:
    st.markdown('<p class="section-head">Alerts</p>', unsafe_allow_html=True)
    st.markdown(alerts_html, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: ACTIVE PATIENTS TABLE (with discharge buttons)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Active patients</p>', unsafe_allow_html=True)

# Build table rows
_LABEL_CLS = {"Ready": "pt-label-ready", "Borderline": "pt-label-borderline", "Not ready": "pt-label-notready"}

table_rows = ""
for _, row in patients_df.iterrows():
    pid = row["patient_id"]
    pred = predictions.get(pid, {})
    label = pred.get("label", "?")
    score = pred.get("score", 0)
    confidence = pred.get("confidence", 0)
    pod = pred.get("post_op_day", 0)
    proj_day = pred.get("projected_day")

    if proj_day is not None:
        days_left = proj_day - pod
        proj_str = f"POD {proj_day} ({days_left}d)" if days_left > 0 else "Today"
    else:
        proj_str = "—"

    label_cls = _LABEL_CLS.get(label, "pt-label-notready")
    name = f"{row['first_name']} {row['last_name']}"
    table_rows += (
        f"<tr>"
        f"<td>{_patient_link(pid, name)}</td>"
        f"<td>{row['mrn']}</td>"
        f"<td>{row['ward']}-{row['bed_number']}</td>"
        f"<td>POD {pod}</td>"
        f"<td><span class='pt-label {label_cls}'>{label}</span></td>"
        f"<td>{score}%</td>"
        f"<td>{confidence}%</td>"
        f"<td>{proj_str}</td>"
        f"</tr>"
    )

st.markdown(
    f'<div style="border:1px solid #e8e7e4;border-radius:12px;padding:4px;overflow-x:auto;">'
    f'<table class="pt-table">'
    f'<thead><tr>'
    f'<th>Patient</th><th>MRN</th><th>Bed</th><th>Day</th>'
    f'<th>Status</th><th>Score</th><th>Confidence</th><th>Projected discharge</th>'
    f'</tr></thead>'
    f'<tbody>{table_rows}</tbody>'
    f'</table></div>',
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: DISCHARGE PATIENT
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Discharge a patient</p>', unsafe_allow_html=True)

# Only show Ready patients for quick discharge
ready_patients = [
    (int(row["patient_id"]), f"{row['first_name']} {row['last_name']} (MRN: {row['mrn']}) — Bed {row['ward']}-{row['bed_number']}")
    for _, row in patients_df.iterrows()
    if predictions.get(int(row["patient_id"]), {}).get("label") == "Ready"
]

all_patients_for_discharge = [
    (int(row["patient_id"]), f"{row['first_name']} {row['last_name']} (MRN: {row['mrn']}) — Bed {row['ward']}-{row['bed_number']}")
    for _, row in patients_df.iterrows()
]

dc_tab_ready, dc_tab_all = st.tabs(["Ready for discharge", "All patients"])

with dc_tab_ready:
    if not ready_patients:
        st.info("No patients currently marked as Ready for discharge.")
    else:
        for pid, display in ready_patients:
            col1, col2 = st.columns([5, 1])
            with col1:
                st.markdown(f"🟢 {display} &nbsp;[view profile](/?patient_id={pid})", unsafe_allow_html=True)
            with col2:
                if st.button("Discharge", key=f"dc_ready_{pid}"):
                    pod = predictions.get(pid, {}).get("post_op_day", 0)
                    if discharge_patient(pid, pod):
                        clear_all_caches()
                        st.success(f"Patient {pid} discharged successfully.")
                        st.rerun()
                    else:
                        st.error("Failed to discharge patient. Check database connection.")

with dc_tab_all:
    dc_pid = st.selectbox(
        "Select patient to discharge",
        options=[p[0] for p in all_patients_for_discharge],
        format_func=lambda x: next(d for p, d in all_patients_for_discharge if p == x),
        key="dc_all_select",
    )
    if dc_pid:
        pred_info = predictions.get(dc_pid, {})
        label = pred_info.get("label", "?")
        if label != "Ready":
            st.warning(f"This patient's status is **{label}**. Confirm you want to discharge early.")
        if st.button("Confirm discharge", key=f"dc_all_{dc_pid}"):
            pod = pred_info.get("post_op_day", 0)
            if discharge_patient(dc_pid, pod):
                clear_all_caches()
                st.success(f"Patient {dc_pid} discharged successfully.")
                st.rerun()
            else:
                st.error("Failed to discharge patient.")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9: ADMIT NEW PATIENT
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-head">Admit new patient</p>', unsafe_allow_html=True)

with st.expander("New patient admission form", expanded=False):
    st.caption(
        "Fill in patient details below. In the current prototype, clicking 'Admit' "
        "generates a complete synthetic patient with realistic vitals, investigations, "
        "and treatment data — the form fields are for demonstration purposes."
    )

    form_cols = st.columns(3)
    with form_cols[0]:
        new_first = st.text_input("First name", placeholder="e.g. Rajesh", key="admit_first")
        new_last = st.text_input("Last name", placeholder="e.g. Sharma", key="admit_last")
        new_age = st.number_input("Age", min_value=30, max_value=95, value=65, key="admit_age")
    with form_cols[1]:
        new_gender = st.selectbox("Gender", ["Male", "Female"], key="admit_gender")
        new_mrn = st.text_input("MRN", placeholder="Auto-generated", disabled=True, key="admit_mrn")

        # Diagnosis / procedure fields (cosmetic for now)
        st.selectbox("Procedure", ["CABG x3", "CABG x4", "CABG x2", "CABG x5"], key="admit_proc")
    with form_cols[2]:
        # Ward/bed selection with available beds
        available_wards = []
        for w, ws in ward_stats.items():
            if ws["occupied"] < ws["total"]:
                available_wards.append(w)

        if not available_wards:
            st.error("No beds available in any ward.")
        else:
            new_ward = st.selectbox("Ward", available_wards, key="admit_ward")

            # Find available beds in selected ward
            occupied_beds_in_ward = set()
            if not occupancy_df.empty:
                ward_occ = occupancy_df[occupancy_df["ward"] == new_ward]
                occupied_beds_in_ward = set(int(b) for b in ward_occ["bed_number"])

            total_in_ward = ward_stats[new_ward]["total"]
            free_beds = [b for b in range(1, total_in_ward + 1) if b not in occupied_beds_in_ward]

            if free_beds:
                new_bed = st.selectbox("Bed", free_beds, key="admit_bed")
            else:
                st.error("No free beds in this ward.")
                new_bed = None

        st.selectbox("Priority", ["Elective", "Urgent", "Emergency"], key="admit_priority")

    st.markdown("---")
    if st.button("Admit patient (synthetic)", type="primary", key="admit_btn",
                 disabled=(not available_wards or new_bed is None)):
        next_id = get_next_patient_id()
        patient_data, vitals_rows, inv_rows, tx_rows = generate_synthetic_patient(
            next_id, new_ward, new_bed
        )

        if admit_patient(patient_data, vitals_rows, inv_rows, tx_rows):
            clear_all_caches()
            st.success(
                f"Admitted **{patient_data['first_name']} {patient_data['last_name']}** "
                f"(ID: {next_id}) to Ward {new_ward}, Bed {new_bed}. "
                f"Archetype: {patient_data['archetype']}, POD {len(vitals_rows)}."
            )
            st.rerun()
        else:
            st.error("Failed to admit patient. Check database connection.")


# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
footer1, footer2 = st.columns([4, 1])
with footer1:
    st.markdown(
        '<p style="font-size:11px;color:#898781;">'
        'Patient Flow & Bed Management — Prototype v1.0 — '
        f'Total capacity: {total_beds} beds across {len(ward_cap_df)} wards · '
        f'Occupancy: {occupancy_pct}%</p>',
        unsafe_allow_html=True,
    )
with footer2:
    with st.popover("⚙ Database settings"):
        db_host = st.text_input("Host", value="localhost", key="flow_db_host")
        db_user = st.text_input("User", value="root", key="flow_db_user")
        db_pass = st.text_input("Password", type="password", key="flow_db_pass")
        db_name = st.text_input("Database", value="cabg_patients", key="flow_db_name")
        if st.button("Reconnect", key="flow_reconnect"):
            reconnect_with_config(db_host, db_user, db_pass, db_name)
            st.rerun()

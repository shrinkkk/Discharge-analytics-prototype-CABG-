"""
components.py — Reusable Streamlit UI components.

Each function renders a section of the dashboard using st.markdown()
with custom HTML/CSS. Keeps app.py clean and declarative.
"""

import streamlit as st
import pandas as pd
import math
from config import RISK_LEVELS


# ═══════════════════════════════════════════════════════════════════════════════
# PATIENT HEADER BAR
# ═══════════════════════════════════════════════════════════════════════════════

def render_patient_header(patient: pd.Series, current_post_op_day: int):
    """Render the patient info bar at the top of the dashboard."""
    initials = f"{patient['first_name'][0]}{patient['last_name'][0]}"
    comorbidities = str(patient.get("comorbidities", "None"))
    surgery_dt = pd.to_datetime(patient["surgery_date"])
    admission_dt = pd.to_datetime(patient["admission_date"])

    comorb_html = f" &middot; {comorbidities}" if comorbidities != "None" else ""

    st.markdown(f"""
    <div class="patient-bar">
        <div class="patient-avatar">{initials}</div>
        <div>
            <p class="patient-name">{patient['first_name']} {patient['last_name']}</p>
            <p class="patient-sub">
                {patient['gender']}, {patient['age']} yrs &middot;
                MRN: {patient['mrn']} &middot;
                Bed {patient['ward']}-{patient['bed_number']}{comorb_html}
            </p>
        </div>
        <div class="patient-meta">
            <div class="meta-item">Surgery<span class="meta-val">{surgery_dt.strftime('%b %d')}</span></div>
            <div class="meta-item">Post-op day<span class="meta-val">{current_post_op_day}</span></div>
            <div class="meta-item">Admitted<span class="meta-val">{admission_dt.strftime('%b %d')}</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION CARD
# ═══════════════════════════════════════════════════════════════════════════════

def render_prediction_card(pred: dict):
    """Render the discharge readiness card with label + confidence."""
    st.markdown(f"""
    <div class="score-card">
        <p class="score-label">Discharge readiness</p>
        <div style="display:flex;align-items:center;gap:18px;">
            <div class="score-{pred['class']} score-num">{pred['label']}</div>
            <div>
                <p class="conf-text" style="margin:0 0 4px;">{pred.get('met', '—')} of {pred.get('total', '—')} criteria met</p>
                <p class="conf-text" style="margin:0;">Model confidence: {pred['confidence']}%</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# READMISSION RISK DONUT GAUGE
# ═══════════════════════════════════════════════════════════════════════════════

def render_readmission_gauge(risk: dict):
    """Render the 30-day readmission risk as a prominent donut/ring gauge."""
    pct = risk["score_pct"]
    level = RISK_LEVELS[risk["level"]]
    color = level["color"]
    factors = risk.get("factors", [])

    # CSS conic gradient for the donut
    # The ring: colored arc for the score, light gray for the rest
    deg = round(pct * 3.6)  # 360 degrees * percentage

    factors_html = ""
    for f in factors[:4]:
        factors_html += f'<div style="font-size:12px;color:#6b6b68;padding:2px 0;">• {f}</div>'
    if not factors:
        factors_html = '<div style="font-size:12px;color:#6b6b68;">No significant risk factors</div>'

    st.markdown(f"""
    <div class="score-card">
        <p class="score-label">30-day readmission risk</p>
        <div style="display:flex;align-items:center;gap:20px;">
            <div class="donut-ring" style="background:
                radial-gradient(closest-side, #f8f8f7 78%, transparent 79% 100%),
                conic-gradient({color} {deg}deg, #f0efec {deg}deg);">
                <span class="donut-val" style="color:{color};">{pct}%</span>
            </div>
            <div style="flex:1;">
                <span class="badge" style="background:{level['bg']};color:{color};">{level['label']} risk</span>
                <div style="font-size:12px;color:#898781;margin:8px 0 4px;">
                    Probability of unplanned readmission within 30 days if discharged now.
                </div>
                {factors_html}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SHAP FACTORS CARD
# ═══════════════════════════════════════════════════════════════════════════════

def render_shap_factors(factors: list[tuple[str, str]]):
    """Render the top contributing factors card (full height to match stacked cards)."""
    items = ""
    for status, text in factors:
        icon = "✓" if status == "ok" else "⚠"
        css = "factor-ok" if status == "ok" else "factor-warn"
        items += f'<li><span class="factor-icon {css}">{icon}</span>{text}</li>'

    st.markdown(f"""
    <div class="score-card" style="min-height:100%;">
        <p class="score-label">Top contributing factors</p>
        <ul class="factor-list">{items}</ul>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ALERTS
# ═══════════════════════════════════════════════════════════════════════════════

def render_alerts(alerts: list[str]):
    """Render the attention-needed alert box. Only shown if alerts exist."""
    if not alerts:
        return
    alert_html = "".join(f"<p>⚠ {a}</p>" for a in alerts)
    st.markdown(f"""
    <div class="alert-box">
        <h4>⚠ Attention needed</h4>
        {alert_html}
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# DAY-OVER-DAY CHANGE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def render_day_over_day(changes: list[dict]):
    """Render the 'since yesterday' change summary as a compact row of pills."""
    if not changes:
        return

    pills = ""
    for c in changes:
        if c["direction"] == "improved":
            arrow = "↑" if c["delta"] > 0 else "↓"
            bg, color = "#e1f5ee", "#0f6e56"
        elif c["direction"] == "worsened":
            arrow = "↑" if c["delta"] > 0 else "↓"
            bg, color = "#fcebeb", "#a32d2d"
        else:
            arrow = "→"
            bg, color = "#f0efec", "#52514e"

        pills += (
            f'<span style="display:inline-flex;align-items:center;gap:4px;'
            f'padding:4px 10px;border-radius:6px;font-size:12px;font-weight:500;'
            f'background:{bg};color:{color};white-space:nowrap;">'
            f'{c["metric"]} {c["prev"]}→{c["curr"]} {arrow}'
            f'</span>'
        )

    st.markdown(f"""
    <div class="score-card" style="padding:14px 18px;">
        <p class="score-label">Since yesterday</p>
        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;">{pills}</div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PROJECTED DISCHARGE TIMELINE
# ═══════════════════════════════════════════════════════════════════════════════

def render_projected_discharge(projection: dict):
    """
    Render the projected discharge timeline bar:
    Admission ──── Today ──── Projected ready ──── Projected discharge
    """
    current = projection["current_day"]
    projected = projection["projected_day"]
    confidence = projection["confidence"]

    if projected is not None and projected > current:
        days_left = projected - current
        # Timeline bar
        total_span = max(projected + 1, current + 4)  # at least a few days ahead
        today_pct = round(current / total_span * 100)
        proj_pct = round(projected / total_span * 100)

        conf_color = {"high": "#0f6e56", "moderate": "#854f0b", "low": "#a32d2d"}[confidence]
        conf_label = {"high": "High confidence", "moderate": "Moderate confidence", "low": "Low confidence"}[confidence]

        st.markdown(f"""
        <div class="score-card" style="padding:14px 18px;">
            <p class="score-label">Projected discharge</p>
            <div style="display:flex;align-items:baseline;gap:12px;margin-bottom:10px;">
                <span style="font-size:28px;font-weight:500;color:#1a1a1a;">Day {projected}</span>
                <span style="font-size:13px;color:#6b6b68;">({days_left} day{'s' if days_left != 1 else ''} from now)</span>
                <span style="font-size:11px;color:{conf_color};margin-left:auto;">{conf_label}</span>
            </div>
            <div style="position:relative;height:8px;background:#f0efec;border-radius:4px;margin:8px 0 6px;">
                <div style="position:absolute;left:0;top:0;height:100%;width:{today_pct}%;background:#2a78d6;border-radius:4px 0 0 4px;"></div>
                <div style="position:absolute;left:{today_pct}%;top:0;height:100%;width:{proj_pct - today_pct}%;background:rgba(42,120,214,0.2);border-radius:0 4px 4px 0;"></div>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:11px;color:#898781;">
                <span>Day 1 (admission)</span>
                <span style="color:#2a78d6;font-weight:500;">Day {current} (today)</span>
                <span style="color:#0f6e56;font-weight:500;">Day {projected} (projected)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    elif projected is not None and projected <= current:
        st.markdown(f"""
        <div class="score-card" style="padding:14px 18px;">
            <p class="score-label">Projected discharge</p>
            <div style="display:flex;align-items:center;gap:10px;">
                <span style="font-size:28px;font-weight:500;color:#0f6e56;">Ready now</span>
                <span style="font-size:13px;color:#6b6b68;">All criteria met as of day {current}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown(f"""
        <div class="score-card" style="padding:14px 18px;">
            <p class="score-label">Projected discharge</p>
            <div style="display:flex;align-items:center;gap:10px;">
                <span style="font-size:20px;font-weight:500;color:#854f0b;">Cannot project</span>
                <span style="font-size:13px;color:#6b6b68;">Some criteria not trending toward threshold</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# COMPLICATION RISK SCORES
# ═══════════════════════════════════════════════════════════════════════════════

def render_risk_scores(risks: list[dict]):
    """Render the complication risk score cards using Streamlit columns."""
    cols = st.columns(len(risks))
    for col, r in zip(cols, risks):
        level = RISK_LEVELS[r["level"]]
        factors_html = ", ".join(r["factors"][:3]) if r["factors"] else "No risk factors"
        with col:
            st.markdown(f"""
            <div style="background:#f8f8f7;border-radius:10px;
                         padding:14px 16px;border:1px solid #e8e7e4;height:100%;">
                <p style="font-size:11px;color:#898781;text-transform:uppercase;
                          letter-spacing:0.3px;margin:0 0 8px;">{r['name']}</p>
                <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
                    <span style="font-size:22px;font-weight:500;color:{level['color']};">{r['score_pct']}%</span>
                    <span style="padding:2px 10px;border-radius:6px;font-size:11px;font-weight:500;
                                 background:{level['bg']};color:{level['color']};">{level['label']}</span>
                </div>
                <p style="font-size:11px;color:#6b6b68;margin:0;line-height:1.4;">{factors_html}</p>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# STATUS FLAGS
# ═══════════════════════════════════════════════════════════════════════════════

def render_status_flags(latest: pd.Series):
    """Render the binary status flag badges."""
    flags = [
        ("No AF" if latest["af_active"] == 0 else "AF active",
         "flag-green" if latest["af_active"] == 0 else "flag-red"),
        ("No suppl. O2" if latest["supplemental_o2"] == 0 else "On suppl. O2",
         "flag-green" if latest["supplemental_o2"] == 0 else "flag-amber"),
        ("Off IV meds" if latest["iv_medications"] == 0 else "IV meds active",
         "flag-green" if latest["iv_medications"] == 0 else "flag-amber"),
        ("Chest tube removed" if latest["chest_tube_output"] <= 20 else f"Chest tube: {latest['chest_tube_output']} mL",
         "flag-green" if latest["chest_tube_output"] <= 20 else "flag-amber"),
    ]
    flag_html = "".join(f'<span class="flag {cls}">{txt}</span>' for txt, cls in flags)
    st.markdown(f"""
    <div class="score-card">
        <p class="score-label">Current status</p>
        <div class="flag-row">{flag_html}</div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# DISCHARGE CRITERIA CHECKLIST
# ═══════════════════════════════════════════════════════════════════════════════

def render_checklist(criteria: list[tuple[str, bool]]):
    """Render the discharge criteria checklist with progress bar."""
    met_count = sum(1 for _, met in criteria if met)
    total_count = len(criteria)
    pct = round(met_count / total_count * 100) if total_count > 0 else 0

    # Color the bar based on progress
    if pct >= 90:
        bar_color = "#0f6e56"
    elif pct >= 60:
        bar_color = "#2a78d6"
    else:
        bar_color = "#854f0b"

    items = ""
    for label, met in criteria:
        icon = "✓" if met else "✗"
        cls = "check-met" if met else "check-unmet"
        items += f'<li><span class="{cls}" style="font-size:15px;flex-shrink:0;">{icon}</span>{label}</li>'

    st.markdown(f"""
    <div class="score-card">
        <p class="score-label">Discharge criteria checklist</p>
        <div class="criteria-count">{met_count} / {total_count} criteria met</div>
        <div class="progress-bar-wrap">
            <div class="progress-bar-fill" style="width:{pct}%;background:{bar_color};"></div>
        </div>
        <ul class="checklist">{items}</ul>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# GAP ANALYSIS — PER-CRITERION BREAKDOWN
# ═══════════════════════════════════════════════════════════════════════════════

def render_gap_analysis(projection: dict):
    """
    Render a per-criterion gap analysis showing what's blocking discharge
    and estimated time for each unmet criterion.
    """
    criteria = projection.get("criteria_projections", [])
    if not criteria:
        return

    met_count = sum(1 for c in criteria if c["met"])
    unmet = [c for c in criteria if not c["met"]]

    if not unmet:
        st.markdown(
            f'<div class="score-card">'
            f'<p class="score-label">Discharge gap analysis</p>'
            f'<div style="display:flex;align-items:center;gap:10px;padding:8px 0;">'
            f'<span class="gap-icon gap-icon-met">✓</span>'
            f'<span style="font-size:14px;font-weight:500;color:#0f6e56;">'
            f'All {met_count} criteria met — no gaps remaining'
            f'</span></div></div>',
            unsafe_allow_html=True,
        )
        return

    items_html = ""
    for c in unmet:
        days = c["days_remaining"]
        if days is not None:
            days_rounded = math.ceil(days)
            eta_text = f"~{days_rounded} day{'s' if days_rounded != 1 else ''}"
            eta_color = "#854f0b" if days_rounded <= 2 else "#a32d2d"
            icon_cls = "gap-icon-unmet"
            icon = "✗"
        else:
            eta_text = "unknown"
            eta_color = "#898781"
            icon_cls = "gap-icon-unknown"
            icon = "?"

        items_html += (
            f'<div class="gap-item">'
            f'<span class="gap-icon {icon_cls}">{icon}</span>'
            f'<span class="gap-label">{c["name"]}</span>'
            f'<span class="gap-eta" style="color:{eta_color};">{eta_text}</span>'
            f'</div>'
        )

    # Show met criteria collapsed at the bottom
    met_items = [c for c in criteria if c["met"]]
    met_summary = ""
    if met_items:
        met_names = ", ".join(c["name"] for c in met_items[:5])
        extra = f" +{len(met_items) - 5} more" if len(met_items) > 5 else ""
        met_summary = (
            f'<div style="margin-top:10px;padding-top:10px;border-top:1px solid #f0efec;'
            f'font-size:11px;color:#898781;">'
            f'✓ {len(met_items)} criteria already met: {met_names}{extra}'
            f'</div>'
        )

    st.markdown(
        f'<div class="score-card">'
        f'<p class="score-label">Discharge gap analysis</p>'
        f'<div class="criteria-count">{len(unmet)} unmet criteria blocking discharge</div>'
        f'{items_html}'
        f'{met_summary}'
        f'</div>',
        unsafe_allow_html=True,
    )

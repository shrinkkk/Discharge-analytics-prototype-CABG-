"""
generate_treatment.py — Synthetic post-CABG day-by-day treatment timeline.

Generates clinically accurate treatment events for each patient-day:
  - Phase assignment: ICU → Step-down → Ward
  - Medications: IV antibiotics, anticoagulation, pain management, cardiac meds
  - Procedures: extubation, drain removal, Foley removal, pacing wire removal
  - Milestones: first ambulation, oral intake, independent ADLs
  - Observations: key clinical observations per day

Each archetype follows a distinct protocol timeline:
  - Fast-track: accelerated pathway (extubation in OR, early ambulation)
  - Uncomplicated: standard CABG recovery protocol
  - Single complication: standard + targeted treatment for complication
  - Major complication: extended ICU, multiple interventions
  - Prolonged ICU: slow weaning, prolonged ventilation, multi-organ support
  - Bounce-back: improving then crash → re-escalation
  - Mortality: progressive deterioration, escalating support
"""

import random


def generate_treatment(patient, vitals_rows):
    """Generate treatment timeline for a patient.

    Returns list of dicts with keys:
        patient_id, post_op_day, phase, category, item_text, status
    """
    arch = patient["archetype"]
    pid = patient["patient_id"]
    age = patient["age"]
    comorbs = patient.get("comorbidities", "")
    max_day = len(vitals_rows)
    records = []

    # ── Determine phase transitions ─────────────────────────────────────
    phases = _assign_phases(arch, max_day, vitals_rows)

    for row in vitals_rows:
        day = row["post_op_day"]
        phase = phases.get(day, "Ward")
        day_records = []

        # ── Medications ─────────────────────────────────────────────────
        day_records.extend(_medications(row, day, phase, arch, max_day, comorbs))

        # ── Procedures ──────────────────────────────────────────────────
        day_records.extend(_procedures(row, day, phase, arch, max_day, vitals_rows))

        # ── Milestones ──────────────────────────────────────────────────
        day_records.extend(_milestones(row, day, phase, arch, max_day))

        # ── Observations ────────────────────────────────────────────────
        day_records.extend(_observations(row, day, phase, arch, vitals_rows))

        for rec in day_records:
            rec["patient_id"] = pid
            rec["post_op_day"] = day
            rec["phase"] = phase
        records.extend(day_records)

    return records


# ── Phase assignment ────────────────────────────────────────────────────────

def _assign_phases(arch, max_day, vitals_rows):
    """Assign ICU / Step-down / Ward phase for each day."""
    phases = {}

    if arch == "fast_track":
        # ICU 0-1, Ward from day 2
        for d in range(1, max_day + 1):
            phases[d] = "ICU" if d <= 1 else "Ward"

    elif arch == "uncomplicated":
        # ICU 1-2, Step-down 3, Ward 4+
        for d in range(1, max_day + 1):
            if d <= 2:
                phases[d] = "ICU"
            elif d <= 3:
                phases[d] = "Step-down"
            else:
                phases[d] = "Ward"

    elif arch == "single_complication":
        # ICU 1-3, Step-down 4-5, Ward 6+
        for d in range(1, max_day + 1):
            if d <= 3:
                phases[d] = "ICU"
            elif d <= 5:
                phases[d] = "Step-down"
            else:
                phases[d] = "Ward"

    elif arch == "major_complication":
        # ICU 1-6, Step-down 7-9, Ward 10+
        for d in range(1, max_day + 1):
            if d <= 6:
                phases[d] = "ICU"
            elif d <= 9:
                phases[d] = "Step-down"
            else:
                phases[d] = "Ward"

    elif arch == "prolonged_icu":
        # ICU 1-10+, Step-down until 70% of stay, Ward after
        icu_end = min(max(10, max_day // 2), max_day)
        stepdown_end = min(round(max_day * 0.75), max_day)
        for d in range(1, max_day + 1):
            if d <= icu_end:
                phases[d] = "ICU"
            elif d <= stepdown_end:
                phases[d] = "Step-down"
            else:
                phases[d] = "Ward"

    elif arch == "bounce_back":
        # Normal progression then back to ICU on crash day
        crash_day = None
        for i, v in enumerate(vitals_rows):
            if i >= 4 and v["heart_rate"] > 110 and v["temperature"] > 101:
                crash_day = v["post_op_day"]
                break
        if crash_day is None:
            crash_day = min(6, max_day)

        for d in range(1, max_day + 1):
            if d <= 2:
                phases[d] = "ICU"
            elif d < crash_day:
                phases[d] = "Step-down" if d <= 3 else "Ward"
            elif d <= crash_day + 2:
                phases[d] = "ICU"  # back to ICU
            elif d <= crash_day + 4:
                phases[d] = "Step-down"
            else:
                phases[d] = "Ward"

    elif arch == "mortality":
        # ICU throughout (maybe brief step-down attempt)
        for d in range(1, max_day + 1):
            phases[d] = "ICU"

    else:
        for d in range(1, max_day + 1):
            phases[d] = "ICU" if d <= 2 else ("Step-down" if d <= 4 else "Ward")

    return phases


# ── Medications ─────────────────────────────────────────────────────────────

def _medications(row, day, phase, arch, max_day, comorbs):
    recs = []

    # ── IV Antibiotics (prophylactic — typically 24-48h post-op) ────────
    abx_duration = {"fast_track": 1, "uncomplicated": 2, "single_complication": 4,
                    "major_complication": 7, "prolonged_icu": 10, "mortality": max_day,
                    "bounce_back": 3, "borderline": 3}
    abx_end = abx_duration.get(arch, 3)

    if day <= abx_end:
        abx_name = "IV Cefazolin 1g q8h" if day <= 2 else "IV Cefuroxime 750mg q8h"
        status = "started" if day == 1 else ("stopped" if day == abx_end else "continued")
        recs.append({"category": "medication", "item_text": abx_name, "status": status})
    elif day == abx_end + 1 and arch in ("single_complication", "major_complication"):
        recs.append({"category": "medication", "item_text": "PO Amoxicillin-Clavulanate 625mg TDS (step-down from IV)", "status": "started"})

    # ── Pain management ─────────────────────────────────────────────────
    if phase == "ICU":
        if day == 1:
            recs.append({"category": "medication", "item_text": "IV Morphine PCA 1mg/dose, lockout 6min", "status": "started"})
        elif row["iv_medications"] == 1:
            recs.append({"category": "medication", "item_text": "IV Morphine PCA", "status": "continued"})
    else:
        # Transition to oral
        if row["iv_medications"] == 0 and row["pain_score"] <= 5:
            if day <= max_day // 2 + 1:
                recs.append({"category": "medication", "item_text": "PO Paracetamol 1g QDS + Tramadol 50mg TDS", "status": "continued"})
            else:
                recs.append({"category": "medication", "item_text": "PO Paracetamol 1g QDS (Tramadol weaned off)", "status": "continued"})

    # ── Anticoagulation ─────────────────────────────────────────────────
    if day == 1:
        recs.append({"category": "medication", "item_text": "SC Enoxaparin 40mg OD (DVT prophylaxis)", "status": "started"})
    elif row["af_active"] == 1 and day >= 2:
        recs.append({"category": "medication", "item_text": "IV Heparin infusion (target aPTT 60-80s) for AF", "status": "started" if day == 2 else "continued"})
    elif day >= 3:
        recs.append({"category": "medication", "item_text": "SC Enoxaparin 40mg OD (DVT prophylaxis)", "status": "continued"})

    # ── Cardiac medications ─────────────────────────────────────────────
    if day == 2:
        recs.append({"category": "medication", "item_text": "PO Aspirin 75mg OD (lifelong)", "status": "started"})
        recs.append({"category": "medication", "item_text": "PO Atorvastatin 40mg ON", "status": "started"})

    if row["af_active"] == 1:
        if day >= 2:
            recs.append({"category": "medication", "item_text": "PO Amiodarone 200mg TDS (rate/rhythm control)", "status": "started" if day == 2 else "continued"})
    elif row["heart_rate"] > 90 and day >= 2:
        recs.append({"category": "medication", "item_text": "PO Metoprolol 25mg BD (rate control)", "status": "continued"})

    # ── BP management ───────────────────────────────────────────────────
    if row["bp_systolic"] > 150 and phase == "ICU":
        recs.append({"category": "medication", "item_text": "IV GTN infusion titrated to SBP <140", "status": "active"})
    elif row["bp_systolic"] > 140 and day >= 3:
        recs.append({"category": "medication", "item_text": "PO Amlodipine 5mg OD (hypertension)", "status": "continued"})

    # ── Diabetic management ─────────────────────────────────────────────
    if "Diabetes" in comorbs:
        if phase == "ICU":
            recs.append({"category": "medication", "item_text": "IV Insulin sliding scale (target BG 140-180)", "status": "continued"})
        elif day >= 3:
            recs.append({"category": "medication", "item_text": "SC Insulin as per home regimen + sliding scale PRN", "status": "continued"})

    # ── Gastric protection ──────────────────────────────────────────────
    if day == 1:
        recs.append({"category": "medication", "item_text": "IV Pantoprazole 40mg OD (stress ulcer prophylaxis)", "status": "started"})
    elif day >= 3 and row["iv_medications"] == 0:
        recs.append({"category": "medication", "item_text": "PO Pantoprazole 40mg OD", "status": "continued"})

    # ── Diuretics (common post-CABG for fluid management) ───────────────
    if row["urine_output"] < 800 and day >= 2:
        recs.append({"category": "medication", "item_text": "IV Furosemide 20mg STAT" if phase == "ICU" else "PO Furosemide 40mg OD", "status": "active"})

    return recs


# ── Procedures ──────────────────────────────────────────────────────────────

def _procedures(row, day, phase, arch, max_day, vitals_rows):
    recs = []

    # ── Extubation ──────────────────────────────────────────────────────
    extubation_day = {"fast_track": 1, "uncomplicated": 1, "single_complication": 1,
                      "major_complication": 2, "borderline": 1,
                      "prolonged_icu": random.choice([3, 4, 5]),
                      "bounce_back": 1, "mortality": None}
    ext_day = extubation_day.get(arch, 1)
    if ext_day and day == ext_day:
        recs.append({"category": "procedure", "item_text": "Extubation — successful, no re-intubation required",
                     "status": "completed"})

    # For prolonged ICU, may need tracheostomy
    if arch == "prolonged_icu" and day == 10 and max_day > 18:
        recs.append({"category": "procedure", "item_text": "Percutaneous tracheostomy (failed extubation, prolonged ventilation)",
                     "status": "completed"})

    # ── Foley catheter removal ──────────────────────────────────────────
    foley_day = {"fast_track": 1, "uncomplicated": 2, "single_complication": 3,
                 "major_complication": 5, "borderline": 2,
                 "prolonged_icu": max(7, max_day // 3), "bounce_back": 2,
                 "mortality": None}
    f_day = foley_day.get(arch, 2)
    if f_day and day == f_day:
        recs.append({"category": "procedure", "item_text": "Foley catheter removed — voiding spontaneously",
                     "status": "completed"})

    # ── Chest tube / mediastinal drain removal ──────────────────────────
    # Remove when output ≤ 100 mL (we check vitals)
    if day >= 2:
        prev_ct = vitals_rows[day - 2]["chest_tube_output"] if len(vitals_rows) >= day else 999
        if prev_ct > 100 and row["chest_tube_output"] <= 100 and arch != "mortality":
            recs.append({"category": "procedure", "item_text": f"Mediastinal drain removed (output {round(row['chest_tube_output'])} mL/24h)",
                         "status": "completed"})
        # Second check: output ≤ 20 and still had tubes
        elif prev_ct > 20 and row["chest_tube_output"] <= 20 and prev_ct <= 100 and arch != "mortality":
            recs.append({"category": "procedure", "item_text": f"Pleural drain removed (output {round(row['chest_tube_output'])} mL/24h, minimal)",
                         "status": "completed"})

    # ── Pacing wires removal (typically POD 4-5) ────────────────────────
    pacing_day = {"fast_track": 3, "uncomplicated": 4, "single_complication": 5,
                  "major_complication": 7, "borderline": 5, "bounce_back": 5}
    pw_day = pacing_day.get(arch)
    if pw_day and day == pw_day and row["af_active"] == 0:
        recs.append({"category": "procedure", "item_text": "Epicardial pacing wires removed",
                     "status": "completed"})

    # ── Central line removal ────────────────────────────────────────────
    if phase == "Step-down" and day >= 3:
        prev_phase = "ICU"  # approximation
        if arch in ("uncomplicated", "fast_track", "borderline"):
            if day == 3:
                recs.append({"category": "procedure", "item_text": "Central venous catheter removed, peripheral IV placed",
                             "status": "completed"})

    # ── Arterial line removal ───────────────────────────────────────────
    if day == 2 and arch in ("fast_track", "uncomplicated"):
        recs.append({"category": "procedure", "item_text": "Arterial line removed",
                     "status": "completed"})
    elif day == 3 and arch in ("single_complication", "borderline", "bounce_back"):
        recs.append({"category": "procedure", "item_text": "Arterial line removed",
                     "status": "completed"})

    return recs


# ── Milestones ──────────────────────────────────────────────────────────────

def _milestones(row, day, phase, arch, max_day):
    recs = []

    # ── First oral intake ───────────────────────────────────────────────
    oral_day = {"fast_track": 1, "uncomplicated": 1, "single_complication": 2,
                "major_complication": 3, "borderline": 1, "prolonged_icu": 5,
                "bounce_back": 1, "mortality": None}
    o_day = oral_day.get(arch, 1)
    if o_day and day == o_day:
        recs.append({"category": "milestone", "item_text": "Started clear fluids → soft diet tolerated",
                     "status": "completed"})
    elif o_day and day == o_day + 1:
        recs.append({"category": "milestone", "item_text": "Advanced to regular cardiac diet",
                     "status": "completed"})

    # ── First ambulation ────────────────────────────────────────────────
    if row["mobility_score"] >= 3 and day >= 2:
        # Check if this is the first day with mobility ≥ 3
        if day == 2 or (day > 2 and arch in ("fast_track", "uncomplicated")):
            if day == 2:
                recs.append({"category": "milestone",
                             "item_text": "First ambulation — stood at bedside, walked 10m with assistance",
                             "status": "completed"})
        elif row["mobility_score"] >= 5 and day >= 3:
            # Check if this is the first day of independent walking
            if day <= max_day // 2 + 1:
                pass  # milestone for independent walking below

    if row["mobility_score"] >= 5:
        if arch == "fast_track" and day == 3:
            recs.append({"category": "milestone", "item_text": "Independent ambulation — walked 50m without assistance", "status": "completed"})
        elif arch == "uncomplicated" and day == 4:
            recs.append({"category": "milestone", "item_text": "Independent ambulation — walked corridor without assistance", "status": "completed"})
        elif arch in ("single_complication", "borderline") and day == 6:
            recs.append({"category": "milestone", "item_text": "Independent ambulation achieved", "status": "completed"})

    # ── Stair climbing (pre-discharge milestone) ────────────────────────
    if row["mobility_score"] >= 7 and day >= max_day - 2 and arch not in ("mortality", "prolonged_icu"):
        if day == max_day - 1 or day == max_day:
            recs.append({"category": "milestone", "item_text": "Stair climbing test completed — cleared for home environment",
                         "status": "completed"})

    # ── Off supplemental O2 ─────────────────────────────────────────────
    if day >= 2 and row["supplemental_o2"] == 0 and row["spo2"] >= 95:
        # Check if just weaned
        if day == 2 and arch in ("fast_track", "uncomplicated"):
            recs.append({"category": "milestone", "item_text": "Weaned off supplemental O2 — SpO2 maintained on room air",
                         "status": "completed"})
        elif day == 3 and arch in ("single_complication", "borderline"):
            recs.append({"category": "milestone", "item_text": "Supplemental O2 discontinued",
                         "status": "completed"})

    # ── Bowel function return ───────────────────────────────────────────
    bowel_day = {"fast_track": 2, "uncomplicated": 3, "single_complication": 3,
                 "major_complication": 4, "borderline": 3, "prolonged_icu": 6,
                 "bounce_back": 3}
    b_day = bowel_day.get(arch)
    if b_day and day == b_day:
        recs.append({"category": "milestone", "item_text": "Bowel sounds present, passed flatus — bowel function returning",
                     "status": "completed"})

    # ── Discharge planning milestones ───────────────────────────────────
    if day == max_day - 1 and arch not in ("mortality", "prolonged_icu"):
        recs.append({"category": "milestone", "item_text": "Discharge planning: cardiac rehab referral, follow-up appointments booked",
                     "status": "active"})
    if day == max_day and arch not in ("mortality",) and row.get("discharge_ready", 0) == 1:
        recs.append({"category": "milestone", "item_text": "Discharge checklist completed — patient education, medications reviewed",
                     "status": "completed"})

    return recs


# ── Observations ────────────────────────────────────────────────────────────

def _observations(row, day, phase, arch, vitals_rows):
    recs = []

    # ── Hemodynamic observations ────────────────────────────────────────
    if day == 1:
        recs.append({"category": "observation",
                     "item_text": f"Post-op: hemodynamically {'stable' if row['bp_systolic'] < 160 else 'labile'}, "
                                  f"HR {round(row['heart_rate'])}, BP {round(row['bp_systolic'])}/{round(row['bp_diastolic'])}, "
                                  f"SpO2 {round(row['spo2'])}% on {'room air' if row['supplemental_o2'] == 0 else 'supplemental O2'}",
                     "status": "active"})

    # ── AF events ───────────────────────────────────────────────────────
    if row["af_active"] == 1 and day >= 2:
        prev_af = vitals_rows[day - 2]["af_active"] if len(vitals_rows) >= day else 1
        if prev_af == 0:
            recs.append({"category": "observation",
                         "item_text": f"New-onset atrial fibrillation detected — rate {round(row['heart_rate'])} bpm, started rate control",
                         "status": "active"})
        else:
            recs.append({"category": "observation",
                         "item_text": f"AF persisting — rate {round(row['heart_rate'])} bpm, on treatment",
                         "status": "active"})
    elif day >= 3 and row["af_active"] == 0:
        prev_af = vitals_rows[day - 2]["af_active"] if len(vitals_rows) >= day else 0
        if prev_af == 1:
            recs.append({"category": "observation",
                         "item_text": "AF resolved — reverted to sinus rhythm",
                         "status": "completed"})

    # ── Temperature / infection observations ────────────────────────────
    if row["temperature"] >= 100.4:
        recs.append({"category": "observation",
                     "item_text": f"Febrile — temp {row['temperature']}°F. Fever workup initiated (cultures sent, CXR ordered)",
                     "status": "active"})
    elif row["temperature"] >= 99.5 and day >= 3:
        recs.append({"category": "observation",
                     "item_text": f"Low-grade fever {row['temperature']}°F — monitoring, no escalation",
                     "status": "active"})

    # ── Renal observations ──────────────────────────────────────────────
    if day >= 2:
        prev_cr = vitals_rows[day - 2]["creatinine"] if len(vitals_rows) >= day else row["creatinine"]
        if row["creatinine"] > prev_cr + 0.3:
            recs.append({"category": "observation",
                         "item_text": f"Creatinine rising: {prev_cr:.2f} → {row['creatinine']:.2f}. "
                                      f"UO {round(row['urine_output'])} mL/24h. Nephrology consulted",
                         "status": "active"})
        elif row["creatinine"] > prev_cr + 0.1 and row["creatinine"] > 1.3:
            recs.append({"category": "observation",
                         "item_text": f"Creatinine trending up: {row['creatinine']:.2f}. Monitoring closely, optimizing fluids",
                         "status": "active"})

    # ── Bleeding / drain output ─────────────────────────────────────────
    if row["chest_tube_output"] > 200 and day <= 3:
        recs.append({"category": "observation",
                     "item_text": f"Drain output {round(row['chest_tube_output'])} mL/24h — monitoring for surgical bleeding",
                     "status": "active"})

    # ── Mobility progress ───────────────────────────────────────────────
    if day >= 3 and day % 2 == 0 and arch not in ("mortality",):
        mob_desc = {
            0: "Bedbound",
            1: "Bedbound, minimal movement",
            2: "Sitting in chair with assistance",
            3: "Standing with assistance",
            4: "Walking short distances with assistance",
            5: "Walking independently (short distances)",
            6: "Walking independently (moderate distances)",
            7: "Walking independently, stairs with assistance",
            8: "Walking independently, stairs independently",
            9: "Near-baseline mobility",
            10: "Full baseline mobility",
        }
        mob = int(row["mobility_score"])
        desc = mob_desc.get(mob, f"Mobility score {mob}/10")
        recs.append({"category": "observation",
                     "item_text": f"Physiotherapy: {desc}. " +
                                  ("On track" if mob >= day else "Below expected progress"),
                     "status": "active"})

    # ── Mortality-specific observations ─────────────────────────────────
    if arch == "mortality":
        if day >= 3 and row["spo2"] < 90:
            recs.append({"category": "observation",
                         "item_text": f"Persistent hypoxemia SpO2 {round(row['spo2'])}% despite maximal O2. "
                                      "Family meeting to discuss goals of care",
                         "status": "active"})
        if day >= 5 and row["bp_systolic"] < 90:
            recs.append({"category": "observation",
                         "item_text": "Hemodynamic instability — vasopressor support required",
                         "status": "active"})

    return recs

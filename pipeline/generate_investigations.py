"""
generate_investigations.py — Synthetic post-CABG investigation data.

Generates clinically accurate investigations & tests for each patient-day:
  - Imaging: CXR, CT chest, echo
  - Cardiac: ECG, telemetry, echo
  - Lab: ABG, troponin, coagulation, cultures
  - Micro: blood cultures, wound swab, sputum, drain fluid
  - Bedside: wound assessment, drain check, neuro check

Each archetype has a different investigation profile:
  - Fast-track/uncomplicated: minimal investigations, mostly routine
  - Single/major complication: targeted investigations for the complication
  - Prolonged ICU: frequent monitoring, repeat imaging
  - Bounce-back: re-escalation of investigations after crash
  - Mortality: intensive monitoring, escalating investigations
"""

import random


def generate_investigations(patient, vitals_rows):
    """Generate investigation records for a patient based on archetype and vitals.

    Returns list of dicts with keys:
        patient_id, post_op_day, test_name, category, result, flag
    """
    arch = patient["archetype"]
    pid = patient["patient_id"]
    age = patient["age"]
    comorbs = patient.get("comorbidities", "")
    records = []

    for row in vitals_rows:
        day = row["post_op_day"]
        day_records = []

        # ── POD 0-1: Standard post-op workup (all archetypes) ───────────
        if day == 1:
            day_records.extend(_pod1_investigations(row, arch, age))
        elif day == 2:
            day_records.extend(_pod2_investigations(row, arch))

        # ── Routine daily/periodic investigations ───────────────────────
        if day >= 2:
            day_records.extend(_routine_investigations(row, day, arch, age, comorbs))

        # ── Complication-driven investigations ──────────────────────────
        day_records.extend(_complication_driven(row, day, arch, vitals_rows))

        # ── Archetype-specific extras ──────────────────────────────────
        if arch == "prolonged_icu":
            day_records.extend(_prolonged_icu_extras(row, day))
        elif arch == "mortality":
            day_records.extend(_mortality_extras(row, day))
        elif arch == "bounce_back":
            day_records.extend(_bounce_back_extras(row, day, vitals_rows))

        for rec in day_records:
            rec["patient_id"] = pid
            rec["post_op_day"] = day
        records.extend(day_records)

    return records


# ── POD 1 (immediate post-op) ───────────────────────────────────────────────

def _pod1_investigations(row, arch, age):
    recs = []

    # CXR — everyone gets one post-op
    if row["spo2"] < 93 or arch in ("major_complication", "prolonged_icu", "mortality"):
        cxr_result = random.choice([
            "Bilateral basal atelectasis, small left pleural effusion",
            "Left-sided pleural effusion, bilateral atelectasis",
            "Bilateral atelectasis, mediastinal drains in situ, no pneumothorax",
        ])
        cxr_flag = "info"
    else:
        cxr_result = random.choice([
            "Post-op changes, mediastinal drains in situ, no pneumothorax",
            "Clear lung fields, drains in situ, sternotomy wires intact",
            "Mild bilateral atelectasis, no consolidation or effusion",
        ])
        cxr_flag = "normal"
    recs.append({"test_name": "Chest X-ray (portable)", "category": "imaging",
                 "result": cxr_result, "flag": cxr_flag})

    # ECG — post-op baseline
    if row["af_active"] == 1:
        ecg_result = "Atrial fibrillation, rate " + str(round(row["heart_rate"])) + " bpm, no ST changes"
        ecg_flag = "high"
    elif row["heart_rate"] > 100:
        ecg_result = "Sinus tachycardia, rate " + str(round(row["heart_rate"])) + " bpm, no acute ST-T changes"
        ecg_flag = "high"
    else:
        ecg_result = "Normal sinus rhythm, rate " + str(round(row["heart_rate"])) + " bpm, post-CABG changes"
        ecg_flag = "normal"
    recs.append({"test_name": "12-lead ECG", "category": "cardiac",
                 "result": ecg_result, "flag": ecg_flag})

    # ABG — POD 1 for ICU patients
    if arch in ("major_complication", "prolonged_icu", "mortality"):
        if row["spo2"] < 92:
            abg = "pH 7.32, pO2 68, pCO2 44, HCO3 21, Lactate 2.8 — respiratory acidosis"
            abg_flag = "critical"
        elif row["spo2"] < 95:
            abg = "pH 7.36, pO2 76, pCO2 40, HCO3 23, Lactate 1.8 — mild hypoxemia"
            abg_flag = "high"
        else:
            abg = "pH 7.40, pO2 88, pCO2 38, HCO3 24, Lactate 1.2 — within normal limits"
            abg_flag = "normal"
        recs.append({"test_name": "Arterial blood gas (ABG)", "category": "lab",
                     "result": abg, "flag": abg_flag})

    # Troponin — post-op baseline
    trop_val = round(random.uniform(0.15, 0.80) if arch in ("major_complication", "mortality") else random.uniform(0.04, 0.25), 2)
    trop_flag = "high" if trop_val > 0.40 else ("info" if trop_val > 0.10 else "normal")
    recs.append({"test_name": "Troponin I", "category": "lab",
                 "result": f"{trop_val} ng/mL (post-operative elevation expected)",
                 "flag": trop_flag})

    # Wound assessment
    recs.append({"test_name": "Sternal wound assessment", "category": "bedside",
                 "result": "Intact, dry dressing, no erythema or discharge",
                 "flag": "normal"})

    return recs


# ── POD 2 ───────────────────────────────────────────────────────────────────

def _pod2_investigations(row, arch):
    recs = []

    # Repeat CXR if drains still in or issues
    if row["chest_tube_output"] > 100 or row["spo2"] < 94:
        if row["spo2"] < 93:
            cxr = "Worsening left pleural effusion, bibasilar atelectasis"
            flag = "high"
        else:
            cxr = "Improving atelectasis, small residual left effusion, drains in situ"
            flag = "info"
        recs.append({"test_name": "Chest X-ray (portable)", "category": "imaging",
                     "result": cxr, "flag": flag})

    # ECG if AF or tachycardia
    if row["af_active"] == 1 or row["heart_rate"] > 100:
        if row["af_active"] == 1:
            ecg = f"Atrial fibrillation, ventricular rate {round(row['heart_rate'])} bpm"
            flag = "high"
        else:
            ecg = f"Sinus tachycardia {round(row['heart_rate'])} bpm, no ischemic changes"
            flag = "high"
        recs.append({"test_name": "12-lead ECG", "category": "cardiac",
                     "result": ecg, "flag": flag})

    # Coagulation — POD 2 check
    inr = round(random.uniform(1.0, 1.8) if arch != "major_complication" else random.uniform(1.2, 2.5), 1)
    inr_flag = "high" if inr > 2.0 else "normal"
    recs.append({"test_name": "INR / Coagulation", "category": "lab",
                 "result": f"INR {inr}, PT {round(inr * 11, 1)}s, aPTT {round(random.uniform(28, 42), 1)}s",
                 "flag": inr_flag})

    return recs


# ── Routine investigations (daily/periodic) ─────────────────────────────────

def _routine_investigations(row, day, arch, age, comorbs):
    recs = []

    # Wound assessment — daily
    if day <= 5 or (day <= 10 and random.random() < 0.5):
        if row["temperature"] >= 100.4 and row["wbc"] > 12 and day >= 4:
            wound = random.choice([
                "Sternal wound erythema 2cm, mild serous discharge, no dehiscence",
                "Increased erythema around sternal incision, small area of warmth",
                "Mild wound edge erythema, thin serous ooze, sutures intact",
            ])
            wound_flag = "high"
        elif row["temperature"] >= 99.5 and day >= 3:
            wound = "Mild periwound erythema, dressing intact, no discharge"
            wound_flag = "info"
        else:
            wound = random.choice([
                "Clean, dry, intact. No erythema, no discharge",
                "Healing well, sutures intact, no signs of infection",
                "Dry dressing, wound edges well-apposed, no concern",
            ])
            wound_flag = "normal"
        recs.append({"test_name": "Sternal wound assessment", "category": "bedside",
                     "result": wound, "flag": wound_flag})

    # CXR — periodic (every 2-3 days for complicated, less for simple)
    cxr_interval = 2 if arch in ("major_complication", "prolonged_icu", "mortality") else 3
    if day >= 3 and day % cxr_interval == 0:
        if row["spo2"] >= 96 and row["chest_tube_output"] <= 20:
            cxr = random.choice([
                "Resolving atelectasis, no effusion, clear costophrenic angles",
                "Clear lung fields bilaterally, sternotomy wires intact",
                "Interval improvement, minimal residual atelectasis",
            ])
            cxr_flag = "normal"
        elif row["chest_tube_output"] > 100:
            cxr = "Persistent left pleural effusion, moderate. Consider drain management"
            cxr_flag = "high"
        else:
            cxr = "Mild residual left basal atelectasis, improving from prior"
            cxr_flag = "info"
        recs.append({"test_name": "Chest X-ray", "category": "imaging",
                     "result": cxr, "flag": cxr_flag})

    # Renal function check for CKD / creatinine issues
    if "CKD" in comorbs and day % 2 == 0:
        egfr = max(15, round(186 * (row["creatinine"] ** -1.154) * (age ** -0.203) * (0.742 if random.random() < 0.4 else 1.0)))
        egfr_flag = "critical" if egfr < 30 else ("low" if egfr < 60 else "normal")
        recs.append({"test_name": "eGFR (calculated)", "category": "lab",
                     "result": f"eGFR {egfr} mL/min/1.73m² (Cr {row['creatinine']:.2f})",
                     "flag": egfr_flag})

    # Blood glucose for diabetics (daily)
    if "Diabetes" in comorbs and random.random() < 0.6:
        # Post-surgical stress hyperglycemia is common
        fasting = round(random.uniform(110, 200) if day <= 3 else random.uniform(95, 170))
        bg_flag = "high" if fasting > 180 else ("info" if fasting > 140 else "normal")
        recs.append({"test_name": "Blood glucose (fasting)", "category": "lab",
                     "result": f"{fasting} mg/dL",
                     "flag": bg_flag})

    return recs


# ── Complication-driven investigations ──────────────────────────────────────

def _complication_driven(row, day, arch, vitals_rows):
    recs = []

    # Fever workup: if temp ≥ 100.4, get blood cultures + urinalysis
    if row["temperature"] >= 100.4:
        if random.random() < 0.8:  # blood cultures almost always drawn
            if arch in ("major_complication", "mortality") and day >= 4:
                bc_result = random.choice([
                    "Pending (48h incubation)",
                    "No growth at 24 hours",
                    "Gram-positive cocci in clusters — Staph epidermidis (likely contaminant)",
                ])
                bc_flag = "info"
            else:
                bc_result = "No growth at 48 hours"
                bc_flag = "normal"
            recs.append({"test_name": "Blood cultures (aerobic + anaerobic)", "category": "micro",
                         "result": bc_result, "flag": bc_flag})

        if random.random() < 0.6:
            ua_wbc = random.randint(0, 5) if row["temperature"] < 101 else random.randint(5, 50)
            ua_flag = "high" if ua_wbc > 10 else "normal"
            recs.append({"test_name": "Urinalysis", "category": "micro",
                         "result": f"WBC {ua_wbc}/hpf, nitrite {'pos' if ua_wbc > 20 else 'neg'}, LE {'pos' if ua_wbc > 15 else 'neg'}",
                         "flag": ua_flag})

    # AF workup: if new AF, get thyroid function + magnesium
    if row["af_active"] == 1 and day >= 2:
        prev_af = vitals_rows[day - 2]["af_active"] if day >= 2 and len(vitals_rows) >= day else 1
        if prev_af == 0:  # new-onset AF
            tsh = round(random.uniform(0.8, 3.5), 2)
            recs.append({"test_name": "TSH (thyroid function)", "category": "lab",
                         "result": f"TSH {tsh} mIU/L — within normal limits",
                         "flag": "normal"})
            mg = round(random.uniform(1.4, 2.2), 1)
            mg_flag = "low" if mg < 1.7 else "normal"
            recs.append({"test_name": "Serum magnesium", "category": "lab",
                         "result": f"{mg} mg/dL" + (" — low, consider replacement" if mg < 1.7 else ""),
                         "flag": mg_flag})

    # AKI workup: rising creatinine
    if day >= 2:
        prev_cr = vitals_rows[day - 2]["creatinine"] if len(vitals_rows) >= day else row["creatinine"]
        if row["creatinine"] > prev_cr + 0.2:
            recs.append({"test_name": "Renal panel (BMP)", "category": "lab",
                         "result": f"Cr {row['creatinine']:.2f} (up from {prev_cr:.2f}), BUN {round(row['creatinine'] * 12 + random.uniform(-3, 5))}, K+ {round(random.uniform(3.8, 5.2), 1)}",
                         "flag": "high"})
            if row["creatinine"] > prev_cr + 0.4:
                recs.append({"test_name": "Urine microscopy", "category": "micro",
                             "result": "Muddy brown casts — consistent with ATN" if random.random() < 0.3 else "Few granular casts, no RBC casts",
                             "flag": "info"})

    # Post-op anemia: if Hgb dropping
    if row["hemoglobin"] < 8.0 and day >= 2:
        recs.append({"test_name": "Reticulocyte count", "category": "lab",
                     "result": f"{round(random.uniform(1.5, 4.0), 1)}% — adequate marrow response",
                     "flag": "info"})

    # Pre-discharge echo (typically POD 4-6 for uncomplicated)
    if arch in ("uncomplicated", "fast_track") and day == min(5, len(vitals_rows)):
        ef = random.randint(45, 60)
        recs.append({"test_name": "Transthoracic echocardiogram (TTE)", "category": "cardiac",
                     "result": f"LVEF {ef}%, no pericardial effusion, graft flow adequate, no new RWMA",
                     "flag": "normal" if ef >= 45 else "low"})
    elif arch in ("major_complication", "prolonged_icu") and day in (3, 7, 14):
        ef = random.randint(30, 50)
        ef_flag = "low" if ef < 40 else ("info" if ef < 50 else "normal")
        extra = ""
        if ef < 40:
            extra = ", mild global hypokinesis"
        if random.random() < 0.3:
            extra += ", small pericardial effusion (no tamponade)"
        recs.append({"test_name": "Transthoracic echocardiogram (TTE)", "category": "cardiac",
                     "result": f"LVEF {ef}%{extra}, no significant valvular dysfunction",
                     "flag": ef_flag})

    return recs


# ── Archetype-specific extras ───────────────────────────────────────────────

def _prolonged_icu_extras(row, day):
    recs = []
    # Daily ABG while in ICU phase
    if day <= 10 and day % 2 == 0:
        if row["spo2"] < 92:
            abg = f"pH 7.33, pO2 {round(row['spo2'] * 0.75)}, pCO2 46, Lactate {round(random.uniform(2.0, 4.0), 1)}"
            flag = "critical"
        else:
            abg = f"pH 7.38, pO2 {round(row['spo2'] * 0.85)}, pCO2 39, Lactate {round(random.uniform(1.0, 2.0), 1)}"
            flag = "normal"
        recs.append({"test_name": "Arterial blood gas (ABG)", "category": "lab",
                     "result": abg, "flag": flag})

    # Procalcitonin for sepsis screening
    if day in (3, 5, 7, 10) and row["wbc"] > 14:
        pct = round(random.uniform(0.5, 5.0) if row["temperature"] > 101 else random.uniform(0.1, 1.0), 2)
        pct_flag = "critical" if pct > 2.0 else ("high" if pct > 0.5 else "normal")
        recs.append({"test_name": "Procalcitonin", "category": "lab",
                     "result": f"{pct} ng/mL" + (" — suggestive of bacterial infection" if pct > 2.0 else ""),
                     "flag": pct_flag})

    # Drain fluid analysis if high output
    if row["chest_tube_output"] > 200 and random.random() < 0.5:
        recs.append({"test_name": "Drain fluid analysis", "category": "micro",
                     "result": f"Serosanguinous, protein {round(random.uniform(2.0, 4.0), 1)} g/dL, LDH {round(random.uniform(100, 300))}, no organisms on gram stain",
                     "flag": "info"})

    return recs


def _mortality_extras(row, day):
    recs = []
    # Frequent ABGs
    if day % 2 == 1:
        po2 = round(row["spo2"] * 0.72 + random.uniform(-5, 5))
        lactate = round(random.uniform(2.0, 6.0) + day * 0.2, 1)
        ph = round(7.40 - day * 0.008 + random.uniform(-0.03, 0.03), 2)
        flag = "critical" if ph < 7.30 or lactate > 4 else "high"
        recs.append({"test_name": "Arterial blood gas (ABG)", "category": "lab",
                     "result": f"pH {ph}, pO2 {po2}, pCO2 {round(random.uniform(35, 55))}, Lactate {lactate}",
                     "flag": flag})

    # Blood cultures — repeated
    if day in (2, 4, 6, 8) and row["temperature"] >= 100:
        recs.append({"test_name": "Blood cultures (repeat)", "category": "micro",
                     "result": random.choice([
                         "Pending (48h incubation)",
                         "No growth at 24h",
                         "Gram-negative rods — E. coli (susceptibilities pending)",
                     ]),
                     "flag": "info" if day <= 4 else "high"})

    # Lactate trending
    if day >= 3 and day % 2 == 0:
        lactate = round(2.0 + day * 0.3 + random.uniform(-0.5, 0.5), 1)
        recs.append({"test_name": "Serum lactate", "category": "lab",
                     "result": f"{lactate} mmol/L" + (" — critically elevated" if lactate > 4 else " — elevated"),
                     "flag": "critical" if lactate > 4 else "high"})

    return recs


def _bounce_back_extras(row, day, vitals_rows):
    recs = []
    # Find crash day (HR spike + temp spike)
    crash_day = None
    for i, v in enumerate(vitals_rows):
        if i >= 4 and v["heart_rate"] > 110 and v["temperature"] > 101:
            crash_day = v["post_op_day"]
            break

    if crash_day and day == crash_day:
        # Crash day: full workup
        recs.append({"test_name": "Chest X-ray (urgent)", "category": "imaging",
                     "result": "New left pleural effusion, bilateral atelectasis worsened from prior",
                     "flag": "high"})
        recs.append({"test_name": "12-lead ECG (urgent)", "category": "cardiac",
                     "result": f"New-onset atrial fibrillation, rapid ventricular response {round(row['heart_rate'])} bpm",
                     "flag": "critical"})
        recs.append({"test_name": "Blood cultures (urgent)", "category": "micro",
                     "result": "Sent — pending 48h incubation",
                     "flag": "info"})
        recs.append({"test_name": "Arterial blood gas", "category": "lab",
                     "result": f"pH 7.34, pO2 72, pCO2 42, Lactate 2.4 — mild respiratory compromise",
                     "flag": "high"})
    elif crash_day and day == crash_day + 1:
        recs.append({"test_name": "Chest X-ray (follow-up)", "category": "imaging",
                     "result": "Stable effusion, no progression. Atelectasis unchanged",
                     "flag": "info"})

    return recs

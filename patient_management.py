"""
patient_management.py — Synthetic patient generation and management operations.

This module handles:
  - Runtime synthetic patient creation (for demo/prototype mode)
  - Designed to be swappable: replace generate_synthetic_patient() with
    manual data entry when transitioning to production.

All DB operations live in database.py — this module only generates data.
"""

import random
import math
from datetime import date, timedelta


# ── Name pools (same as pipeline/generate_data.py) ──────────────────────────
FIRST_NAMES_M = [
    "Rajesh", "Amit", "Suresh", "Vikram", "Arun", "Deepak", "Manoj", "Sanjay",
    "Rahul", "Prakash", "Ramesh", "Ajay", "Vijay", "Naveen", "Kiran", "Rohit",
    "Nitin", "Ashok", "Dinesh", "Harish", "Pavan", "Sachin", "Gaurav", "Anand",
    "Rakesh", "Yogesh", "Tushar", "Sandeep", "Pradeep", "Mukesh",
]
FIRST_NAMES_F = [
    "Sunita", "Anita", "Priya", "Kavita", "Meena", "Rekha", "Neha", "Pooja",
    "Swati", "Lakshmi", "Geeta", "Rani", "Divya", "Nisha", "Seema", "Asha",
    "Renu", "Suman", "Usha", "Veena", "Jaya", "Padma", "Shanti", "Kamala",
    "Saroj", "Manju", "Kalpana", "Savita", "Hema", "Lata",
]
LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Singh", "Patel", "Kumar", "Joshi", "Mehta",
    "Reddy", "Nair", "Iyer", "Rao", "Das", "Mishra", "Chauhan", "Bhat",
    "Pillai", "Desai", "Thakur", "Malhotra", "Agarwal", "Trivedi", "Saxena",
    "Kapoor", "Sinha", "Pandey", "Kulkarni", "Bhatt", "Chopra", "Tiwari",
]

# Archetypes available for runtime generation (exclude mortality for new admits)
RUNTIME_ARCHETYPES = [
    ("uncomplicated", 0.40),
    ("single_complication", 0.25),
    ("major_complication", 0.10),
    ("borderline", 0.15),
    ("fast_track", 0.10),
]


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))

def _jitter(val, sd):
    return val + random.gauss(0, sd)

def _age_recovery_factor(age):
    if age <= 54:   return 0.85
    elif age <= 64: return 1.0
    elif age <= 74: return 1.15
    else:           return 1.35

def _base_stay_days(archetype, age):
    af = _age_recovery_factor(age)
    lookup = {
        "uncomplicated": (5, 8),
        "single_complication": (8, 11),
        "major_complication": (10, 14),
        "borderline": (7, 10),
        "fast_track": (4, 6),
    }
    lo, hi = lookup.get(archetype, (5, 8))
    if archetype == "fast_track":
        return random.randint(lo, hi)
    return max(lo, round(random.randint(lo, hi) * af))


def _pick_archetype():
    r = random.random()
    cum = 0
    for name, weight in RUNTIME_ARCHETYPES:
        cum += weight
        if r < cum:
            return name
    return "uncomplicated"


def _pick_comorbidities(age, archetype):
    comorbidities = []
    boost = 0.15 if archetype in ("major_complication",) else 0
    if age > 60 or random.random() < 0.3 + boost:
        comorbidities.append("Hypertension")
    if random.random() < (0.5 if age > 65 else 0.3) + boost:
        comorbidities.append("Diabetes")
    if random.random() < (0.3 if age > 70 else 0.15) + boost:
        comorbidities.append("COPD")
    if random.random() < (0.2 if age > 70 else 0.08) + boost:
        comorbidities.append("CKD")
    return "; ".join(comorbidities) if comorbidities else "None"


def _generate_vitals(patient_id, archetype, age, surgery_date_str, total_stay_days, days_to_generate):
    """Generate daily vitals rows. Mirrors pipeline/generate_data.py logic."""
    af_mult = _age_recovery_factor(age)
    max_days = total_stay_days
    age_hr = max(0, (age - 55) * 0.3)
    age_bp = max(0, (age - 55) * 0.4)
    age_cr = max(0, (age - 60) * 0.01)

    comp = None
    if archetype == "single_complication":
        comp = random.choice(["creatinine", "temperature", "af", "wbc"])

    # Initial values by archetype
    if archetype == "uncomplicated":
        hr0, bps0, bpd0, tmp0, sp0 = 95+age_hr, 142+age_bp, 90, 100.0, 94
        wbc0, cr0, hg0 = 13.5, 1.2+age_cr, 10.5
        pn0, mb0, ur0, ct0 = 7, 2, 1200, 150
    elif archetype == "single_complication":
        hr0, bps0, bpd0, tmp0, sp0 = 100+age_hr, 148+age_bp, 94, 100.6, 93
        wbc0, cr0, hg0 = 14.5, 1.3+age_cr, 10.0
        pn0, mb0, ur0, ct0 = 8, 1, 1100, 180
    elif archetype == "major_complication":
        hr0, bps0, bpd0, tmp0, sp0 = 108+age_hr, 155+age_bp, 98, 101.2, 91
        wbc0, cr0, hg0 = 16.0, 1.5+age_cr, 9.5
        pn0, mb0, ur0, ct0 = 9, 1, 900, 220
    elif archetype == "borderline":
        hr0, bps0, bpd0, tmp0, sp0 = 97+age_hr, 144+age_bp, 91, 100.2, 94
        wbc0, cr0, hg0 = 13.8, 1.25+age_cr, 10.2
        pn0, mb0, ur0, ct0 = 7, 2, 1150, 160
    else:  # fast_track
        hr0, bps0, bpd0, tmp0, sp0 = 88, 135, 85, 99.5, 96
        wbc0, cr0, hg0 = 12.0, 1.1, 11.0
        pn0, mb0, ur0, ct0 = 6, 3, 1400, 120

    surgery_date = date.fromisoformat(surgery_date_str)
    rows = []

    for day in range(1, days_to_generate + 1):
        p = day / max_days
        r = p / af_mult * min(af_mult, 1.2)

        if archetype == "uncomplicated":
            hr = _clamp(_jitter(hr0-18*r, 2), 62, 108)
            bps = _clamp(_jitter(bps0-18*r, 3), 108, 155)
            bpd = _clamp(_jitter(bpd0-12*r, 2), 65, 95)
            tmp = _clamp(_jitter(tmp0-1.5*r, 0.15), 97.8, 101.0)
            sp = _clamp(_jitter(sp0+4*r, 0.5), 92, 99)
            wbc = _clamp(_jitter(wbc0-4*r, 0.4), 6.5, 16)
            cr = _clamp(_jitter(cr0-0.2*r, 0.04), 0.8, 2.0)
            hg = _clamp(_jitter(hg0-0.5*r+0.2*max(0,r-0.5), 0.15), 8.5, 12.5)
            pn = _clamp(round(_jitter(pn0-5*r, 0.5)), 0, 10)
            mb = _clamp(round(_jitter(mb0+7*r, 0.5)), 0, 10)
            ur = _clamp(_jitter(ur0+500*r, 80), 500, 2500)
            ct = _clamp(_jitter(max(0, ct0-180*r), 10), 0, 400)
            af_a = 1 if day <= 2 and random.random() < 0.3 else 0
            so = 1 if day <= 2 else 0
            iv = 1 if day <= 3 else 0

        elif archetype == "single_complication":
            hr = _clamp(_jitter(hr0-16*r, 3), 62, 115)
            bps = _clamp(_jitter(bps0-16*r, 4), 108, 160)
            bpd = _clamp(_jitter(bpd0-10*r, 3), 65, 100)
            tmp = _clamp(_jitter(tmp0-1.3*r, 0.2), 97.8, 102)
            sp = _clamp(_jitter(sp0+4*r, 0.6), 90, 99)
            wbc = _clamp(_jitter(wbc0-3.5*r, 0.5), 6.5, 18)
            cr = _clamp(_jitter(cr0-0.15*r, 0.05), 0.85, 2.2)
            hg = _clamp(_jitter(hg0-0.6*r+0.2*max(0,r-0.5), 0.2), 8.0, 12.5)
            pn = _clamp(round(_jitter(pn0-4.5*r, 0.6)), 0, 10)
            mb = _clamp(round(_jitter(mb0+6*r, 0.6)), 0, 10)
            ur = _clamp(_jitter(ur0+500*r, 90), 400, 3000)
            ct = _clamp(_jitter(max(0, ct0-150*r), 12), 0, 400)
            if comp == "creatinine" and 0.3 < p < 0.7:
                cr = _clamp(cr + 0.4*math.sin(p*math.pi), 0.5, 2.5)
            elif comp == "temperature" and 0.25 < p < 0.6:
                tmp = _clamp(tmp + 1.0*math.sin(p*math.pi*1.5), 97.5, 103)
            elif comp == "af":
                af_a = 1 if p < 0.6 else 0
            elif comp == "wbc" and 0.2 < p < 0.65:
                wbc = _clamp(wbc + 3*math.sin(p*math.pi), 4, 22)
            if comp != "af":
                af_a = 1 if day <= 2 and random.random() < 0.4 else 0
            so = 1 if day <= 3 else 0
            iv = 1 if day <= 5 else 0

        elif archetype == "major_complication":
            hr = _clamp(_jitter(hr0-12*r+5*math.sin(p*math.pi*2), 4), 58, 125)
            bps = _clamp(_jitter(bps0-12*r+8*math.sin(p*math.pi*1.5), 5), 100, 175)
            bpd = _clamp(_jitter(bpd0-8*r+4*math.sin(p*math.pi*1.5), 3), 60, 110)
            tmp = _clamp(_jitter(tmp0-0.8*r+0.8*math.sin(p*math.pi*2), 0.3), 97.8, 103)
            sp = _clamp(_jitter(sp0+3*r-1.5*math.sin(p*math.pi*2), 0.8), 87, 99)
            wbc = _clamp(_jitter(wbc0-2*r+3*math.sin(p*math.pi*1.5), 0.7), 5.5, 24)
            cr = _clamp(_jitter(cr0+0.3*math.sin(p*math.pi*2), 0.1), 0.7, 3.0)
            hg = _clamp(_jitter(hg0-1.5*r, 0.3), 7.5, 12.5)
            pn = _clamp(round(_jitter(pn0-3*r+1.5*math.sin(p*math.pi), 0.8)), 0, 10)
            mb = _clamp(round(_jitter(mb0+4*r, 0.7)), 0, 10)
            ur = _clamp(_jitter(ur0+300*r-200*math.sin(p*math.pi), 100), 300, 3000)
            ct = _clamp(_jitter(max(0, ct0-100*r+50*math.sin(p*math.pi)), 15), 0, 500)
            af_a = 1 if p < 0.5 or random.random() < 0.2 else 0
            so = 1 if p < 0.6 else (1 if random.random() < 0.15 else 0)
            iv = 1 if p < 0.75 else 0

        elif archetype == "borderline":
            hr = _clamp(_jitter(hr0-14*r+3*math.sin(p*math.pi*3), 2.5), 62, 110)
            bps = _clamp(_jitter(bps0-14*r+5*math.sin(p*math.pi*2), 4), 108, 155)
            bpd = _clamp(_jitter(bpd0-8*r+3*math.sin(p*math.pi*2), 2.5), 65, 98)
            tmp = _clamp(_jitter(tmp0-1.0*r+0.4*math.sin(p*math.pi*2.5), 0.2), 97.8, 101.2)
            sp = _clamp(_jitter(sp0+3*r-0.5*math.sin(p*math.pi*2), 0.6), 91, 99)
            wbc = _clamp(_jitter(wbc0-3*r+1*math.sin(p*math.pi*2), 0.5), 6.5, 16)
            cr = _clamp(_jitter(cr0-0.1*r+0.15*math.sin(p*math.pi*2), 0.05), 0.85, 2.0)
            hg = _clamp(_jitter(hg0-0.5*r, 0.2), 8.0, 12.5)
            pn = _clamp(round(_jitter(pn0-4*r+0.8*math.sin(p*math.pi*2), 0.6)), 0, 10)
            mb = _clamp(round(_jitter(mb0+5.5*r, 0.6)), 0, 10)
            ur = _clamp(_jitter(ur0+450*r, 85), 400, 3000)
            ct = _clamp(_jitter(max(0, ct0-140*r), 12), 0, 400)
            af_a = 1 if day <= 2 and random.random() < 0.35 else 0
            so = 1 if day <= 2 else (1 if random.random() < 0.1 else 0)
            iv = 1 if day <= 4 else 0

        else:  # fast_track
            r_fast = day / max_days
            hr = _clamp(_jitter(hr0 - 12*r_fast, 1.5), 65, 98)
            bps = _clamp(_jitter(bps0 - 12*r_fast, 2), 110, 140)
            bpd = _clamp(_jitter(bpd0 - 6*r_fast, 1.5), 65, 88)
            tmp = _clamp(_jitter(tmp0 - 1.2*r_fast, 0.1), 97.8, 99.8)
            sp = _clamp(_jitter(sp0 + 2*r_fast, 0.3), 95, 99)
            wbc = _clamp(_jitter(wbc0 - 3.5*r_fast, 0.3), 7, 14)
            cr = _clamp(_jitter(cr0 - 0.1*r_fast, 0.03), 0.85, 1.2)
            hg = _clamp(_jitter(hg0 - 0.5*r_fast, 0.15), 9.5, 12.5)
            pn = _clamp(round(_jitter(pn0 - 5*r_fast, 0.4)), 0, 10)
            mb = _clamp(round(_jitter(mb0 + 6*r_fast, 0.4)), 0, 10)
            ur = _clamp(_jitter(ur0 + 400*r_fast, 60), 900, 2200)
            ct = _clamp(_jitter(max(0, ct0 - 140*r_fast), 8), 0, 250)
            af_a = 0
            so = 1 if day == 1 else 0
            iv = 1 if day <= 2 else 0

        rows.append({
            "patient_id": patient_id, "post_op_day": day,
            "date": (surgery_date + timedelta(days=day)).isoformat(),
            "heart_rate": round(hr, 1), "bp_systolic": round(bps, 1),
            "bp_diastolic": round(bpd, 1),
            "temperature": round(tmp, 1), "spo2": round(sp, 1),
            "wbc": round(wbc, 1),
            "creatinine": round(cr, 2), "hemoglobin": round(hg, 1),
            "pain_score": int(pn), "mobility_score": int(mb),
            "urine_output": round(ur), "chest_tube_output": round(ct),
            "af_active": int(af_a), "supplemental_o2": int(so),
            "iv_medications": int(iv),
        })

    # Discharge-ready labels
    for i, row in enumerate(rows):
        prev = rows[i-1] if i >= 1 else row
        ready = True
        if not (60 <= row["heart_rate"] <= 100): ready = False
        if not (100 <= row["bp_systolic"] <= 140 and 60 <= row["bp_diastolic"] <= 90): ready = False
        if row["temperature"] >= 99.5 or prev["temperature"] >= 99.5: ready = False
        if row["spo2"] < 95 or row["supplemental_o2"] == 1: ready = False
        if not (4 <= row["wbc"] <= 11): ready = False
        if row["creatinine"] > 1.3: ready = False
        if i >= 1 and row["creatinine"] > prev["creatinine"] + 0.1: ready = False
        if row["hemoglobin"] < 8.5: ready = False
        if row["pain_score"] > 4: ready = False
        if row["mobility_score"] < 5: ready = False
        if row["urine_output"] < 800: ready = False
        if row["chest_tube_output"] > 20: ready = False
        if row["af_active"] == 1 or prev["af_active"] == 1: ready = False
        if row["iv_medications"] == 1: ready = False
        row["discharge_ready"] = 1 if ready else 0

    for i, row in enumerate(rows):
        future_ready = 0
        for j in range(i, min(i + 3, len(rows))):
            if rows[j]["discharge_ready"] == 1:
                future_ready = 1
                break
        row["ready_within_2d"] = future_ready

    return rows


def _generate_investigations_simple(patient_id, vitals_rows):
    """Generate basic investigation records for a new patient."""
    investigations = []
    has_diabetes = random.random() < 0.4
    has_ckd = random.random() < 0.15

    for v in vitals_rows:
        day = v["post_op_day"]

        # POD 1: key post-op workup
        if day == 1:
            investigations.extend([
                {"patient_id": patient_id, "post_op_day": day, "test_name": "Chest X-ray (portable)",
                 "category": "imaging", "result": "Mild bilateral effusions, no pneumothorax", "flag": "normal"},
                {"patient_id": patient_id, "post_op_day": day, "test_name": "12-lead ECG",
                 "category": "cardiac", "result": "NSR, rate 92, no ST changes", "flag": "normal"},
                {"patient_id": patient_id, "post_op_day": day, "test_name": "Troponin-I",
                 "category": "lab", "result": "0.45 ng/mL (expected post-op elevation)", "flag": "info"},
            ])

        # POD 2: follow-up
        if day == 2:
            investigations.extend([
                {"patient_id": patient_id, "post_op_day": day, "test_name": "Repeat CXR",
                 "category": "imaging", "result": "Effusions stable, lung expansion improved", "flag": "normal"},
                {"patient_id": patient_id, "post_op_day": day, "test_name": "Coagulation panel",
                 "category": "lab", "result": f"INR {round(random.uniform(1.0, 1.4), 1)}", "flag": "normal"},
            ])

        # Routine labs every 2 days
        if day % 2 == 0:
            wbc_flag = "high" if v["wbc"] > 11 else ("low" if v["wbc"] < 4 else "normal")
            investigations.append({
                "patient_id": patient_id, "post_op_day": day, "test_name": "CBC",
                "category": "lab",
                "result": f"WBC {v['wbc']}, Hgb {v['hemoglobin']}, Plt {random.randint(150, 350)}K",
                "flag": wbc_flag,
            })
            cr_flag = "high" if v["creatinine"] > 1.3 else "normal"
            investigations.append({
                "patient_id": patient_id, "post_op_day": day, "test_name": "BMP",
                "category": "lab",
                "result": f"Cr {v['creatinine']}, BUN {random.randint(12, 28)}, K {round(random.uniform(3.5, 5.0), 1)}",
                "flag": cr_flag,
            })

        # Wound assessment every 3 days
        if day % 3 == 1:
            investigations.append({
                "patient_id": patient_id, "post_op_day": day, "test_name": "Sternal wound assessment",
                "category": "bedside",
                "result": "Clean, dry, intact. No erythema or drainage." if v["temperature"] < 100 else "Mild erythema noted, monitoring",
                "flag": "normal" if v["temperature"] < 100 else "info",
            })

        # Glucose for diabetics
        if has_diabetes and day % 2 == 0:
            glucose = random.randint(110, 220)
            investigations.append({
                "patient_id": patient_id, "post_op_day": day, "test_name": "Fasting glucose",
                "category": "lab",
                "result": f"{glucose} mg/dL",
                "flag": "high" if glucose > 180 else "normal",
            })

    return investigations


def _generate_treatment_simple(patient_id, archetype, vitals_rows):
    """Generate basic treatment timeline for a new patient."""
    treatment = []
    max_day = max(v["post_op_day"] for v in vitals_rows) if vitals_rows else 1

    # Phase assignments
    if archetype in ("major_complication",):
        icu_end = min(4, max_day)
        stepdown_end = min(7, max_day)
    elif archetype in ("single_complication", "borderline"):
        icu_end = min(2, max_day)
        stepdown_end = min(4, max_day)
    else:  # uncomplicated, fast_track
        icu_end = min(1, max_day)
        stepdown_end = min(2, max_day)

    for v in vitals_rows:
        day = v["post_op_day"]
        if day <= icu_end:
            phase = "ICU"
        elif day <= stepdown_end:
            phase = "Step-down"
        else:
            phase = "Ward"

        # Medications
        if day <= 3:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "medication", "item_text": "IV Cefazolin 1g q8h", "status": "continued" if day > 1 else "started"})
        if day == 4:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "medication", "item_text": "IV Cefazolin discontinued", "status": "stopped"})

        if day <= 2:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "medication", "item_text": "PCA Morphine", "status": "continued" if day > 1 else "started"})
        elif day == 3:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "medication", "item_text": "Transitioned to oral Paracetamol 1g q6h", "status": "started"})

        treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                          "category": "medication", "item_text": "Aspirin 81mg daily", "status": "continued" if day > 1 else "started"})

        # Procedures
        if day == 1:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "procedure", "item_text": "Extubated successfully", "status": "completed"})
        if day == 2:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "procedure", "item_text": "Foley catheter removed", "status": "completed"})
        if day == 3 and v["chest_tube_output"] < 100:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "procedure", "item_text": "Chest tube removal", "status": "completed"})

        # Milestones
        if day == 1:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "milestone", "item_text": "Sat up in bed", "status": "completed"})
        if day == 2 and v["mobility_score"] >= 2:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "milestone", "item_text": "Stood at bedside with assistance", "status": "completed"})
        if day >= 3 and v["mobility_score"] >= 4:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "milestone", "item_text": f"Walked {10 * v['mobility_score']}m in corridor", "status": "completed"})
        if v["mobility_score"] >= 7:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "milestone", "item_text": "Independent ambulation achieved", "status": "completed"})

        # Observations
        if v["af_active"] == 1:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "observation", "item_text": "AF episode noted on telemetry", "status": "active"})
        if v["temperature"] >= 100.4:
            treatment.append({"patient_id": patient_id, "post_op_day": day, "phase": phase,
                              "category": "observation", "item_text": f"Fever {v['temperature']}°F — blood cultures sent", "status": "active"})

    return treatment


def generate_synthetic_patient(patient_id: int, ward: str, bed_number: int):
    """
    Generate a complete synthetic patient with vitals, investigations, and treatment.

    The patient is placed mid-stay (POD 3-7) so they have meaningful history
    and don't all sit at day 0 (since days don't auto-advance in the demo).

    Returns:
        (patient_data, vitals_rows, investigation_rows, treatment_rows)
    """
    archetype = _pick_archetype()
    age = random.randint(48, 80)
    if archetype == "fast_track":
        age = random.randint(45, 58)
    gender = random.choice(["Male", "Female"])
    first = random.choice(FIRST_NAMES_M if gender == "Male" else FIRST_NAMES_F)
    last = random.choice(LAST_NAMES)
    comorbidities = _pick_comorbidities(age, archetype)

    total_stay_days = _base_stay_days(archetype, age)

    # Place patient mid-stay (POD 3-7) so they have history
    days_so_far = random.randint(
        max(3, total_stay_days // 3),
        max(4, total_stay_days - 2)
    )
    days_so_far = min(days_so_far, total_stay_days)

    # Surgery date: work backward from today so current_day = days_so_far
    today = date.today()
    surgery_date = today - timedelta(days=days_so_far)
    admission_date = surgery_date - timedelta(days=random.randint(0, 1))

    mrn = f"2026-{patient_id:05d}"

    patient_data = {
        "patient_id": patient_id,
        "first_name": first,
        "last_name": last,
        "age": age,
        "gender": gender,
        "mrn": mrn,
        "admission_date": admission_date.isoformat(),
        "surgery_date": surgery_date.isoformat(),
        "ward": ward,
        "bed_number": bed_number,
        "archetype": archetype,
        "comorbidities": comorbidities,
    }

    vitals_rows = _generate_vitals(
        patient_id, archetype, age,
        surgery_date.isoformat(), total_stay_days, days_so_far
    )

    investigation_rows = _generate_investigations_simple(patient_id, vitals_rows)
    treatment_rows = _generate_treatment_simple(patient_id, archetype, vitals_rows)

    return patient_data, vitals_rows, investigation_rows, treatment_rows

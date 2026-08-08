"""
generate_data.py — Synthetic CABG patient dataset generator (v3).

Produces two CSVs:
  - patients.csv     (3,000 historical + 50 active patients)
  - daily_vitals.csv (one row per patient per post-op day)

Historical patients have complete episodes with known outcomes:
  - discharge_date, discharge_day
  - readmitted_30d          (binary, ~15% overall rate)
  - had_af_complication      (derived from vitals)
  - had_aki_complication     (derived from vitals)
  - had_ssi_complication     (derived from vitals)
  - outcome                  ("discharged" or "deceased")

Patient archetypes (clinically realistic distribution):
  - uncomplicated        (35%) — smooth 5-8 day recovery
  - single_complication  (22%) — one complication mid-stay, 8-10 days
  - major_complication   (12%) — multi-organ issues, 10-14 days
  - borderline           (15%) — oscillating, near-miss discharges, 7-10 days
  - prolonged_icu        (5%)  — extended ICU, 15-25+ days
  - bounce_back          (5%)  — improving then sudden crash day 5-7
  - fast_track           (4%)  — young/healthy, 4-5 day discharge
  - mortality            (2%)  — deterioration leading to death

Usage:
    python generate_data.py
"""

import csv
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import random
import math
from datetime import date, timedelta

from generate_investigations import generate_investigations
from generate_treatment import generate_treatment

random.seed(42)

NUM_HISTORICAL = 3000
NUM_ACTIVE = 50

# ── Name pools ───────────────────────────────────────────────────────────────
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
WARDS = ["4A", "4B", "4C", "5A", "5B", "5C", "6A", "6B"]


# ── Helpers ──────────────────────────────────────────────────────────────────
def clamp(val, lo, hi):
    return max(lo, min(hi, val))

def jitter(val, sd):
    return val + random.gauss(0, sd)

def pick_age(archetype=None):
    """Age distribution — skewed older for certain archetypes."""
    if archetype == "fast_track":
        return random.randint(45, 58)
    if archetype == "mortality":
        return random.randint(68, 88)
    if archetype == "prolonged_icu":
        return random.randint(62, 85)
    r = random.random()
    if r < 0.15:   return random.randint(45, 54)
    elif r < 0.50: return random.randint(55, 64)
    elif r < 0.80: return random.randint(65, 74)
    else:          return random.randint(75, 85)

def age_recovery_factor(age):
    """Older patients recover slower."""
    if age <= 54:   return 0.85
    elif age <= 64: return 1.0
    elif age <= 74: return 1.15
    else:           return 1.35


def pick_archetype():
    """Weighted archetype selection with realistic distribution."""
    r = random.random()
    if r < 0.35:   return "uncomplicated"
    elif r < 0.57: return "single_complication"
    elif r < 0.69: return "major_complication"
    elif r < 0.84: return "borderline"
    elif r < 0.89: return "prolonged_icu"
    elif r < 0.94: return "bounce_back"
    elif r < 0.98: return "fast_track"
    else:          return "mortality"


def base_stay_days(archetype, age):
    """Base stay length for each archetype, modified by age."""
    af = age_recovery_factor(age)
    if archetype == "uncomplicated":
        return max(5, round(random.randint(5, 8) * af))
    elif archetype == "single_complication":
        return max(7, round(random.randint(8, 11) * af))
    elif archetype == "major_complication":
        return max(9, round(random.randint(10, 14) * af))
    elif archetype == "borderline":
        return max(6, round(random.randint(7, 10) * af))
    elif archetype == "prolonged_icu":
        return max(15, round(random.randint(15, 28) * af))
    elif archetype == "bounce_back":
        return max(9, round(random.randint(9, 14) * af))
    elif archetype == "fast_track":
        return random.randint(4, 6)
    elif archetype == "mortality":
        return random.randint(4, 18)
    return 8


# ── Patient generation ───────────────────────────────────────────────────────
def generate_patient(pid, status="historical"):
    archetype = pick_archetype()
    age = pick_age(archetype)
    gender = random.choice(["Male", "Female"])
    first = random.choice(FIRST_NAMES_M if gender == "Male" else FIRST_NAMES_F)
    last = random.choice(LAST_NAMES)

    if status == "historical":
        admit_date = date(2025, 6, 1) + timedelta(days=random.randint(0, 365))
    else:
        admit_date = date(2026, 7, 1) + timedelta(days=random.randint(0, 14))

    surgery_date = admit_date + timedelta(days=random.randint(0, 1))
    ward = random.choice(WARDS)
    bed = random.randint(1, 20)
    mrn = f"2026-{pid:05d}"

    total_stay_days = base_stay_days(archetype, age)

    # Comorbidities (age-dependent, heavier for severe archetypes)
    comorbidities = []
    comorb_boost = 0.15 if archetype in ("prolonged_icu", "mortality", "major_complication") else 0
    if age > 60 or random.random() < 0.3 + comorb_boost:
        comorbidities.append("Hypertension")
    if random.random() < (0.5 if age > 65 else 0.3) + comorb_boost:
        comorbidities.append("Diabetes")
    if random.random() < (0.3 if age > 70 else 0.15) + comorb_boost:
        comorbidities.append("COPD")
    if random.random() < (0.2 if age > 70 else 0.08) + comorb_boost:
        comorbidities.append("CKD")

    patient = {
        "patient_id": pid,
        "first_name": first,
        "last_name": last,
        "age": age,
        "gender": gender,
        "mrn": mrn,
        "admission_date": admit_date.isoformat(),
        "surgery_date": surgery_date.isoformat(),
        "ward": ward,
        "bed_number": bed,
        "archetype": archetype,
        "comorbidities": "; ".join(comorbidities) if comorbidities else "None",
        "status": status,
        "total_stay_days": total_stay_days,
    }
    return patient


# ── Vitals generation ────────────────────────────────────────────────────────
def generate_vitals(patient, days_to_generate=None):
    """Generate daily vitals for a patient across their entire stay."""
    arch = patient["archetype"]
    max_days = patient["total_stay_days"]
    num_days = days_to_generate if days_to_generate is not None else max_days
    age = patient["age"]
    af_mult = age_recovery_factor(age)
    rows = []

    age_hr = max(0, (age - 55) * 0.3)
    age_bp = max(0, (age - 55) * 0.4)
    age_cr = max(0, (age - 60) * 0.01)

    # ── Pick complication type for single_complication archetype
    comp = None
    if arch == "single_complication":
        comp = random.choice(["creatinine", "temperature", "af", "wbc"])

    # ── Bounce-back: pick the crash day
    crash_day = None
    if arch == "bounce_back":
        crash_day = random.randint(5, min(7, max_days - 2))

    # ── Set initial values per archetype
    if arch == "uncomplicated":
        hr0, bp_sys0, bp_dia0, temp0, spo2_0 = 95+age_hr, 142+age_bp, 90, 100.0, 94
        wbc0, creat0, hgb0 = 13.5, 1.2+age_cr, 10.5
        pain0, mob0, urine0, ct0 = 7, 2, 1200, 150
    elif arch == "single_complication":
        hr0, bp_sys0, bp_dia0, temp0, spo2_0 = 100+age_hr, 148+age_bp, 94, 100.6, 93
        wbc0, creat0, hgb0 = 14.5, 1.3+age_cr, 10.0
        pain0, mob0, urine0, ct0 = 8, 1, 1100, 180
    elif arch == "major_complication":
        hr0, bp_sys0, bp_dia0, temp0, spo2_0 = 108+age_hr, 155+age_bp, 98, 101.2, 91
        wbc0, creat0, hgb0 = 16.0, 1.5+age_cr, 9.5
        pain0, mob0, urine0, ct0 = 9, 1, 900, 220
    elif arch == "borderline":
        hr0, bp_sys0, bp_dia0, temp0, spo2_0 = 97+age_hr, 144+age_bp, 91, 100.2, 94
        wbc0, creat0, hgb0 = 13.8, 1.25+age_cr, 10.2
        pain0, mob0, urine0, ct0 = 7, 2, 1150, 160
    elif arch == "prolonged_icu":
        hr0, bp_sys0, bp_dia0, temp0, spo2_0 = 112+age_hr, 160+age_bp, 100, 101.5, 89
        wbc0, creat0, hgb0 = 17.0, 1.7+age_cr, 9.0
        pain0, mob0, urine0, ct0 = 9, 0, 700, 280
    elif arch == "bounce_back":
        hr0, bp_sys0, bp_dia0, temp0, spo2_0 = 96+age_hr, 143+age_bp, 90, 100.1, 94
        wbc0, creat0, hgb0 = 13.6, 1.22+age_cr, 10.3
        pain0, mob0, urine0, ct0 = 7, 2, 1180, 155
    elif arch == "fast_track":
        hr0, bp_sys0, bp_dia0, temp0, spo2_0 = 88, 135, 85, 99.5, 96
        wbc0, creat0, hgb0 = 12.0, 1.1, 11.0
        pain0, mob0, urine0, ct0 = 6, 3, 1400, 120
    elif arch == "mortality":
        hr0, bp_sys0, bp_dia0, temp0, spo2_0 = 115+age_hr, 162+age_bp, 102, 101.8, 88
        wbc0, creat0, hgb0 = 18.0, 1.8+age_cr, 8.5
        pain0, mob0, urine0, ct0 = 9, 0, 600, 300
    else:
        hr0, bp_sys0, bp_dia0, temp0, spo2_0 = 95, 140, 90, 100, 94
        wbc0, creat0, hgb0 = 13.5, 1.2, 10.5
        pain0, mob0, urine0, ct0 = 7, 2, 1200, 150

    for day in range(1, num_days + 1):
        p = day / max_days  # progress through stay (0 to 1)
        r = p / af_mult * min(af_mult, 1.2)

        # ── UNCOMPLICATED ────────────────────────────────────────────────
        if arch == "uncomplicated":
            hr = clamp(jitter(hr0-18*r, 2), 62, 108)
            bps = clamp(jitter(bp_sys0-18*r, 3), 108, 155)
            bpd = clamp(jitter(bp_dia0-12*r, 2), 65, 95)
            tmp = clamp(jitter(temp0-1.5*r, 0.15), 97.8, 101.0)
            sp = clamp(jitter(spo2_0+4*r, 0.5), 92, 99)
            wbc = clamp(jitter(wbc0-4*r, 0.4), 6.5, 16)
            cr = clamp(jitter(creat0-0.2*r, 0.04), 0.8, 2.0)
            hg = clamp(jitter(hgb0-0.5*r+0.2*max(0,r-0.5), 0.15), 8.5, 12.5)
            pn = clamp(round(jitter(pain0-5*r, 0.5)), 0, 10)
            mb = clamp(round(jitter(mob0+7*r, 0.5)), 0, 10)
            ur = clamp(jitter(urine0+500*r, 80), 500, 2500)
            ct = clamp(jitter(max(0, ct0-180*r), 10), 0, 400)
            af_a = 1 if day <= 2 and random.random() < 0.3 else 0
            so = 1 if day <= 2 else 0
            iv = 1 if day <= 3 else 0

        # ── SINGLE COMPLICATION ──────────────────────────────────────────
        elif arch == "single_complication":
            hr = clamp(jitter(hr0-16*r, 3), 62, 115)
            bps = clamp(jitter(bp_sys0-16*r, 4), 108, 160)
            bpd = clamp(jitter(bp_dia0-10*r, 3), 65, 100)
            tmp = clamp(jitter(temp0-1.3*r, 0.2), 97.8, 102)
            sp = clamp(jitter(spo2_0+4*r, 0.6), 90, 99)
            wbc = clamp(jitter(wbc0-3.5*r, 0.5), 6.5, 18)
            cr = clamp(jitter(creat0-0.15*r, 0.05), 0.85, 2.2)
            hg = clamp(jitter(hgb0-0.6*r+0.2*max(0,r-0.5), 0.2), 8.0, 12.5)
            pn = clamp(round(jitter(pain0-4.5*r, 0.6)), 0, 10)
            mb = clamp(round(jitter(mob0+6*r, 0.6)), 0, 10)
            ur = clamp(jitter(urine0+500*r, 90), 400, 3000)
            ct = clamp(jitter(max(0, ct0-150*r), 12), 0, 400)
            # Apply the single complication
            if comp == "creatinine" and 0.3 < p < 0.7:
                cr = clamp(cr + 0.4*math.sin(p*math.pi), 0.5, 2.5)
            elif comp == "temperature" and 0.25 < p < 0.6:
                tmp = clamp(tmp + 1.0*math.sin(p*math.pi*1.5), 97.5, 103)
            elif comp == "af":
                af_a = 1 if p < 0.6 else 0
            elif comp == "wbc" and 0.2 < p < 0.65:
                wbc = clamp(wbc + 3*math.sin(p*math.pi), 4, 22)
            if comp != "af":
                af_a = 1 if day <= 2 and random.random() < 0.4 else 0
            so = 1 if day <= 3 else 0
            iv = 1 if day <= 5 else 0

        # ── MAJOR COMPLICATION ───────────────────────────────────────────
        elif arch == "major_complication":
            hr = clamp(jitter(hr0-12*r+5*math.sin(p*math.pi*2), 4), 58, 125)
            bps = clamp(jitter(bp_sys0-12*r+8*math.sin(p*math.pi*1.5), 5), 100, 175)
            bpd = clamp(jitter(bp_dia0-8*r+4*math.sin(p*math.pi*1.5), 3), 60, 110)
            tmp = clamp(jitter(temp0-0.8*r+0.8*math.sin(p*math.pi*2), 0.3), 97.8, 103)
            sp = clamp(jitter(spo2_0+3*r-1.5*math.sin(p*math.pi*2), 0.8), 87, 99)
            wbc = clamp(jitter(wbc0-2*r+3*math.sin(p*math.pi*1.5), 0.7), 5.5, 24)
            cr = clamp(jitter(creat0+0.3*math.sin(p*math.pi*2), 0.1), 0.7, 3.0)
            hg = clamp(jitter(hgb0-1.5*r, 0.3), 7.5, 12.5)
            pn = clamp(round(jitter(pain0-3*r+1.5*math.sin(p*math.pi), 0.8)), 0, 10)
            mb = clamp(round(jitter(mob0+4*r, 0.7)), 0, 10)
            ur = clamp(jitter(urine0+300*r-200*math.sin(p*math.pi), 100), 300, 3000)
            ct = clamp(jitter(max(0, ct0-100*r+50*math.sin(p*math.pi)), 15), 0, 500)
            af_a = 1 if p < 0.5 or random.random() < 0.2 else 0
            so = 1 if p < 0.6 else (1 if random.random() < 0.15 else 0)
            iv = 1 if p < 0.75 else 0

        # ── BORDERLINE (oscillating near-miss) ───────────────────────────
        elif arch == "borderline":
            hr = clamp(jitter(hr0-14*r+3*math.sin(p*math.pi*3), 2.5), 62, 110)
            bps = clamp(jitter(bp_sys0-14*r+5*math.sin(p*math.pi*2), 4), 108, 155)
            bpd = clamp(jitter(bp_dia0-8*r+3*math.sin(p*math.pi*2), 2.5), 65, 98)
            tmp = clamp(jitter(temp0-1.0*r+0.4*math.sin(p*math.pi*2.5), 0.2), 97.8, 101.2)
            sp = clamp(jitter(spo2_0+3*r-0.5*math.sin(p*math.pi*2), 0.6), 91, 99)
            wbc = clamp(jitter(wbc0-3*r+1*math.sin(p*math.pi*2), 0.5), 6.5, 16)
            cr = clamp(jitter(creat0-0.1*r+0.15*math.sin(p*math.pi*2), 0.05), 0.85, 2.0)
            hg = clamp(jitter(hgb0-0.5*r, 0.2), 8.0, 12.5)
            pn = clamp(round(jitter(pain0-4*r+0.8*math.sin(p*math.pi*2), 0.6)), 0, 10)
            mb = clamp(round(jitter(mob0+5.5*r, 0.6)), 0, 10)
            ur = clamp(jitter(urine0+450*r, 85), 400, 3000)
            ct = clamp(jitter(max(0, ct0-140*r), 12), 0, 400)
            af_a = 1 if day <= 2 and random.random() < 0.35 else 0
            so = 1 if day <= 2 else (1 if random.random() < 0.1 else 0)
            iv = 1 if day <= 4 else 0

        # ── PROLONGED ICU ────────────────────────────────────────────────
        elif arch == "prolonged_icu":
            phase = day / max_days
            if day <= 10:
                plateau = day / 10 * 0.3
                hr = clamp(jitter(hr0 - 5*plateau + 4*math.sin(day*0.5), 4), 55, 130)
                bps = clamp(jitter(bp_sys0 - 5*plateau + 6*math.sin(day*0.4), 6), 95, 180)
                bpd = clamp(jitter(bp_dia0 - 3*plateau + 4*math.sin(day*0.4), 3), 55, 115)
                tmp = clamp(jitter(temp0 - 0.3*plateau + 0.6*math.sin(day*0.7), 0.3), 97.5, 103.5)
                sp = clamp(jitter(spo2_0 + 1*plateau - 1*math.sin(day*0.5), 1), 84, 100)
                wbc = clamp(jitter(wbc0 - 1*plateau + 2*math.sin(day*0.6), 0.8), 4, 26)
                cr = clamp(jitter(creat0 + 0.2*math.sin(day*0.5), 0.12), 0.5, 3.5)
                hg = clamp(jitter(hgb0 - 0.8*plateau, 0.3), 6.5, 14)
            else:
                recovery = (day - 10) / max(1, max_days - 10)
                hr = clamp(jitter(hr0 - 14*recovery, 3), 62, 118)
                bps = clamp(jitter(bp_sys0 - 16*recovery, 4), 105, 160)
                bpd = clamp(jitter(bp_dia0 - 10*recovery, 3), 62, 102)
                tmp = clamp(jitter(101.0 - 1.8*recovery, 0.2), 97.8, 101.5)
                sp = clamp(jitter(90 + 6*recovery, 0.6), 88, 99)
                wbc = clamp(jitter(16 - 5*recovery, 0.5), 7, 18)
                cr = clamp(jitter(creat0 - 0.2*recovery, 0.07), 0.85, 2.5)
                hg = clamp(jitter(hgb0 - 1.5 + 0.5*recovery, 0.2), 7.5, 12.5)
            pn = clamp(round(jitter(9 - 6*phase, 0.8)), 0, 10)
            mb = clamp(round(jitter(0 + 8*phase, 0.7)), 0, 10)
            ur = clamp(jitter(700 + 1000*phase, 120), 200, 3000)
            ct = clamp(jitter(max(0, 280 - 250*phase + 40*math.sin(day*0.5)), 20), 0, 600)
            af_a = 1 if day <= 8 or (day <= 14 and random.random() < 0.3) else 0
            so = 1 if phase < 0.7 else (1 if random.random() < 0.1 else 0)
            iv = 1 if phase < 0.8 else 0

        # ── BOUNCE BACK ──────────────────────────────────────────────────
        elif arch == "bounce_back":
            if day < crash_day:
                r_pre = day / (crash_day - 1)
                hr = clamp(jitter(hr0 - 20*r_pre, 2), 60, 108)
                bps = clamp(jitter(bp_sys0 - 20*r_pre, 3), 108, 155)
                bpd = clamp(jitter(bp_dia0 - 12*r_pre, 2), 66, 98)
                tmp = clamp(jitter(temp0 - 1.5*r_pre, 0.15), 97.5, 100.5)
                sp = clamp(jitter(spo2_0 + 4*r_pre, 0.4), 92, 100)
                wbc = clamp(jitter(wbc0 - 4*r_pre, 0.4), 5, 16)
                cr = clamp(jitter(creat0 - 0.2*r_pre, 0.04), 0.6, 2.0)
                hg = clamp(jitter(hgb0 - 0.3*r_pre, 0.15), 8.5, 13)
                pn = clamp(round(jitter(pain0 - 4.5*r_pre, 0.5)), 0, 10)
                mb = clamp(round(jitter(mob0 + 6*r_pre, 0.4)), 0, 10)
                ur = clamp(jitter(urine0 + 500*r_pre, 70), 500, 2500)
                ct = clamp(jitter(max(0, ct0 - 140*r_pre), 10), 0, 350)
                af_a = 1 if day <= 2 and random.random() < 0.3 else 0
                so = 1 if day <= 2 else 0
                iv = 1 if day <= 3 else 0
            elif day == crash_day:
                hr = clamp(jitter(115, 5), 100, 135)
                bps = clamp(jitter(160, 6), 145, 180)
                bpd = clamp(jitter(98, 4), 88, 110)
                tmp = clamp(jitter(101.5, 0.4), 100.5, 103)
                sp = clamp(jitter(90, 1), 86, 94)
                wbc = clamp(jitter(16, 1), 13, 22)
                cr = clamp(jitter(1.6, 0.15), 1.3, 2.5)
                hg = clamp(jitter(8.5, 0.3), 7.5, 10)
                pn = clamp(round(jitter(8, 0.5)), 5, 10)
                mb = clamp(round(jitter(3, 0.5)), 1, 5)
                ur = clamp(jitter(600, 80), 300, 1000)
                ct = clamp(jitter(200, 30), 100, 400)
                af_a = 1
                so = 1
                iv = 1
            else:
                r_post = (day - crash_day) / max(1, max_days - crash_day)
                hr = clamp(jitter(115 - 28*r_post, 3), 63, 120)
                bps = clamp(jitter(160 - 28*r_post, 4), 108, 165)
                bpd = clamp(jitter(98 - 12*r_post, 3), 65, 105)
                tmp = clamp(jitter(101.5 - 2.2*r_post, 0.25), 97.8, 102.0)
                sp = clamp(jitter(90 + 6*r_post, 0.6), 90, 99)
                wbc = clamp(jitter(16 - 5.5*r_post, 0.5), 7, 18)
                cr = clamp(jitter(1.6 - 0.4*r_post, 0.07), 0.85, 2.2)
                hg = clamp(jitter(8.5 + 0.5*r_post, 0.2), 8.0, 12.0)
                pn = clamp(round(jitter(8 - 5*r_post, 0.6)), 0, 10)
                mb = clamp(round(jitter(3 + 5*r_post, 0.5)), 0, 10)
                ur = clamp(jitter(600 + 800*r_post, 90), 300, 3000)
                ct = clamp(jitter(max(0, 200 - 190*r_post), 15), 0, 400)
                af_a = 1 if r_post < 0.4 else 0
                so = 1 if r_post < 0.5 else 0
                iv = 1 if r_post < 0.6 else 0

        # ── FAST TRACK ───────────────────────────────────────────────────
        elif arch == "fast_track":
            r_fast = day / max_days
            hr = clamp(jitter(hr0 - 12*r_fast, 1.5), 65, 98)
            bps = clamp(jitter(bp_sys0 - 12*r_fast, 2), 110, 140)
            bpd = clamp(jitter(bp_dia0 - 6*r_fast, 1.5), 65, 88)
            tmp = clamp(jitter(temp0 - 1.2*r_fast, 0.1), 97.8, 99.8)
            sp = clamp(jitter(spo2_0 + 2*r_fast, 0.3), 95, 99)
            wbc = clamp(jitter(wbc0 - 3.5*r_fast, 0.3), 7, 14)
            cr = clamp(jitter(creat0 - 0.1*r_fast, 0.03), 0.85, 1.2)
            hg = clamp(jitter(hgb0 - 0.5*r_fast, 0.15), 9.5, 12.5)
            pn = clamp(round(jitter(pain0 - 5*r_fast, 0.4)), 0, 10)
            mb = clamp(round(jitter(mob0 + 6*r_fast, 0.4)), 0, 10)
            ur = clamp(jitter(urine0 + 400*r_fast, 60), 900, 2200)
            ct = clamp(jitter(max(0, ct0 - 140*r_fast), 8), 0, 250)
            af_a = 0
            so = 1 if day == 1 else 0
            iv = 1 if day <= 2 else 0

        # ── MORTALITY ────────────────────────────────────────────────────
        elif arch == "mortality":
            det = day / max_days
            hr = clamp(jitter(hr0 + 10*det + 5*math.sin(day*0.8), 5), 45, 145)
            bps = clamp(jitter(bp_sys0 - 20*det + 10*math.sin(day*0.6), 8), 70, 190)
            bpd = clamp(jitter(bp_dia0 - 10*det + 5*math.sin(day*0.6), 4), 40, 115)
            tmp = clamp(jitter(temp0 + 0.5*det + 0.5*math.sin(day*0.7), 0.4), 97, 104.5)
            sp = clamp(jitter(spo2_0 - 5*det - 2*math.sin(day*0.5), 1.2), 78, 96)
            wbc = clamp(jitter(wbc0 + 4*det + 2*math.sin(day*0.6), 1.0), 2, 30)
            cr = clamp(jitter(creat0 + 0.8*det + 0.3*math.sin(day*0.5), 0.15), 0.5, 5.0)
            hg = clamp(jitter(hgb0 - 2.5*det, 0.4), 5.5, 14)
            pn = clamp(round(jitter(9 + 1*det, 0.5)), 0, 10)
            mb = clamp(round(jitter(max(0, 1 - 1*det), 0.3)), 0, 3)
            ur = clamp(jitter(max(100, 600 - 400*det), 80), 0, 1500)
            ct = clamp(jitter(300 + 100*det + 50*math.sin(day*0.8), 25), 50, 800)
            af_a = 1 if random.random() < 0.5 + 0.3*det else 0
            so = 1
            iv = 1

        rows.append({
            "patient_id": patient["patient_id"], "post_op_day": day,
            "date": (date.fromisoformat(patient["surgery_date"]) + timedelta(days=day)).isoformat(),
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

    # ── Discharge-ready labels ──────────────────────────────────────────────
    for i, row in enumerate(rows):
        if arch == "mortality":
            row["discharge_ready"] = 0
            continue
        prev = rows[i-1] if i >= 1 else row
        ready = True
        if not (60 <= row["heart_rate"] <= 100): ready = False
        if not (100 <= row["bp_systolic"] <= 140
                and 60 <= row["bp_diastolic"] <= 90): ready = False
        if row["temperature"] >= 99.5 or prev["temperature"] >= 99.5:
            ready = False
        if row["spo2"] < 95 or row["supplemental_o2"] == 1: ready = False
        if not (4 <= row["wbc"] <= 11): ready = False
        if row["creatinine"] > 1.3: ready = False
        if i >= 1 and row["creatinine"] > prev["creatinine"] + 0.1:
            ready = False
        if row["hemoglobin"] < 8.5: ready = False
        if row["pain_score"] > 4: ready = False
        if row["mobility_score"] < 5: ready = False
        if row["urine_output"] < 800: ready = False
        if row["chest_tube_output"] > 20: ready = False
        if row["af_active"] == 1 or prev["af_active"] == 1: ready = False
        if row["iv_medications"] == 1: ready = False
        row["discharge_ready"] = 1 if ready else 0

    # ── Forward-looking label: ready_within_2d ──────────────────────────────
    # For each day, check if patient becomes discharge_ready within
    # the next 0-2 days. This gives the model trajectory signal instead
    # of a deterministic current-state rule.
    for i, row in enumerate(rows):
        future_ready = 0
        for j in range(i, min(i + 3, len(rows))):
            if rows[j]["discharge_ready"] == 1:
                future_ready = 1
                break
        row["ready_within_2d"] = future_ready

    return rows


# ── Derive complication labels from vitals ───────────────────────────────────
def derive_complication_labels(vitals_rows):
    """Derive AF, AKI, SSI labels from vitals."""
    had_af = 0
    for row in vitals_rows:
        if row["post_op_day"] >= 3 and row["af_active"] == 1:
            had_af = 1
            break

    had_aki = 0
    if vitals_rows:
        baseline_cr = vitals_rows[0]["creatinine"]
        for row in vitals_rows[1:]:
            if row["creatinine"] >= baseline_cr + 0.3:
                had_aki = 1
                break
            if row["creatinine"] >= baseline_cr * 1.5:
                had_aki = 1
                break

    had_ssi = 0
    for row in vitals_rows:
        if row["post_op_day"] >= 3:
            if row["temperature"] >= 100.4 and row["wbc"] > 12:
                had_ssi = 1
                break

    return had_af, had_aki, had_ssi


def derive_readmission_probability(patient, vitals_rows, had_af, had_aki, had_ssi):
    """Compute 30-day readmission probability from clinical risk factors."""
    prob = 0.08
    age = patient["age"]
    comorbidities = patient["comorbidities"]
    comorb_count = comorbidities.count(";") + 1 if comorbidities != "None" else 0

    if age >= 75: prob += 0.06
    elif age >= 65: prob += 0.03
    prob += comorb_count * 0.025
    if had_af: prob += 0.04
    if had_aki: prob += 0.06
    if had_ssi: prob += 0.08

    stay_len = len(vitals_rows)
    if stay_len > 14: prob += 0.08
    elif stay_len > 10: prob += 0.04
    elif stay_len > 8: prob += 0.02

    if vitals_rows:
        last = vitals_rows[-1]
        if last["creatinine"] > 1.3: prob += 0.03
        if last["pain_score"] > 4: prob += 0.02
        if last["hemoglobin"] < 9.0: prob += 0.02
        if last.get("chest_tube_output", 0) > 50: prob += 0.02

    if "Diabetes" in comorbidities: prob += 0.02
    if "COPD" in comorbidities: prob += 0.03
    if "CKD" in comorbidities: prob += 0.04

    if patient["archetype"] == "bounce_back": prob += 0.10
    if patient["archetype"] == "prolonged_icu": prob += 0.08

    return min(prob, 0.65)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    patients = []
    all_vitals = []
    all_investigations = []
    all_treatment = []

    # ── Historical patients (completed episodes) ─────────────────────────────
    print(f"Generating {NUM_HISTORICAL} historical patients...")
    for pid in range(1, NUM_HISTORICAL + 1):
        p = generate_patient(pid, status="historical")
        vitals = generate_vitals(p)

        had_af, had_aki, had_ssi = derive_complication_labels(vitals)

        if p["archetype"] == "mortality":
            p["discharge_date"] = ""
            p["discharge_day"] = p["total_stay_days"]
            p["readmitted_30d"] = ""
            p["had_af_complication"] = had_af
            p["had_aki_complication"] = had_aki
            p["had_ssi_complication"] = had_ssi
            p["outcome"] = "deceased"
        else:
            readmit_prob = derive_readmission_probability(
                p, vitals, had_af, had_aki, had_ssi)
            readmitted = 1 if random.random() < readmit_prob else 0
            discharge_day = p["total_stay_days"]
            discharge_date = (
                date.fromisoformat(p["surgery_date"])
                + timedelta(days=discharge_day)
            ).isoformat()
            p["discharge_date"] = discharge_date
            p["discharge_day"] = discharge_day
            p["readmitted_30d"] = readmitted
            p["had_af_complication"] = had_af
            p["had_aki_complication"] = had_aki
            p["had_ssi_complication"] = had_ssi
            p["outcome"] = "discharged"

        patients.append(p)
        all_vitals.extend(vitals)
        # Generate investigations & treatment only for active patients (below)
        # to keep CSV sizes reasonable. Historical patients don't need UI display.

    # ── Active patients (partial stays) ──────────────────────────────────────
    # First 10 are near-discharge (uncomplicated/fast_track at end of stay)
    # to ensure variety in readiness labels.
    NUM_NEAR_DISCHARGE = 10
    print(f"Generating {NUM_ACTIVE} active patients ({NUM_NEAR_DISCHARGE} near-discharge)...")
    for pid in range(NUM_HISTORICAL + 1, NUM_HISTORICAL + NUM_ACTIVE + 1):
        idx = pid - NUM_HISTORICAL  # 1-based index within active set

        if idx <= NUM_NEAR_DISCHARGE:
            # Force near-discharge patients: uncomplicated or fast_track,
            # at end of stay so all/most criteria are met
            p = generate_patient(pid, status="active")
            p["archetype"] = "fast_track" if idx <= 4 else "uncomplicated"
            p["total_stay_days"] = base_stay_days(p["archetype"], p["age"])
            total = p["total_stay_days"]
            # Generate nearly full stay (last day or two)
            days_so_far = total - random.randint(0, 1)
            vitals = generate_vitals(p, days_to_generate=days_so_far)
        else:
            p = generate_patient(pid, status="active")
            total = p["total_stay_days"]
            days_so_far = random.randint(max(1, total // 3), max(2, total - 1))
            vitals = generate_vitals(p, days_to_generate=days_so_far)

        p["discharge_date"] = ""
        p["discharge_day"] = ""
        p["readmitted_30d"] = ""
        p["had_af_complication"] = ""
        p["had_aki_complication"] = ""
        p["had_ssi_complication"] = ""
        p["outcome"] = ""

        patients.append(p)
        all_vitals.extend(vitals)

    # ── Reassign ward/bed for active patients to respect capacity ────────────
    # Historical patients keep their random ward/bed (not shown on flow page).
    # Active patients get unique, valid ward+bed combos within capacity limits.
    WARD_CAPACITY = {
        "4A": 8, "4B": 8, "4C": 10,
        "5A": 12, "5B": 12, "5C": 12,
        "6A": 10, "6B": 10,
    }
    # Build pool of all available (ward, bed) slots
    all_slots = []
    for w, cap in WARD_CAPACITY.items():
        for b in range(1, cap + 1):
            all_slots.append((w, b))
    random.shuffle(all_slots)

    active_patients = [p for p in patients if p["status"] == "active"]
    for i, p in enumerate(active_patients):
        if i < len(all_slots):
            p["ward"], p["bed_number"] = all_slots[i]
        # else: keep original (shouldn't happen — 82 slots > 50 patients)

    # ── Generate investigations & treatment in a SEPARATE pass ───────────────
    # This must happen AFTER all patients/vitals are generated so it doesn't
    # consume random state and alter the vitals sequence (which must match
    # the original app exactly).
    print("Generating investigations & treatment for active patients...")
    active_patients = [p for p in patients if p["status"] == "active"]
    for p in active_patients:
        pid = p["patient_id"]
        p_vitals = [v for v in all_vitals if v["patient_id"] == pid]
        inv_rows = generate_investigations(p, p_vitals)
        all_investigations.extend(inv_rows)
        tx_rows = generate_treatment(p, p_vitals)
        all_treatment.extend(tx_rows)

    # ── Write CSVs ───────────────────────────────────────────────────────────
    p_fields = [
        "patient_id", "first_name", "last_name", "age", "gender", "mrn",
        "admission_date", "surgery_date", "ward", "bed_number", "archetype",
        "comorbidities", "status", "discharge_date", "discharge_day",
        "readmitted_30d", "had_af_complication", "had_aki_complication",
        "had_ssi_complication", "outcome",
    ]
    with open(os.path.join(ROOT_DIR, "patients.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=p_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(patients)

    v_fields = [
        "patient_id", "post_op_day", "date", "heart_rate", "bp_systolic",
        "bp_diastolic", "temperature", "spo2", "wbc", "creatinine",
        "hemoglobin", "pain_score", "mobility_score", "urine_output",
        "chest_tube_output", "af_active", "supplemental_o2",
        "iv_medications", "discharge_ready", "ready_within_2d",
    ]
    with open(os.path.join(ROOT_DIR, "daily_vitals.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=v_fields)
        w.writeheader()
        w.writerows(all_vitals)

    # ── Investigations CSV ──────────────────────────────────────────────────
    inv_fields = ["patient_id", "post_op_day", "test_name", "category", "result", "flag"]
    with open(os.path.join(ROOT_DIR, "investigations.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=inv_fields)
        w.writeheader()
        w.writerows(all_investigations)

    # ── Treatment log CSV ───────────────────────────────────────────────────
    tx_fields = ["patient_id", "post_op_day", "phase", "category", "item_text", "status"]
    with open(os.path.join(ROOT_DIR, "treatment_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=tx_fields)
        w.writeheader()
        w.writerows(all_treatment)

    # ── Summary stats ────────────────────────────────────────────────────────
    hist = [p for p in patients if p["status"] == "historical"]
    act = [p for p in patients if p["status"] == "active"]
    print(f"\n{'='*60}")
    print(f"Generated {len(patients)} patients "
          f"({len(hist)} historical, {len(act)} active)")
    print(f"Generated {len(all_vitals)} vitals rows")
    print(f"{'='*60}")

    from collections import Counter
    arch_counts = Counter(p["archetype"] for p in hist)
    print(f"\nArchetype distribution (historical):")
    for arch, count in sorted(arch_counts.items(), key=lambda x: -x[1]):
        print(f"  {arch:25s} {count:4d} ({100*count/len(hist):.1f}%)")

    deceased = sum(1 for p in hist if p["outcome"] == "deceased")
    print(f"\nMortality: {deceased}/{len(hist)} ({100*deceased/len(hist):.1f}%)")

    alive_hist = [p for p in hist if p["outcome"] == "discharged"]
    readmitted = sum(1 for p in alive_hist if p["readmitted_30d"] == 1)
    print(f"Readmissions: {readmitted}/{len(alive_hist)} "
          f"({100*readmitted/len(alive_hist):.1f}%)")

    af = sum(1 for p in hist if p["had_af_complication"] == 1)
    aki = sum(1 for p in hist if p["had_aki_complication"] == 1)
    ssi = sum(1 for p in hist if p["had_ssi_complication"] == 1)
    print(f"AF: {af}/{len(hist)} ({100*af/len(hist):.1f}%)")
    print(f"AKI: {aki}/{len(hist)} ({100*aki/len(hist):.1f}%)")
    print(f"SSI: {ssi}/{len(hist)} ({100*ssi/len(hist):.1f}%)")

    stays = [p["total_stay_days"] for p in hist]
    print(f"\nStay length: min={min(stays)}, median={sorted(stays)[len(stays)//2]}, "
          f"max={max(stays)}, mean={sum(stays)/len(stays):.1f}")

    ready = sum(1 for v in all_vitals if v["discharge_ready"] == 1)
    ready2d = sum(1 for v in all_vitals if v["ready_within_2d"] == 1)
    print(f"Discharge-ready rows: {ready}/{len(all_vitals)} "
          f"({100*ready/len(all_vitals):.1f}%)")
    print(f"Ready-within-2d rows: {ready2d}/{len(all_vitals)} "
          f"({100*ready2d/len(all_vitals):.1f}%)")

    # New table stats
    print(f"\nInvestigations: {len(all_investigations)} records for {NUM_ACTIVE} active patients")
    from collections import Counter as Ctr
    inv_cats = Ctr(r["category"] for r in all_investigations)
    for cat, cnt in sorted(inv_cats.items(), key=lambda x: -x[1]):
        print(f"  {cat:12s} {cnt:4d}")
    print(f"Treatment log: {len(all_treatment)} records for {NUM_ACTIVE} active patients")
    tx_cats = Ctr(r["category"] for r in all_treatment)
    for cat, cnt in sorted(tx_cats.items(), key=lambda x: -x[1]):
        print(f"  {cat:12s} {cnt:4d}")


if __name__ == "__main__":
    main()

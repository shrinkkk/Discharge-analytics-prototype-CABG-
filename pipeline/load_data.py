"""
Load patients.csv and daily_vitals.csv into MySQL.

Usage:
    python pipeline/load_data.py --host localhost --user root --password YOUR_PASSWORD

Assumes the schema has already been created via:
    mysql -u root -p < pipeline/schema.sql
"""

import argparse
import csv
import os
import sys
import mysql.connector

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def nullable(val):
    """Convert empty strings to None for nullable columns."""
    return None if val == "" else val


def nullable_int(val):
    """Convert empty strings to None, otherwise to int."""
    return None if val == "" else int(val)


def load_patients(cursor, filepath=os.path.join(ROOT_DIR, "patients.csv")):
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cursor.execute(
                """INSERT INTO patients
                   (patient_id, first_name, last_name, age, gender, mrn,
                    admission_date, surgery_date, ward, bed_number, archetype,
                    comorbidities, status, discharge_date, discharge_day,
                    readmitted_30d, had_af_complication, had_aki_complication,
                    had_ssi_complication, outcome)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE first_name=VALUES(first_name)""",
                (
                    int(row["patient_id"]),
                    row["first_name"],
                    row["last_name"],
                    int(row["age"]),
                    row["gender"],
                    row["mrn"],
                    row["admission_date"],
                    row["surgery_date"],
                    row["ward"],
                    int(row["bed_number"]),
                    row["archetype"],
                    row["comorbidities"],
                    row["status"],
                    nullable(row["discharge_date"]),
                    nullable_int(row["discharge_day"]),
                    nullable_int(row["readmitted_30d"]),
                    nullable_int(row["had_af_complication"]),
                    nullable_int(row["had_aki_complication"]),
                    nullable_int(row["had_ssi_complication"]),
                    nullable(row.get("outcome", "")),
                ),
            )


def load_vitals(cursor, filepath=os.path.join(ROOT_DIR, "daily_vitals.csv")):
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cursor.execute(
                """INSERT INTO daily_vitals
                   (patient_id, post_op_day, date, heart_rate, bp_systolic, bp_diastolic,
                    temperature, spo2, wbc, creatinine, hemoglobin,
                    pain_score, mobility_score, urine_output, chest_tube_output,
                    af_active, supplemental_o2, iv_medications, discharge_ready,
                    ready_within_2d)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE heart_rate=VALUES(heart_rate)""",
                (
                    int(row["patient_id"]),
                    int(row["post_op_day"]),
                    row["date"],
                    float(row["heart_rate"]),
                    float(row["bp_systolic"]),
                    float(row["bp_diastolic"]),
                    float(row["temperature"]),
                    float(row["spo2"]),
                    float(row["wbc"]),
                    float(row["creatinine"]),
                    float(row["hemoglobin"]),
                    int(row["pain_score"]),
                    int(row["mobility_score"]),
                    int(row["urine_output"]),
                    int(row["chest_tube_output"]),
                    int(row["af_active"]),
                    int(row["supplemental_o2"]),
                    int(row["iv_medications"]),
                    int(row["discharge_ready"]),
                    int(row.get("ready_within_2d", 0)),
                ),
            )


def load_investigations(cursor, filepath=os.path.join(ROOT_DIR, "investigations.csv")):
    if not os.path.exists(filepath):
        print(f"  Skipping investigations (file not found: {filepath})")
        return
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cursor.execute(
                """INSERT INTO investigations
                   (patient_id, post_op_day, test_name, category, result, flag)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                (
                    int(row["patient_id"]),
                    int(row["post_op_day"]),
                    row["test_name"],
                    row["category"],
                    row["result"],
                    row["flag"],
                ),
            )


def load_treatment_log(cursor, filepath=os.path.join(ROOT_DIR, "treatment_log.csv")):
    if not os.path.exists(filepath):
        print(f"  Skipping treatment_log (file not found: {filepath})")
        return
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cursor.execute(
                """INSERT INTO treatment_log
                   (patient_id, post_op_day, phase, category, item_text, status)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                (
                    int(row["patient_id"]),
                    int(row["post_op_day"]),
                    row["phase"],
                    row["category"],
                    row["item_text"],
                    row["status"],
                ),
            )


def main():
    parser = argparse.ArgumentParser(description="Load CABG data into MySQL")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--user", default="root")
    parser.add_argument("--password", required=True)
    parser.add_argument("--database", default="cabg_patients")
    args = parser.parse_args()

    conn = mysql.connector.connect(
        host=args.host,
        user=args.user,
        password=args.password,
        database=args.database,
    )
    cursor = conn.cursor()

    print("Loading patients...")
    load_patients(cursor)
    print("Loading vitals...")
    load_vitals(cursor)
    print("Loading investigations...")
    load_investigations(cursor)
    print("Loading treatment log...")
    load_treatment_log(cursor)

    conn.commit()
    cursor.close()
    conn.close()
    print("Done — data loaded successfully.")


if __name__ == "__main__":
    main()

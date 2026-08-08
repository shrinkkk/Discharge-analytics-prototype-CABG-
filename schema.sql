-- CABG Discharge Prediction Dashboard — MySQL Schema
-- Run: mysql -u root -p < schema.sql

CREATE DATABASE IF NOT EXISTS cabg_patients;
USE cabg_patients;

-- Drop in reverse dependency order (children before parents)
DROP TABLE IF EXISTS treatment_log;
DROP TABLE IF EXISTS investigations;
DROP TABLE IF EXISTS ward_capacity;
DROP TABLE IF EXISTS daily_vitals;
DROP TABLE IF EXISTS patients;

CREATE TABLE patients (
    patient_id      INT PRIMARY KEY,
    first_name      VARCHAR(50)  NOT NULL,
    last_name       VARCHAR(50)  NOT NULL,
    age             INT          NOT NULL,
    gender          VARCHAR(10)  NOT NULL,
    mrn             VARCHAR(20)  NOT NULL UNIQUE,
    admission_date  DATE         NOT NULL,
    surgery_date    DATE         NOT NULL,
    ward            VARCHAR(10)  NOT NULL,
    bed_number      INT          NOT NULL,
    archetype       VARCHAR(30)  NOT NULL,
    comorbidities   VARCHAR(200),

    -- Historical vs active patient tracking
    status          VARCHAR(12)  NOT NULL DEFAULT 'active',   -- 'historical' or 'active'
    discharge_date  DATE         DEFAULT NULL,                -- NULL for active patients
    discharge_day   INT          DEFAULT NULL,                -- post-op day of discharge

    -- Outcome labels (populated for historical patients, NULL for active)
    readmitted_30d        TINYINT(1) DEFAULT NULL,   -- 30-day readmission
    had_af_complication   TINYINT(1) DEFAULT NULL,   -- new-onset AF during stay
    had_aki_complication  TINYINT(1) DEFAULT NULL,   -- acute kidney injury during stay
    had_ssi_complication  TINYINT(1) DEFAULT NULL,   -- surgical site infection during stay
    outcome              VARCHAR(20) DEFAULT NULL    -- 'discharged' or 'deceased'
);

CREATE TABLE daily_vitals (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    patient_id      INT          NOT NULL,
    post_op_day     INT          NOT NULL,
    date            DATE         NOT NULL,
    heart_rate      DECIMAL(5,1) NOT NULL,
    bp_systolic     DECIMAL(5,1) NOT NULL,
    bp_diastolic    DECIMAL(5,1) NOT NULL,
    temperature     DECIMAL(4,1) NOT NULL,
    spo2            DECIMAL(4,1) NOT NULL,
    wbc             DECIMAL(4,1) NOT NULL,
    creatinine      DECIMAL(4,2) NOT NULL,
    hemoglobin      DECIMAL(4,1) NOT NULL,
    pain_score      INT          NOT NULL,
    mobility_score  INT          NOT NULL,
    urine_output    INT          NOT NULL,
    chest_tube_output INT        NOT NULL,
    af_active       TINYINT(1)   NOT NULL DEFAULT 0,
    supplemental_o2 TINYINT(1)   NOT NULL DEFAULT 0,
    iv_medications  TINYINT(1)   NOT NULL DEFAULT 0,
    discharge_ready TINYINT(1)   NOT NULL DEFAULT 0,
    ready_within_2d TINYINT(1)   NOT NULL DEFAULT 0,

    FOREIGN KEY (patient_id) REFERENCES patients(patient_id),
    UNIQUE KEY uq_patient_day (patient_id, post_op_day)
);

-- ── Investigations & tests ─────────────────────────────────────────────────
CREATE TABLE investigations (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    patient_id      INT          NOT NULL,
    post_op_day     INT          NOT NULL,
    test_name       VARCHAR(100) NOT NULL,
    category        VARCHAR(20)  NOT NULL,   -- 'lab', 'imaging', 'cardiac', 'micro', 'bedside'
    result          VARCHAR(500) NOT NULL,
    flag            VARCHAR(10)  NOT NULL DEFAULT 'normal',  -- 'normal', 'high', 'low', 'critical', 'info'

    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
);

-- ── Ward capacity (for patient flow page) ─────────────────────────────────
CREATE TABLE ward_capacity (
    ward            VARCHAR(10) PRIMARY KEY,
    total_beds      INT NOT NULL,
    ward_type       VARCHAR(20) NOT NULL DEFAULT 'general'   -- 'icu', 'stepdown', 'general'
);

-- Default ward configuration (realistic cardiac surgery unit)
INSERT INTO ward_capacity (ward, total_beds, ward_type) VALUES
    ('4A', 8,  'icu'),
    ('4B', 8,  'icu'),
    ('4C', 10, 'stepdown'),
    ('5A', 12, 'general'),
    ('5B', 12, 'general'),
    ('5C', 12, 'general'),
    ('6A', 10, 'general'),
    ('6B', 10, 'general');

-- ── Day-by-day treatment & course ──────────────────────────────────────────
CREATE TABLE treatment_log (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    patient_id      INT          NOT NULL,
    post_op_day     INT          NOT NULL,
    phase           VARCHAR(30)  NOT NULL,   -- 'ICU', 'Step-down', 'Ward'
    category        VARCHAR(30)  NOT NULL,   -- 'medication', 'procedure', 'milestone', 'observation'
    item_text       VARCHAR(300) NOT NULL,
    status          VARCHAR(20)  NOT NULL DEFAULT 'active',  -- 'started', 'continued', 'stopped', 'completed', 'active'

    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
);

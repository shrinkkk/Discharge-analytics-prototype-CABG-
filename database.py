"""
database.py — MySQL connection and query helpers.

All database access goes through this module. The rest of the app
never imports mysql.connector directly. Uses SQLAlchemy engine so
pandas.read_sql doesn't emit warnings.
"""

import streamlit as st
import pandas as pd
from sqlalchemy import create_engine, text


@st.cache_resource
def get_db_engine():
    """
    Create a SQLAlchemy engine using session state config (from the DB settings
    popover) or falling back to Streamlit secrets / defaults.
    """
    if "db_config" in st.session_state:
        cfg = st.session_state["db_config"]
        host = cfg.get("host", "localhost")
        user = cfg.get("user", "root")
        password = cfg.get("password", "")
        database = cfg.get("database", "cabg_patients")
    else:
        host = st.secrets.get("db_host", "localhost")
        user = st.secrets.get("db_user", "root")
        password = st.secrets.get("db_password", "")
        database = st.secrets.get("db_name", "cabg_patients")
    try:
        url = f"mysql+mysqlconnector://{user}:{password}@{host}/{database}"
        engine = create_engine(url, pool_pre_ping=True, pool_recycle=300)
        # Test the connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return engine
    except Exception:
        return None


def get_connection():
    """Return a live SQLAlchemy engine, or None."""
    return get_db_engine()


# ── Cached queries ───────────────────────────────────────────────────────────

@st.cache_data(ttl=60)
def load_patient_list() -> pd.DataFrame:
    """Load only ACTIVE patients (shown on the dashboard)."""
    engine = get_connection()
    if engine is None:
        return pd.DataFrame()
    return pd.read_sql(
        "SELECT * FROM patients WHERE status = 'active' ORDER BY patient_id", engine
    )


@st.cache_data(ttl=300)
def load_historical_patients() -> pd.DataFrame:
    """Load historical patients with outcome labels (for model training)."""
    engine = get_connection()
    if engine is None:
        return pd.DataFrame()
    return pd.read_sql(
        "SELECT * FROM patients WHERE status = 'historical' ORDER BY patient_id", engine
    )


@st.cache_data(ttl=60)
def load_vitals(patient_id: int) -> pd.DataFrame:
    """Load daily vitals for a single patient, ordered by post-op day."""
    engine = get_connection()
    if engine is None:
        return pd.DataFrame()
    return pd.read_sql(
        "SELECT * FROM daily_vitals WHERE patient_id = %s ORDER BY post_op_day",
        engine, params=(patient_id,),
    )


@st.cache_data(ttl=300)
def load_all_vitals() -> pd.DataFrame:
    """
    Load vitals for ALL patients. Used to compute age-group percentile bands.
    Cached for 5 minutes since this is a heavier query.
    """
    engine = get_connection()
    if engine is None:
        return pd.DataFrame()
    return pd.read_sql("SELECT * FROM daily_vitals ORDER BY patient_id, post_op_day", engine)


@st.cache_data(ttl=300)
def load_patients_with_vitals() -> pd.DataFrame:
    """
    Join patients + vitals for age-group analysis.
    Returns a merged DataFrame with patient demographics alongside daily vitals.
    """
    engine = get_connection()
    if engine is None:
        return pd.DataFrame()
    query = """
        SELECT p.patient_id, p.age, p.comorbidities, p.archetype,
               v.post_op_day, v.heart_rate, v.bp_systolic, v.bp_diastolic,
               v.temperature, v.spo2, v.wbc, v.creatinine, v.hemoglobin,
               v.pain_score, v.mobility_score, v.urine_output,
               v.chest_tube_output, v.af_active, v.supplemental_o2,
               v.iv_medications, v.discharge_ready
        FROM patients p
        JOIN daily_vitals v ON p.patient_id = v.patient_id
        ORDER BY p.patient_id, v.post_op_day
    """
    return pd.read_sql(query, engine)


@st.cache_data(ttl=60)
def load_investigations(patient_id: int) -> pd.DataFrame:
    """Load investigation records for a single patient."""
    engine = get_connection()
    if engine is None:
        return pd.DataFrame()
    return pd.read_sql(
        "SELECT * FROM investigations WHERE patient_id = %s ORDER BY post_op_day",
        engine, params=(patient_id,),
    )


@st.cache_data(ttl=60)
def load_treatment_log(patient_id: int) -> pd.DataFrame:
    """Load treatment timeline for a single patient."""
    engine = get_connection()
    if engine is None:
        return pd.DataFrame()
    return pd.read_sql(
        "SELECT * FROM treatment_log WHERE patient_id = %s ORDER BY post_op_day",
        engine, params=(patient_id,),
    )


@st.cache_data(ttl=60)
def load_ward_capacity() -> pd.DataFrame:
    """Load ward capacity configuration."""
    engine = get_connection()
    if engine is None:
        return pd.DataFrame()
    return pd.read_sql("SELECT * FROM ward_capacity ORDER BY ward", engine)


def load_bed_occupancy() -> pd.DataFrame:
    """Load current bed occupancy: active patients grouped by ward."""
    engine = get_connection()
    if engine is None:
        return pd.DataFrame()
    return pd.read_sql(
        "SELECT ward, bed_number, patient_id, first_name, last_name "
        "FROM patients WHERE status = 'active' ORDER BY ward, bed_number",
        engine,
    )


def get_next_patient_id() -> int:
    """Get the next available patient_id."""
    engine = get_connection()
    if engine is None:
        return 9001
    with engine.connect() as conn:
        result = conn.execute(text("SELECT MAX(patient_id) FROM patients"))
        max_id = result.scalar()
        return (max_id or 0) + 1


def discharge_patient(patient_id: int, discharge_day: int):
    """Transition a patient from active to historical (discharged)."""
    engine = get_connection()
    if engine is None:
        return False
    with engine.connect() as conn:
        conn.execute(
            text(
                "UPDATE patients SET status = 'historical', "
                "discharge_date = CURDATE(), discharge_day = :dd, "
                "outcome = 'discharged' WHERE patient_id = :pid AND status = 'active'"
            ),
            {"dd": discharge_day, "pid": patient_id},
        )
        conn.commit()
    return True


def admit_patient(patient_data: dict, vitals_rows: list,
                  investigation_rows: list, treatment_rows: list):
    """Insert a new patient with their vitals, investigations, and treatment."""
    engine = get_connection()
    if engine is None:
        return False
    with engine.connect() as conn:
        conn.execute(
            text(
                "INSERT INTO patients "
                "(patient_id, first_name, last_name, age, gender, mrn, "
                "admission_date, surgery_date, ward, bed_number, archetype, "
                "comorbidities, status) "
                "VALUES (:patient_id, :first_name, :last_name, :age, :gender, :mrn, "
                ":admission_date, :surgery_date, :ward, :bed_number, :archetype, "
                ":comorbidities, 'active')"
            ),
            patient_data,
        )
        for v in vitals_rows:
            conn.execute(
                text(
                    "INSERT INTO daily_vitals "
                    "(patient_id, post_op_day, date, heart_rate, bp_systolic, bp_diastolic, "
                    "temperature, spo2, wbc, creatinine, hemoglobin, "
                    "pain_score, mobility_score, urine_output, chest_tube_output, "
                    "af_active, supplemental_o2, iv_medications, discharge_ready, ready_within_2d) "
                    "VALUES (:patient_id, :post_op_day, :date, :heart_rate, :bp_systolic, :bp_diastolic, "
                    ":temperature, :spo2, :wbc, :creatinine, :hemoglobin, "
                    ":pain_score, :mobility_score, :urine_output, :chest_tube_output, "
                    ":af_active, :supplemental_o2, :iv_medications, :discharge_ready, :ready_within_2d)"
                ),
                v,
            )
        for inv in investigation_rows:
            conn.execute(
                text(
                    "INSERT INTO investigations "
                    "(patient_id, post_op_day, test_name, category, result, flag) "
                    "VALUES (:patient_id, :post_op_day, :test_name, :category, :result, :flag)"
                ),
                inv,
            )
        for tx in treatment_rows:
            conn.execute(
                text(
                    "INSERT INTO treatment_log "
                    "(patient_id, post_op_day, phase, category, item_text, status) "
                    "VALUES (:patient_id, :post_op_day, :phase, :category, :item_text, :status)"
                ),
                tx,
            )
        conn.commit()
    return True


def clear_all_caches():
    """Clear all Streamlit caches — call after admit/discharge."""
    st.cache_resource.clear()
    st.cache_data.clear()


def reconnect_with_config(host, user, password, database):
    """Store new DB config and force reconnection."""
    clear_all_caches()
    st.session_state["db_config"] = {
        "host": host, "user": user,
        "password": password, "database": database,
    }

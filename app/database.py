"""SQLite layer. Layer 2 of WardGuard's data sanctity: CHECK and FK constraints.

Even if a bad value got past Pydantic, SQLite would refuse to store it.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional

from . import clinical_engine as engine

SCHEMA = """
CREATE TABLE IF NOT EXISTS beds (
    bed_id TEXT PRIMARY KEY,
    ward_type TEXT NOT NULL CHECK(ward_type IN ('CASUALTY', 'POST_OP')),
    patient_name TEXT NOT NULL,
    age INTEGER NOT NULL CHECK(age BETWEEN 0 AND 120),
    sex TEXT NOT NULL CHECK(sex IN ('M', 'F', 'O')),
    admission_date TEXT NOT NULL,
    admitting_diagnosis TEXT NOT NULL,
    allergies TEXT NOT NULL DEFAULT 'None',
    vte_history TEXT NOT NULL DEFAULT '[]',  -- Wells history items on record, JSON list (see clinical_engine.VTE_RECORD_ITEMS)
    history TEXT NOT NULL DEFAULT '{}',      -- admission history for the spoken briefing, JSON (see SEED_HISTORY)
    risk_level TEXT NOT NULL DEFAULT 'GREEN' CHECK(risk_level IN ('GREEN', 'AMBER', 'RED')),
    latest_news2 INTEGER CHECK(latest_news2 IS NULL OR latest_news2 BETWEEN 0 AND 20),
    status TEXT NOT NULL DEFAULT 'ADMITTED' CHECK(status IN ('ADMITTED'))
);

CREATE TABLE IF NOT EXISTS clinical_entries (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    bed_id TEXT NOT NULL REFERENCES beds(bed_id) ON DELETE CASCADE,
    scenario_mode TEXT NOT NULL CHECK(scenario_mode IN ('CASUALTY', 'POST_OP')),
    raw_transcript TEXT NOT NULL,
    respiration_rate INTEGER CHECK(respiration_rate IS NULL OR respiration_rate BETWEEN 4 AND 60),
    spo2_percent INTEGER CHECK(spo2_percent IS NULL OR spo2_percent BETWEEN 50 AND 100),
    on_supplemental_o2 INTEGER NOT NULL DEFAULT 0 CHECK(on_supplemental_o2 IN (0, 1)),
    systolic_bp INTEGER CHECK(systolic_bp IS NULL OR systolic_bp BETWEEN 40 AND 260),
    diastolic_bp INTEGER CHECK(diastolic_bp IS NULL OR diastolic_bp BETWEEN 20 AND 180),
    pulse_rate INTEGER CHECK(pulse_rate IS NULL OR pulse_rate BETWEEN 25 AND 240),
    temperature_c REAL CHECK(temperature_c IS NULL OR temperature_c BETWEEN 30.0 AND 44.0),
    consciousness_acvpu TEXT CHECK(consciousness_acvpu IS NULL OR consciousness_acvpu IN ('A', 'C', 'V', 'P', 'U')),
    gcs_score INTEGER CHECK(gcs_score IS NULL OR gcs_score BETWEEN 3 AND 15),
    urine_output_6h_ml INTEGER CHECK(urine_output_6h_ml IS NULL OR urine_output_6h_ml BETWEEN 0 AND 5000),
    skin_status TEXT CHECK(skin_status IS NULL OR skin_status IN ('WARM_DRY', 'COLD_CLAMMY', 'FEBRILE', 'PALE')),
    hydration_status TEXT CHECK(hydration_status IS NULL OR hydration_status IN ('EUVOLEMIC', 'DEHYDRATED', 'OVERHYDRATED')),
    abdomen_flags TEXT NOT NULL DEFAULT '[]',
    drain_output_ml INTEGER CHECK(drain_output_ml IS NULL OR drain_output_ml BETWEEN 0 AND 5000),
    ng_output_ml INTEGER CHECK(ng_output_ml IS NULL OR ng_output_ml BETWEEN 0 AND 5000),
    dvt_signs INTEGER NOT NULL DEFAULT 0 CHECK(dvt_signs IN (0, 1)),
    news2_score INTEGER CHECK(news2_score IS NULL OR news2_score BETWEEN 0 AND 20),
    qsofa_score INTEGER CHECK(qsofa_score IS NULL OR qsofa_score BETWEEN 0 AND 3),
    wells_dvt_risk TEXT CHECK(wells_dvt_risk IS NULL OR wells_dvt_risk IN ('LOW', 'MODERATE', 'HIGH')),
    aki_flag INTEGER NOT NULL DEFAULT 0 CHECK(aki_flag IN (0, 1)),
    teaching_pearl TEXT,
    confirmed_by_voice INTEGER NOT NULL DEFAULT 0 CHECK(confirmed_by_voice IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CHECK(systolic_bp IS NULL OR diastolic_bp IS NULL OR systolic_bp > diastolic_bp)
);

CREATE TABLE IF NOT EXISTS escalations (
    escalation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    bed_id TEXT NOT NULL REFERENCES beds(bed_id) ON DELETE CASCADE,
    entry_id INTEGER NOT NULL REFERENCES clinical_entries(entry_id) ON DELETE CASCADE,
    severity TEXT NOT NULL CHECK(severity IN ('AMBER', 'RED')),
    trigger_reason TEXT NOT NULL,
    isbar_payload TEXT NOT NULL,
    pending_labs TEXT NOT NULL DEFAULT '[]',
    acknowledged INTEGER NOT NULL DEFAULT 0 CHECK(acknowledged IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Teaching-notes library. General clinical knowledge only, never patient data, so it is kept across
-- "Reset Demo" and shared between beds: one note per topic and post-op stage, reused every time.
CREATE TABLE IF NOT EXISTS teaching_notes (
    note_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ward_type TEXT NOT NULL CHECK(ward_type IN ('CASUALTY', 'POST_OP', 'ANY')),
    topic TEXT NOT NULL,                       -- standard name, e.g. pancreatectomy
    display_name TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT 'any',         -- post-op day band: day 0-1, day 2-3, day 4-7, day 8+, or any
    note TEXT NOT NULL,                        -- read aloud: no citations, no drug doses
    sources TEXT NOT NULL DEFAULT '[]',        -- JSON list, shown on screen only
    status TEXT NOT NULL CHECK(status IN ('draft', 'reviewed', 'rejected')),
    origin TEXT NOT NULL CHECK(origin IN ('builtin', 'claude')),
    model TEXT,
    reviewed_by TEXT,
    reviewed_at TIMESTAMP,
    uses INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(topic, stage, origin)
);

CREATE TABLE IF NOT EXISTS topic_aliases (
    alias TEXT PRIMARY KEY,                    -- what a doctor said, normalised ("whipple's")
    topic TEXT NOT NULL,
    origin TEXT NOT NULL CHECK(origin IN ('builtin', 'claude'))
);

CREATE TABLE IF NOT EXISTS his_audit_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    bed_id TEXT NOT NULL REFERENCES beds(bed_id) ON DELETE CASCADE,
    action_type TEXT NOT NULL CHECK(action_type IN ('HIS_WRITEBACK', 'VALIDATION_REJECTED')),
    target_system TEXT NOT NULL DEFAULT 'HOSPITAL_HIS_EMR',
    payload_json TEXT NOT NULL,
    voice_confirmed INTEGER NOT NULL DEFAULT 0 CHECK(voice_confirmed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

TABLES = {
    "beds": "bed_id",
    "clinical_entries": "entry_id",
    "escalations": "escalation_id",
    "his_audit_log": "log_id",
    "teaching_notes": "note_id",
}

ENTRY_COLUMNS = [
    "respiration_rate", "spo2_percent", "on_supplemental_o2", "systolic_bp", "diastolic_bp",
    "pulse_rate", "temperature_c", "consciousness_acvpu", "gcs_score", "urine_output_6h_ml",
    "skin_status", "hydration_status", "abdomen_flags", "drain_output_ml", "ng_output_ml",
    "dvt_signs",
]

SEED_BEDS = [
    ("C-14", "CASUALTY", "Ramesh Kumar", 58, "M", "High fever & abdominal pain", "Penicillin", "AMBER", None, "ADMITTED"),
    ("C-08", "CASUALTY", "Suresh Gowda", 67, "M", "Community-acquired pneumonia", "None", "AMBER", 4, "ADMITTED"),
    ("C-03", "CASUALTY", "Anita Sharma", 34, "F", "Dengue fever monitoring", "None", "GREEN", 1, "ADMITTED"),
    ("P-22", "POST_OP", "Kavita Devi", 62, "F", "Day 2 post-laparotomy", "Sulfa", "AMBER", None, "ADMITTED"),
    ("P-19", "POST_OP", "Mohammed Irfan", 49, "M", "Day 1 post-appendectomy", "None", "GREEN", 0, "ADMITTED"),
    ("P-15", "POST_OP", "Lakshmi Narayanan", 71, "F", "Day 3 post hip replacement", "None", "GREEN", 0, "ADMITTED"),
    ("P-08", "POST_OP", "Prakash Reddy", 56, "M", "Day 4 post Whipple's pancreaticoduodenectomy", "None", "GREEN", 0, "ADMITTED"),
]
# Wells DVT history on the patient record (recorded once at admission, used on every round).
SEED_VTE_HISTORY = {"P-15": ["wells_previous_dvt"], "P-08": ["wells_active_cancer"]}
SEED_ADMIT_DAYS_AGO = {"C-14": 0, "C-08": 1, "C-03": 2, "P-22": 3, "P-19": 2, "P-15": 4, "P-08": 5}

# Admission history, read out by "Hey Wardy, history of bed P-22" (or just "Bed P-22") before the readings.
# Post-op: surgery_days_ago becomes surgery_date at seed time, so the post-op day stays right as days pass.
# procedure_key / condition_key pick the "watch for" teaching note in clinical_engine.BRIEFING_NOTES.
SEED_HISTORY = {
    "C-14": dict(complaint="3 days of high fever with chills and pain in the right upper abdomen",
                 story="Vomited twice on the way in. Looked flushed and unwell in triage.",
                 comorbidities=["type 2 diabetes on metformin"], condition_key="fever_abdominal_pain",
                 plan="Blood cultures before antibiotics, ultrasound of the abdomen, LFTs and lipase"),
    "C-08": dict(complaint="4 days of cough with yellow sputum, fever and breathlessness",
                 story="Wheezing on admission. Right lower zone consolidation on the chest X-ray. IV antibiotics started 1 hour ago.",
                 comorbidities=["hypertension", "a 30 pack-year smoking history, now stopped"], condition_key="pneumonia",
                 plan="Continue IV antibiotics, oxygen to keep sats 94 to 98, repeat chest X-ray in 48 hours"),
    "C-03": dict(complaint="5 days of fever with body aches and a rash",
                 story="Dengue NS1 positive. Platelets 92,000 on admission.",
                 comorbidities=[], condition_key="dengue",
                 plan="Oral fluids, daily platelets and haematocrit, no NSAIDs"),
    "P-22": dict(procedure="emergency laparotomy with adhesiolysis and small-bowel resection",
                 indication="adhesive small-bowel obstruction", surgery_days_ago=2, anaesthesia="general anaesthesia",
                 intraop="Blood loss about 400 ml. No intra-operative complications.",
                 drains=["pelvic drain"], lines=["NG tube on free drainage", "urinary catheter"],
                 comorbidities=["hypertension"], procedure_key="laparotomy_resection",
                 plan="Nil by mouth, IV fluids, chart drain and NG output, mobilise"),
    "P-19": dict(procedure="laparoscopic appendicectomy", indication="acute appendicitis, not perforated",
                 surgery_days_ago=1, anaesthesia="general anaesthesia", intraop="Minimal blood loss.",
                 drains=[], lines=[], comorbidities=[], procedure_key="appendicectomy",
                 plan="Oral diet, oral analgesia, likely discharge tomorrow"),
    "P-15": dict(procedure="right total hip replacement", indication="osteoarthritis of the right hip",
                 surgery_days_ago=3, anaesthesia="spinal anaesthesia", intraop="Blood loss about 500 ml.",
                 drains=[], lines=[], comorbidities=["hypertension", "a left leg DVT in 2019"],
                 procedure_key="hip_replacement",
                 plan="Physiotherapy twice a day, VTE prophylaxis, hip precautions"),
    "P-08": dict(procedure="Whipple's pancreaticoduodenectomy", indication="periampullary carcinoma",
                 surgery_days_ago=4, anaesthesia="general anaesthesia with an epidural",
                 intraop="Blood loss about 600 ml, one unit transfused.",
                 drains=["a drain beside the pancreatic anastomosis"],
                 lines=["NG tube", "urinary catheter", "central line"],
                 comorbidities=["diabetes, newly on insulin"], procedure_key="pancreatectomy",
                 plan="Drain fluid amylase today, sliding-scale insulin, NG clamp trial"),
}

# Baseline admission observations for the pre-scored beds. Their NEWS2 is
# computed by the engine at seed time and must equal the seeded latest_news2.
SEED_BASELINES = {
    "C-08": dict(respiration_rate=20, spo2_percent=91, on_supplemental_o2=False, systolic_bp=120, diastolic_bp=76,
                 pulse_rate=95, temperature_c=37.5, consciousness_acvpu="A"),
    "C-03": dict(respiration_rate=16, spo2_percent=98, on_supplemental_o2=False, systolic_bp=112, diastolic_bp=72,
                 pulse_rate=92, temperature_c=37.6, consciousness_acvpu="A"),
    "P-19": dict(respiration_rate=14, spo2_percent=98, on_supplemental_o2=False, systolic_bp=124, diastolic_bp=80,
                 pulse_rate=78, temperature_c=36.9, consciousness_acvpu="A", urine_output_6h_ml=420),
    "P-15": dict(respiration_rate=16, spo2_percent=97, on_supplemental_o2=False, systolic_bp=134, diastolic_bp=82,
                 pulse_rate=84, temperature_c=37.0, consciousness_acvpu="A", urine_output_6h_ml=380),
    "P-08": dict(respiration_rate=16, spo2_percent=97, on_supplemental_o2=False, systolic_bp=128, diastolic_bp=78,
                 pulse_rate=86, temperature_c=37.2, consciousness_acvpu="A", urine_output_6h_ml=300, drain_output_ml=80),
}

_version_lock = threading.Lock()
_version = 1


def bump_version() -> int:
    global _version
    with _version_lock:
        _version += 1
        return _version


def get_version() -> int:
    return _version


def db_path() -> str:
    return os.environ.get("DATABASE_PATH") or os.path.join(os.path.dirname(__file__), "..", "data", "wardguard.db")


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path(), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """All-or-nothing write. Any exception rolls back every statement."""
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    os.makedirs(os.path.dirname(os.path.abspath(db_path())), exist_ok=True)
    with get_conn() as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(SCHEMA)
        if "vte_history" not in {r[1] for r in conn.execute("PRAGMA table_info(beds)")}:
            # Databases created before VTE history existed: add the column and fill in the demo records.
            conn.execute("ALTER TABLE beds ADD COLUMN vte_history TEXT NOT NULL DEFAULT '[]'")
            for bed_id, items in SEED_VTE_HISTORY.items():
                conn.execute("UPDATE beds SET vte_history=? WHERE bed_id=?", (json.dumps(items), bed_id))
        if "history" not in {r[1] for r in conn.execute("PRAGMA table_info(beds)")}:
            # Databases created before the spoken briefing: add the column, the history and the new P-08 bed.
            conn.execute("ALTER TABLE beds ADD COLUMN history TEXT NOT NULL DEFAULT '{}'")
            have = {r[0] for r in conn.execute("SELECT bed_id FROM beds")}
            if have:
                for row in SEED_BEDS:
                    if row[0] in have:
                        conn.execute("UPDATE beds SET history=? WHERE bed_id=?", (_history_json(conn, row[0]), row[0]))
                    else:
                        _seed_bed(conn, row)
        if conn.execute("SELECT COUNT(*) FROM beds").fetchone()[0] == 0:
            _seed(conn)
        _seed_teaching(conn)
        conn.commit()
    bump_version()


def _history_json(conn: sqlite3.Connection, bed_id: str) -> str:
    h = dict(SEED_HISTORY.get(bed_id, {}))
    days = h.pop("surgery_days_ago", None)
    if days is not None:
        h["surgery_date"] = conn.execute("SELECT date('now', ?)", (f"-{days} days",)).fetchone()[0]
    return json.dumps(h)


def _seed_bed(conn: sqlite3.Connection, row: tuple) -> None:
    bed_id = row[0]
    conn.execute(
        """INSERT INTO beds (bed_id, ward_type, patient_name, age, sex, admission_date,
           admitting_diagnosis, allergies, risk_level, latest_news2, status)
           VALUES (?, ?, ?, ?, ?, date('now', ?), ?, ?, ?, ?, ?)""",
        (*row[:5], f"-{SEED_ADMIT_DAYS_AGO[bed_id]} days", *row[5:]),
    )
    conn.execute("UPDATE beds SET vte_history=?, history=? WHERE bed_id=?",
                 (json.dumps(SEED_VTE_HISTORY.get(bed_id, [])), _history_json(conn, bed_id), bed_id))
    obs = SEED_BASELINES.get(bed_id)
    if obs:
        bed = dict(conn.execute("SELECT * FROM beds WHERE bed_id=?", (bed_id,)).fetchone())
        bed["vte_history"] = json.loads(bed["vte_history"])
        scenario = "CASUALTY" if bed["ward_type"] == "CASUALTY" else "POST_OP"
        a = engine.assess(obs, scenario, bed)
        assert a.news2 == bed["latest_news2"] and a.risk == bed["risk_level"], (bed_id, a.news2, a.risk)
        insert_entry(conn, bed_id, scenario, "Seeded admission baseline observations", obs, a, voice=False)


def _seed_teaching(conn: sqlite3.Connection) -> None:
    """Built-in notes enter the library as clinician-reviewed; the text is refreshed from the code each start."""
    for topic, n in engine.BRIEFING_NOTES.items():
        ward = "POST_OP" if topic in ("pancreatectomy", "laparotomy_resection", "appendicectomy", "hip_replacement") else "CASUALTY"
        conn.execute(
            """INSERT INTO teaching_notes (ward_type, topic, display_name, stage, note, sources, status, origin, reviewed_by)
               VALUES (?, ?, ?, 'any', ?, ?, 'reviewed', 'builtin', 'WardGuard clinical team')
               ON CONFLICT(topic, stage, origin) DO UPDATE SET note=excluded.note, sources=excluded.sources""",
            (ward, topic, topic.replace("_", " ").capitalize(), n["note"], json.dumps(n["sources"])))
    for alias, topic in engine.TOPIC_ALIASES.items():
        conn.execute("INSERT OR IGNORE INTO topic_aliases (alias, topic, origin) VALUES (?, ?, 'builtin')",
                     (engine.normalise_topic(alias), topic))


def _seed(conn: sqlite3.Connection) -> None:
    for row in SEED_BEDS:
        _seed_bed(conn, row)


def reset_demo() -> None:
    with transaction() as conn:
        for t in ("his_audit_log", "escalations", "clinical_entries", "beds"):
            conn.execute(f"DELETE FROM {t}")
        conn.execute("DELETE FROM sqlite_sequence")
        _seed(conn)
    bump_version()


# ---------------------------------------------------------------- writes

def insert_entry(conn, bed_id: str, scenario: str, transcript: str, f: Dict, a, voice: bool) -> int:
    vals = []
    for c in ENTRY_COLUMNS:
        v = f.get(c)
        if c == "abdomen_flags":
            v = json.dumps(v or [])
        elif c in ("on_supplemental_o2", "dvt_signs"):
            v = int(bool(v))
        vals.append(v)
    cur = conn.execute(
        f"""INSERT INTO clinical_entries (bed_id, scenario_mode, raw_transcript, {", ".join(ENTRY_COLUMNS)},
            news2_score, qsofa_score, wells_dvt_risk, aki_flag, teaching_pearl, confirmed_by_voice)
            VALUES ({", ".join(["?"] * (len(ENTRY_COLUMNS) + 9))})""",
        (bed_id, scenario, transcript, *vals, a.news2, a.qsofa, a.wells_dvt_risk, int(a.aki_flag),
         a.teaching_pearl, int(voice)),
    )
    return cur.lastrowid


def insert_audit(conn, bed_id: str, action: str, payload: Dict, voice: bool = False) -> int:
    cur = conn.execute(
        "INSERT INTO his_audit_log (bed_id, action_type, payload_json, voice_confirmed) VALUES (?, ?, ?, ?)",
        (bed_id, action, json.dumps(payload, ensure_ascii=False, default=str), int(voice)),
    )
    return cur.lastrowid


def log_rejection(bed_id: str, payload: Dict) -> int:
    with transaction() as conn:
        log_id = insert_audit(conn, bed_id, "VALIDATION_REJECTED", payload, voice=False)
    bump_version()
    return log_id


def confirm_round(bed: Dict, scenario: str, transcript: str, f: Dict, a, voice: bool) -> Dict:
    """Turn 3: one atomic transaction across all four tables."""
    bed_id = bed["bed_id"]
    escalation_id = None
    with transaction() as conn:
        entry_id = insert_entry(conn, bed_id, scenario, transcript, f, a, voice)
        if a.risk in ("AMBER", "RED"):
            isbar = engine.build_isbar(bed, f, a)
            cur = conn.execute(
                """INSERT INTO escalations (bed_id, entry_id, severity, trigger_reason, isbar_payload, pending_labs)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (bed_id, entry_id, a.risk, "; ".join(a.reasons), json.dumps(isbar, ensure_ascii=False),
                 json.dumps(a.pending_labs)),
            )
            escalation_id = cur.lastrowid
        conn.execute("UPDATE beds SET risk_level=?, latest_news2=? WHERE bed_id=?", (a.risk, a.news2, bed_id))
        log_id = insert_audit(conn, bed_id, "HIS_WRITEBACK", {
            "entry_id": entry_id, "escalation_id": escalation_id, "scenario": scenario,
            "news2": a.news2, "qsofa": a.qsofa, "wells": a.wells_dvt_risk, "aki": a.aki_flag,
            "risk": a.risk, "reasons": a.reasons,
        }, voice)
    bump_version()
    return {"entry_id": entry_id, "escalation_id": escalation_id, "log_id": log_id}


def acknowledge(escalation_id: int) -> bool:
    with transaction() as conn:
        cur = conn.execute("UPDATE escalations SET acknowledged=1 WHERE escalation_id=? AND acknowledged=0", (escalation_id,))
        changed = cur.rowcount > 0
    if changed:
        bump_version()
    return changed


# ---------------------------------------------------------------- reads

def _rows(sql: str, args=()) -> List[Dict]:
    with get_conn() as conn:
        rows = [dict(r) for r in conn.execute(sql, args).fetchall()]
    for r in rows:
        for k in ("vte_history", "history"):
            if isinstance(r.get(k), str):
                r[k] = json.loads(r[k])
    return rows


def set_vte_history(bed_id: str, items: List[str]) -> None:
    with transaction() as conn:
        conn.execute("UPDATE beds SET vte_history=? WHERE bed_id=?", (json.dumps(sorted(set(items))), bed_id))
    bump_version()


def list_beds() -> List[Dict]:
    return _rows("""
        SELECT b.*,
               (SELECT COUNT(*) FROM escalations x WHERE x.bed_id=b.bed_id AND x.acknowledged=0) AS open_escalations
        FROM beds b
        ORDER BY CASE risk_level WHEN 'RED' THEN 0 WHEN 'AMBER' THEN 1 ELSE 2 END,
                 COALESCE(latest_news2, -1) DESC, bed_id""")


def get_bed(bed_id: str) -> Optional[Dict]:
    r = _rows("SELECT * FROM beds WHERE bed_id=?", (bed_id,))
    return r[0] if r else None


def latest_entry(bed_id: str, scenario: Optional[str] = None) -> Optional[Dict]:
    sql = "SELECT * FROM clinical_entries WHERE bed_id=?"
    args = [bed_id]
    if scenario:
        sql += " AND scenario_mode=?"
        args.append(scenario)
    r = _rows(sql + " ORDER BY entry_id DESC LIMIT 1", args)
    return r[0] if r else None


def list_escalations(bed_id: Optional[str] = None) -> List[Dict]:
    sql = "SELECT * FROM escalations"
    args = ()
    if bed_id:
        sql += " WHERE bed_id=?"
        args = (bed_id,)
    rows = _rows(sql + " ORDER BY escalation_id DESC", args)
    for r in rows:
        r["isbar_payload"] = json.loads(r["isbar_payload"])
        r["pending_labs"] = json.loads(r["pending_labs"])
    return rows


def list_audit(limit: int = 50) -> List[Dict]:
    return _rows("SELECT * FROM his_audit_log ORDER BY log_id DESC LIMIT ?", (limit,))


def snapshot(limit: int = 200) -> Dict:
    out = {}
    with get_conn() as conn:
        for t, pk in TABLES.items():
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})")]
            rows = [dict(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY {pk} DESC LIMIT ?", (limit,))]
            count = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            out[t] = {"pk": pk, "columns": cols, "count": count, "rows": rows}
    return out


# ---------------------------------------------------------------- teaching-notes library

_STAGE_ORDER = "CASE stage WHEN ? THEN 0 WHEN 'any' THEN 1 ELSE 2 END"


def resolve_topic(asked: str) -> Optional[str]:
    """'Whipple's' -> 'pancreatectomy' through the alias table; a standard name maps to itself."""
    a = engine.normalise_topic(asked)
    if not a:
        return None
    r = _rows("SELECT topic FROM topic_aliases WHERE alias=?", (a,))
    if r:
        return r[0]["topic"]
    t = a.replace(" ", "_")
    return t if _rows("SELECT 1 FROM teaching_notes WHERE topic=? LIMIT 1", (t,)) else None


def add_alias(alias: str, topic: str) -> None:
    with transaction() as conn:
        conn.execute("INSERT OR IGNORE INTO topic_aliases (alias, topic, origin) VALUES (?, ?, 'claude')",
                     (engine.normalise_topic(alias), topic))


def find_note(topic: str, stage: str) -> Optional[Dict]:
    """Best note for a topic and stage: reviewed before draft, the exact stage before 'any'. Rejected never."""
    rows = _rows(f"""SELECT * FROM teaching_notes WHERE topic=? AND stage IN (?, 'any') AND status != 'rejected'
                     ORDER BY CASE status WHEN 'reviewed' THEN 0 ELSE 1 END, {_STAGE_ORDER}, note_id DESC LIMIT 1""",
                 (topic, stage, stage))
    if not rows:
        return None
    with transaction() as conn:
        conn.execute("UPDATE teaching_notes SET uses = uses + 1 WHERE note_id=?", (rows[0]["note_id"],))
    n = rows[0]
    n["sources"] = json.loads(n["sources"])
    n["uses"] += 1
    return n


def save_draft_note(ward: str, topic: str, display_name: str, stage: str, note: str, sources: List[str], model: str) -> Dict:
    with transaction() as conn:
        conn.execute(
            """INSERT INTO teaching_notes (ward_type, topic, display_name, stage, note, sources, status, origin, model, uses)
               VALUES (?, ?, ?, ?, ?, ?, 'draft', 'claude', ?, 1)
               ON CONFLICT(topic, stage, origin) DO UPDATE SET note=excluded.note, sources=excluded.sources,
                   display_name=excluded.display_name, model=excluded.model, status='draft', uses=uses + 1""",
            (ward if ward in ("CASUALTY", "POST_OP") else "ANY", topic, display_name, stage, note, json.dumps(sources), model))
        row = dict(conn.execute("SELECT * FROM teaching_notes WHERE topic=? AND stage=? AND origin='claude'",
                                (topic, stage)).fetchone())
    bump_version()
    row["sources"] = json.loads(row["sources"])
    return row


def list_notes() -> List[Dict]:
    rows = _rows("""SELECT * FROM teaching_notes ORDER BY CASE status WHEN 'draft' THEN 0 WHEN 'reviewed' THEN 1 ELSE 2 END,
                    uses DESC, topic, stage""")
    for r in rows:
        r["sources"] = json.loads(r["sources"])
    return rows


def review_note(note_id: int, status: str, reviewer: str) -> Optional[Dict]:
    with transaction() as conn:
        cur = conn.execute("""UPDATE teaching_notes SET status=?, reviewed_by=?, reviewed_at=CURRENT_TIMESTAMP
                              WHERE note_id=? AND origin='claude'""", (status, reviewer, note_id))
        if not cur.rowcount:
            return None
    bump_version()
    r = _rows("SELECT * FROM teaching_notes WHERE note_id=?", (note_id,))[0]
    r["sources"] = json.loads(r["sources"])
    return r

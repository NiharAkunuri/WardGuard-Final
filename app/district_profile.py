"""District risk profile: extra bedside checks chosen from the district's NFHS-5 figures.

A hospital sets its district once (for example East Godavari). WardGuard looks the district up in the NFHS-5
(2019-21) fact-sheet figures shipped with the app (app/data/nfhs5.json, real survey values, never generated),
compares them with India's, and adds checks to the round for the casualty and post-op wards:

  glucose      bedside finger-prick sugar. Post-op: first 4 to 6 hours after surgery, then before meals.
               Target 140 to 180 mg/dl. Above 180 alerts the senior resident; 300 or more, or below 70, is RED.
  hypertension severe BP (180/110 or more) alerts the senior resident. Low BP is already in NEWS2.
  haemoglobin  post-op Hb. Below 8 g/dl alerts the senior resident; below 7 is RED.

Which checks apply can be chosen by Claude (it sees only the district's figures, never a patient) or by the
fixed rule below, which is also the fallback when Claude is off. Claude can only pick from this list, and the
thresholds are fixed here, so the alerts are always deterministic.
"""
from __future__ import annotations

import json
import os
import re
import threading
from typing import Dict, List, Optional, Tuple

_DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "nfhs5.json")
_data: Optional[Dict] = None


def data() -> Dict:
    global _data
    if _data is None:
        with open(_DATA_PATH, encoding="utf-8") as fh:
            _data = json.load(fh)
    return _data


# ------------------------------------------------------------------ checks WardGuard knows how to run

GLUCOSE_TARGET = (140, 180)   # mg/dl, inpatient and post-op target (ADA Standards of Care, hospital care)
GLUCOSE_RED_HIGH = 300
GLUCOSE_HYPO = 70
SEVERE_SBP, SEVERE_DBP = 180, 110
HB_ALERT, HB_RED = 8.0, 7.0

CHECKS: Dict[str, Dict] = {
    "glucose": {
        "name": "Bedside blood sugar",
        "field": "glucose_mg_dl",
        "wards": ["CASUALTY", "POST_OP"],
        "driver": ("sugar_w", "sugar_m"),
        "how": {"POST_OP": "Finger-prick sugar 4 to 6 hours after surgery, then before meals. Target 140 to 180 mg/dl.",
                "CASUALTY": "Finger-prick sugar on arrival. Target 140 to 180 mg/dl."},
        "alert": "Above 180 mg/dl alerts the senior resident. 300 or more, or below 70, is RED.",
    },
    "hypertension": {
        "name": "Severe blood pressure",
        "field": None,  # uses the BP already taken for NEWS2
        "wards": ["CASUALTY", "POST_OP"],
        "driver": ("bp_w", "bp_m"),
        "how": {"POST_OP": "BP every round. Check whether the patient is on BP tablets and they were restarted.",
                "CASUALTY": "BP on arrival. Ask about BP tablets missed."},
        "alert": "180/110 or more alerts the senior resident.",
    },
    "haemoglobin": {
        "name": "Post-op haemoglobin",
        "field": "hb_g_dl",
        "wards": ["POST_OP"],
        "driver": ("anaemia_w",),
        "how": {"POST_OP": "Haemoglobin on the first post-op day and after any big drain output."},
        "alert": "Below 8 g/dl alerts the senior resident. Below 7 is RED.",
    },
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", (s or "").lower())


def find_district(name: str, state: Optional[str] = None) -> Optional[Dict]:
    """A district's NFHS-5 row, or the state's row (marked level='state') when the district sheet is not in the
    data. Matching ignores case, spaces and punctuation."""
    d = data()
    want = _norm(name)
    rows = [r for r in d["districts"] if _norm(r["district"]) == want and (not state or _norm(r["state"]) == _norm(state))]
    if rows:
        return {**rows[0], "level": "district"}
    for st, vals in d["states"].items():
        if _norm(st) == want or (state and _norm(st) == _norm(state)):
            return {"state": st, "district": None, **vals, "level": "state"}
    return None


def search(q: str, limit: int = 20) -> List[Dict]:
    want = _norm(q)
    return [{"district": r["district"], "state": r["state"]} for r in data()["districts"]
            if want in _norm(r["district"])][:limit]


def comparison(row: Dict) -> Dict[str, Dict]:
    """Each figure against India's, for the screen and for Claude."""
    nat = data()["national"]
    out = {}
    for k, label in data()["fields"].items():
        v = row.get(k)
        if v is None:
            continue
        out[k] = {"label": label, "value": v, "india": nat.get(k),
                  "ratio": round(v / nat[k], 2) if nat.get(k) else None}
    return out


def rule_selection(row: Dict) -> List[Dict]:
    """The fixed rule: a check applies when any of its driving figures is above India's."""
    nat = data()["national"]
    chosen = []
    for cid, c in CHECKS.items():
        over = [(k, row[k], nat[k]) for k in c["driver"] if row.get(k) is not None and nat.get(k) and row[k] > nat[k]]
        if over:
            why = "; ".join(f"{data()['fields'][k].split(' (')[0]} {v:g}% against {n:g}% for India" for k, v, n in over)
            chosen.append({"check": cid, "wards": list(c["wards"]), "why": why})
    return chosen


# ------------------------------------------------------------------ the active profile (one per hospital)

_lock = threading.Lock()
_active: Optional[Dict] = None


def set_active(profile: Optional[Dict]) -> None:
    global _active
    with _lock:
        _active = profile


def active() -> Optional[Dict]:
    with _lock:
        return _active


def build(row: Dict, selection: List[Dict], chosen_by: str, model: Optional[str] = None) -> Dict:
    checks = []
    for s in selection:
        c = CHECKS.get(s["check"])
        if not c:
            continue
        wards = [w for w in s.get("wards") or c["wards"] if w in c["wards"]]
        if wards:
            checks.append({"check": s["check"], "name": c["name"], "wards": wards, "why": s.get("why", ""),
                           "how": {w: c["how"][w] for w in wards}, "alert": c["alert"]})
    return {"district": row.get("district"), "state": row.get("state"), "level": row.get("level", "district"),
            "figures": comparison(row), "checks": checks, "chosen_by": chosen_by, "model": model,
            "source": data()["source"]}


def checks_for(scenario: str) -> List[str]:
    p = active()
    return [c["check"] for c in (p or {}).get("checks", []) if scenario in c["wards"]]


def required_fields(scenario: str) -> List[str]:
    return [CHECKS[c]["field"] for c in checks_for(scenario) if CHECKS[c]["field"]]


def evaluate(f: Dict, scenario: str) -> List[Tuple[str, str]]:
    """(severity, reason) for each district check this round breaks. Severity is AMBER or RED."""
    out: List[Tuple[str, str]] = []
    checks = checks_for(scenario)
    g = f.get("glucose_mg_dl")
    if "glucose" in checks and g is not None:
        lo, hi = GLUCOSE_TARGET
        if g < GLUCOSE_HYPO:
            out.append(("RED", f"Hypoglycaemia: blood sugar {g} mg/dl (< {GLUCOSE_HYPO})"))
        elif g >= GLUCOSE_RED_HIGH:
            out.append(("RED", f"Very high blood sugar {g} mg/dl (≥ {GLUCOSE_RED_HIGH})"))
        elif g > hi:
            out.append(("AMBER", f"High blood sugar {g} mg/dl (target {lo}–{hi})"))
    sbp, dbp = f.get("systolic_bp"), f.get("diastolic_bp")
    if "hypertension" in checks and ((sbp or 0) >= SEVERE_SBP or (dbp or 0) >= SEVERE_DBP):
        out.append(("AMBER", f"Severe hypertension: BP {sbp}" + (f"/{dbp}" if dbp is not None else "")))
    hb = f.get("hb_g_dl")
    if "haemoglobin" in checks and hb is not None and hb < HB_ALERT:
        out.append(("RED" if hb < HB_RED else "AMBER", f"Low haemoglobin {hb:g} g/dl (< {HB_RED if hb < HB_RED else HB_ALERT:g})"))
    return out


def labs_for(reasons: List[str]) -> List[str]:
    labs: List[str] = []
    for reason in reasons:
        if "blood sugar" in reason.lower() or "hypoglycaemia" in reason.lower():
            labs += ["Repeat finger-prick sugar in 1 hour", "Serum ketones if sugar > 250", "HbA1c"]
        elif "hypertension" in reason.lower():
            labs += ["Repeat BP in 15 minutes", "ECG", "Creatinine / urea"]
        elif "haemoglobin" in reason.lower():
            labs += ["Repeat Hb", "Group and cross-match"]
    return labs

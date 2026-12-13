"""Claude in the loop: optional helper for what the rules can't do. Off unless a key is set.

What Claude may do here
  * extract()        read values the regex parser missed, and corrections ("scratch the temperature").
                     Suggestions only: every value must quote the words it came from, rules win on any
                     conflict, the same range checks apply, and nothing is saved until the doctor confirms.
  * explain()        put the rule outputs for a bed into plain words ("why is P-22 red?"). It explains, it
                     never decides: scores and the RED / AMBER / GREEN decision come from clinical_engine.
  * teaching_note()  draft a "watch for" note for an operation or condition with no note in the library.

Privacy gate
  Nothing reaches Claude except through _send(). Each caller builds its payload from an allowlist of
  de-identified fields (ward type, age band, sex, operation, post-op day, vital signs, scores, flags). Free
  text is scrubbed of bed IDs, patient names, titles, long ID-like numbers and dates, and _send() refuses to
  send a payload that still contains any of them. Every request is recorded with exactly what was sent, so
  the screen can show "Sent to Claude".
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import deque
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from . import clinical_engine as engine

log = logging.getLogger("wardguard.llm")

DEFAULT_MODEL = "claude-haiku-5-5"
MODELS = {  # offered in Settings; the default is the user's choice (Haiku)
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-opus-5-5": "Claude Opus 5.5",
}
KEY_NOT_SET = {"status": "key_not_set", "message": "Claude key not set. Add one in Settings to turn on Claude helpers."}

_lock = threading.Lock()
_runtime_key: Optional[str] = None
_runtime_model: Optional[str] = None
_client = None
_client_key: Optional[str] = None
SENT_LOG: "deque[Dict]" = deque(maxlen=50)
_seq = 0


# ------------------------------------------------------------------ key and model

def _real(value: Optional[str]) -> Optional[str]:
    """Ignore unset values and the placeholders in .env.example. Stray quotes from a copy-paste are dropped."""
    v = (value or "").strip().strip("'\"").strip()
    if not v or v.lower().startswith("your_") or "placeholder" in v.lower():
        return None
    return v


def set_runtime_key(key: Optional[str]) -> None:
    global _runtime_key
    with _lock:
        _runtime_key = _real(key)


def api_key() -> Optional[str]:
    return _runtime_key or _real(os.environ.get("ANTHROPIC_API_KEY"))


def key_source() -> Optional[str]:
    return "settings" if _runtime_key else "env" if _real(os.environ.get("ANTHROPIC_API_KEY")) else None


def check_key(key: str) -> Dict:
    """Ask Anthropic whether a key works before keeping it. Listing models is free and sends no patient data.
    {"ok": True} | {"ok": False, "rejected": True, "message": ...} | {"ok": False, "rejected": False, ...}"""
    import anthropic

    try:
        anthropic.Anthropic(api_key=_real(key), timeout=15.0, max_retries=1).models.list(limit=1)
        return {"ok": True}
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
        return {"ok": False, "rejected": True, "message": "Anthropic rejected this key. Check it is a Console API key "
                "(it starts with sk-ant-api) and that it has not been revoked. " + (getattr(exc, "message", "") or "")}
    except Exception as exc:  # network trouble: keep the key, the rules carry on if calls fail later
        return {"ok": False, "rejected": False,
                "message": f"Could not reach Anthropic to check the key ({exc.__class__.__name__}). It was saved anyway."}


def set_model(model: Optional[str]) -> None:
    global _runtime_model
    if model is not None and model not in MODELS:
        raise ValueError(f"unknown model {model}")
    _runtime_model = model


def model() -> str:
    return _runtime_model or os.environ.get("CLAUDE_MODEL") or DEFAULT_MODEL


def enabled() -> bool:
    return api_key() is not None


def status() -> Dict:
    m = model()
    return {"claude_configured": enabled(), "claude_key_source": key_source(), "claude_model": m,
            "claude_model_name": MODELS.get(m, m), "claude_models": MODELS}


def _get_client():
    global _client, _client_key
    import anthropic  # imported lazily: the app starts and runs without it being used

    key = api_key()
    with _lock:
        if _client is None or _client_key != key:
            # A ward round can't wait long: short timeout, one retry, then the rules carry on alone.
            _client = anthropic.Anthropic(api_key=key, timeout=25.0, max_retries=1)
            _client_key = key
        return _client


# ------------------------------------------------------------------ privacy gate

_BED_ID = re.compile(r"\b(?:bed\s*(?:number\s*|no\.?\s*)?)?[cp]\s*[-.]?\s*\d{1,3}\b", re.I)
_TITLE = re.compile(r"\b(?:mr|mrs|ms|miss|dr|shri|sri|smt|kumari|uncle|aunty|auntie)\.?\s+[a-z]+\b", re.I)
_LONG_NUMBER = re.compile(r"\b\d{5,}\b")  # phone, UHID, IP numbers. Clinical values have at most 4 digits.
_DATE = re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")


class PrivacyBlocked(Exception):
    """A payload still looked identifying after scrubbing, so it was not sent."""


def _name_tokens(names: Iterable[str]) -> List[str]:
    toks = set()
    for n in names:
        for t in re.split(r"\s+", n or ""):
            t = t.strip(".,").lower()
            if len(t) >= 3:
                toks.add(t)
    return sorted(toks, key=len, reverse=True)


def scrub(text: str, names: Iterable[str] = ()) -> str:
    """Remove bed IDs, patient names, titles, ID-like numbers and dates from free text."""
    t = _BED_ID.sub(" ", text)
    t = _TITLE.sub(" the patient ", t)
    for tok in _name_tokens(names):
        t = re.sub(rf"\b{re.escape(tok)}\b", " the patient ", t, flags=re.I)
    t = _DATE.sub(" ", t)
    t = _LONG_NUMBER.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip(" ,.")


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def check_clean(payload: Dict, names: Iterable[str] = ()) -> None:
    """Last line of defence: refuse to send anything that still looks identifying."""
    toks = _name_tokens(names)
    for s in _strings(payload):
        if _BED_ID.search(s) and re.search(r"\b[cp]\s*[-.]?\s*\d", s, re.I):
            raise PrivacyBlocked("a bed ID")
        if _LONG_NUMBER.search(s) or _DATE.search(s):
            raise PrivacyBlocked("an ID number or a date")
        for tok in toks:
            if re.search(rf"\b{re.escape(tok)}\b", s, re.I):
                raise PrivacyBlocked("a patient name")


def age_band(age: Optional[int]) -> Optional[str]:
    if age is None:
        return None
    lo = (int(age) // 10) * 10
    return f"{lo}-{lo + 9}"


# ------------------------------------------------------------------ the one way out

def _record(entry: Dict) -> Dict:
    global _seq
    with _lock:
        _seq += 1
        entry = {"id": _seq, "at": time.strftime("%H:%M:%S"), **entry}
        SENT_LOG.appendleft(entry)
    return entry


def _send(purpose: str, system: str, payload: Dict, output_format, *, names: Iterable[str] = (),
          effort: str = "low", max_tokens: int = 4000) -> Tuple[Optional[Any], Dict]:
    """Send one de-identified request. Returns (parsed output or None, record of what was sent)."""
    rec = {"purpose": purpose, "model": model(), "model_name": MODELS.get(model(), model()), "sent": payload}
    if not enabled():
        return None, {**rec, "ok": False, "error": "key not set"}
    try:
        check_clean(payload, names)
    except PrivacyBlocked as exc:
        rec = _record({**rec, "sent": {"blocked": True}, "ok": False, "error": f"Not sent: it still contained {exc}."})
        return None, rec
    started = time.monotonic()
    try:
        resp = _get_client().messages.parse(
            model=model(),
            max_tokens=max_tokens,
            system=system,
            output_config={"effort": effort},
            messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            output_format=output_format,
        )
    except Exception as exc:  # network, auth, rate limit: the rules carry on alone
        msg = getattr(exc, "message", None) or exc.__class__.__name__
        log.warning("Claude %s failed: %s", purpose, msg)
        return None, _record({**rec, "ok": False, "error": f"Claude unavailable: {msg}",
                              "ms": int((time.monotonic() - started) * 1000)})
    ms = int((time.monotonic() - started) * 1000)
    usage = getattr(resp, "usage", None)
    rec.update(ms=ms, input_tokens=getattr(usage, "input_tokens", None), output_tokens=getattr(usage, "output_tokens", None))
    if resp.stop_reason == "refusal":
        return None, _record({**rec, "ok": False, "error": "Claude declined this request."})
    if resp.stop_reason == "max_tokens" or resp.parsed_output is None:
        return None, _record({**rec, "ok": False, "error": "Claude's answer was incomplete."})
    return resp.parsed_output, _record({**rec, "ok": True})


def public(rec: Optional[Dict]) -> Optional[Dict]:
    """What the screen shows under an AI answer."""
    if not rec:
        return None
    keys = ("id", "at", "purpose", "model", "model_name", "sent", "ok", "error", "ms", "input_tokens", "output_tokens")
    return {k: rec[k] for k in keys if k in rec}


# ------------------------------------------------------------------ 1. extraction and corrections

NUMERIC_FIELDS = {  # field -> int or float
    "respiration_rate": int, "spo2_percent": int, "systolic_bp": int, "diastolic_bp": int, "pulse_rate": int,
    "gcs_score": int, "urine_output_6h_ml": int, "drain_output_ml": int, "ng_output_ml": int, "calf_diff_cm": float,
}
BOOL_FIELDS = ["on_supplemental_o2", "dvt_signs", "wells_deep_vein_tenderness", "wells_entire_leg_swollen",
               "wells_pitting_oedema", "wells_collateral_veins", "wells_active_cancer", "wells_paralysis_or_cast",
               "wells_bedridden", "wells_previous_dvt", "wells_alternative_dx"]
ENUM_FIELDS = {
    "consciousness_acvpu": ["A", "C", "V", "P", "U"],
    "skin_status": ["WARM_DRY", "COLD_CLAMMY", "FEBRILE", "PALE"],
    "hydration_status": ["EUVOLEMIC", "DEHYDRATED", "OVERHYDRATED"],
    "abdomen_flag": sorted(["guarding", "rigidity", "distension", "free_fluid", "rebound_tenderness"]),
}
FieldName = Literal[
    "respiration_rate", "spo2_percent", "systolic_bp", "diastolic_bp", "pulse_rate", "gcs_score",
    "urine_output_6h_ml", "drain_output_ml", "ng_output_ml", "calf_diff_cm", "temperature_f", "temperature_c",
    "on_supplemental_o2", "dvt_signs", "wells_deep_vein_tenderness", "wells_entire_leg_swollen",
    "wells_pitting_oedema", "wells_collateral_veins", "wells_active_cancer", "wells_paralysis_or_cast",
    "wells_bedridden", "wells_previous_dvt", "wells_alternative_dx",
    "consciousness_acvpu", "skin_status", "hydration_status", "abdomen_flag",
]


class Reading(BaseModel):
    field: FieldName
    action: Literal["set", "clear"]
    value: str = Field(description="Digits for numbers, 'true'/'false' for yes-no fields, the code for coded "
                                   "fields, the flag name for abdomen_flag. Empty for clear.")
    evidence: str = Field(description="The exact words from the sentence this reading comes from, copied verbatim.")


class Extraction(BaseModel):
    readings: List[Reading]


EXTRACT_SYSTEM = """You read one sentence a doctor spoke at a hospital bedside and pull out clinical readings.
The rules engine already tried and missed some or all of it. You suggest values; the doctor confirms them later.

Input JSON: "sentence" (what was said, already in English), "ward" (CASUALTY or POST_OP), "already_recorded"
(fields recorded earlier in this round).

Rules:
- Only report a reading the sentence actually states. Never guess, never infer from other readings, never fill
  in a normal value. If nothing is stated, return an empty list.
- "evidence" must be copied word for word from the sentence (the shortest span that states the reading).
- Numbers as digits. "ninety-ish over sixty" is systolic 90 and diastolic 60. Approximate words are fine.
- Temperature: use temperature_f when the doctor gave Fahrenheit or a number above 50, otherwise temperature_c.
- Oxygen: on_supplemental_o2 true for any oxygen delivery (litres, mask, prongs), false for room air.
- consciousness_acvpu: A alert, C new confusion, V responds to voice, P responds to pain, U unresponsive.
- urine_output_6h_ml is urine in the last 6 hours, in ml.
- Corrections: "scratch the temperature", "remove the drain value", "ignore what I said about the pulse" are
  action "clear" for that field, with empty value. "pulse was 108 not 118" is action "set" with value 108.
- Never output anything except the readings."""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", engine.normalise(s)).strip(" ,.;:")


def _coerce(r: Reading) -> Tuple[Optional[str], Any, Optional[str]]:
    """(field in ClinicalFields terms, value, reason dropped)."""
    v = (r.value or "").strip()
    if r.action == "clear":
        if r.field in ("temperature_f", "temperature_c"):
            return "temperature_c", None, None
        return r.field, None, None
    if r.field in NUMERIC_FIELDS:
        m = re.fullmatch(r"\d{1,4}(?:\.\d+)?", v)
        if not m:
            return None, None, f"{r.field}: '{v}' is not a number"
        return r.field, NUMERIC_FIELDS[r.field](float(v)) if NUMERIC_FIELDS[r.field] is float else int(round(float(v))), None
    if r.field in ("temperature_f", "temperature_c"):
        if not re.fullmatch(r"\d{1,3}(?:\.\d+)?", v):
            return None, None, f"temperature: '{v}' is not a number"
        x = float(v)
        unit = "F" if r.field == "temperature_f" else "C"
        return "temperature", (round((x - 32) * 5 / 9, 2) if unit == "F" else x, unit), None
    if r.field in BOOL_FIELDS:
        if v.lower() not in ("true", "false"):
            return None, None, f"{r.field}: '{v}' is not yes or no"
        return r.field, v.lower() == "true", None
    if r.field in ENUM_FIELDS:
        code = v.upper() if r.field != "abdomen_flag" else v.lower()
        if code not in ENUM_FIELDS[r.field]:
            return None, None, f"{r.field}: '{v}' is not a known value"
        return r.field, code, None
    return None, None, f"{r.field}: not a field"


def _evidence_ok(r: Reading, sentence_norm: str) -> Optional[str]:
    """None if the evidence is really in the sentence and (for numbers) really says that number."""
    ev = _norm(r.evidence or "")
    if not ev or ev not in sentence_norm:
        return f"{r.field}: the quoted words are not in what was said"
    if r.action == "set" and (r.field in NUMERIC_FIELDS or r.field.startswith("temperature")):
        nums = re.findall(r"\d+(?:\.\d+)?", ev)
        want = float(r.value)
        if not any(abs(float(n) - want) < 1e-9 for n in nums):
            return f"{r.field}: {r.value} is not in the quoted words"
    return None


def extract(sentence: str, ward: str, already: Dict, names: Iterable[str] = ()) -> Dict:
    """Readings Claude found, checked against the sentence. Returns
    {"fields": {...}, "clear": [...], "negated_abdomen": [...], "dropped": [...], "ai": record}."""
    clean = scrub(sentence, names)
    payload = {"sentence": clean, "ward": ward,
               "already_recorded": sorted(k for k, v in already.items() if v not in (None, [], ""))}
    out, rec = _send("Read values the rules missed", EXTRACT_SYSTEM, payload, Extraction, names=names, effort="low")
    result = {"fields": {}, "clear": [], "negated_abdomen": [], "dropped": [], "ai": public(rec)}
    if out is None:
        return result
    sentence_norm = _norm(clean)
    flags: List[str] = []
    for r in out.readings:
        bad = _evidence_ok(r, sentence_norm)
        field, value, why = (None, None, bad) if bad else _coerce(r)
        if why or not field:
            result["dropped"].append(why or f"{r.field}: not usable")
            continue
        if r.action == "clear":
            if field == "abdomen_flag":
                result["negated_abdomen"].append((r.value or "").lower())
            else:
                result["clear"].append(field)
            continue
        if field == "temperature":
            result["fields"]["temperature_c"], result["fields"]["temperature_unit"] = value
        elif field == "abdomen_flag":
            flags.append(value)
        else:
            result["fields"][field] = value
    if flags:
        result["fields"]["abdomen_flags"] = sorted(set(flags))
    return result


# Numbers the rules did not account for: if a turn has one, Claude gets a look at it.
_UNIT_AFTER = re.compile(r"^\s*(?:hours?|hrs?|h|litres?|liters?|l|lpm|days?|weeks?|months?|years?|yrs?|kg|mins?|minutes?"
                         r"|times|am|pm|o'?clock|pack|units?)\b")


def unexplained_numbers(text: str, evidence: Dict[str, str]) -> List[str]:
    t = _BED_ID.sub(" ", engine.normalise(text))
    covered = set()
    for ev in evidence.values():
        covered.update(re.findall(r"\d+(?:\.\d+)?", engine.normalise(str(ev))))
    left = []
    for m in re.finditer(r"\d+(?:\.\d+)?", t):
        if m.group(0) in covered or _UNIT_AFTER.match(t[m.end():]):
            continue
        left.append(m.group(0))
    return left


# ------------------------------------------------------------------ 2. explain a result

class Explanation(BaseModel):
    spoken: str = Field(description="Two or three short sentences to say aloud.")
    on_screen: List[str] = Field(description="One short bullet per reason, for the screen.")


EXPLAIN_SYSTEM = """You explain an early-warning result to a junior doctor on a ward round, in plain words.
The input JSON holds the scores and flags already computed by validated rules (NEWS2, qSOFA, Wells DVT, AKI and
post-op checks) and the final risk level. Explain why the bed has that risk level, naming the readings that drove
it and what each one means. Do not change, recompute or question any score or the risk level. Do not give drug
names or doses; for treatment say "follow your hospital's protocol". No citations. Spoken text: two or three short
sentences, no lists, no abbreviations a listener would not know."""


def deidentified_context(bed: Dict) -> Dict:
    h = bed.get("history") or {}
    if isinstance(h, str):
        h = json.loads(h)
    ctx = {"ward": bed.get("ward_type"), "age_band": age_band(bed.get("age")), "sex": bed.get("sex")}
    if bed.get("ward_type") == "POST_OP" and h.get("procedure"):
        ctx["operation"] = h["procedure"]
        pod = engine._days_since(h.get("surgery_date"))
        if pod is not None:
            ctx["post_op_day"] = pod
    else:
        ctx["condition"] = bed.get("admitting_diagnosis")
    return ctx


def assessment_payload(a: Dict, fields: Dict) -> Dict:
    keep = ("news2", "news2_breakdown", "qsofa", "sepsis_alert", "wells_dvt_risk", "wells_score", "wells_breakdown",
            "aki_flag", "acute_abdomen", "postop_flags", "risk", "reasons")
    out = {k: a.get(k) for k in keep if a.get(k) not in (None, [], {}, "")}
    vitals = {k: v for k, v in fields.items() if k in NUMERIC_FIELDS or k in (
        "on_supplemental_o2", "consciousness_acvpu", "skin_status", "abdomen_flags")}
    if fields.get("temperature_c") is not None:
        vitals["temperature_f"] = engine.to_fahrenheit(fields["temperature_c"])
    out["readings"] = vitals
    return out


def rules_explanation(bed_label: str, a: Dict) -> str:
    """Used when Claude is off or fails: the rule reasons, read out as they are."""
    reasons = a.get("reasons") or []
    if not reasons:
        return f"{bed_label} is {a.get('risk', 'GREEN')}. No rule was triggered."
    return f"{bed_label} is {a.get('risk')} because: " + "; ".join(reasons) + "."


def explain(bed: Dict, a: Dict, fields: Dict, names: Iterable[str] = ()) -> Tuple[Optional[Explanation], Dict]:
    payload = {"patient": deidentified_context(bed), "result": assessment_payload(a, fields)}
    if payload["patient"].get("condition"):
        payload["patient"]["condition"] = scrub(payload["patient"]["condition"], names)
    out, rec = _send("Explain a result", EXPLAIN_SYSTEM, payload, Explanation, names=names, effort="low")
    return out, public(rec)


# ------------------------------------------------------------------ 3. teaching notes

class TeachingNote(BaseModel):
    topic: str = Field(description="Standard snake_case name of the operation or condition, e.g. 'thyroidectomy', "
                                   "'pancreatectomy', 'community_acquired_pneumonia'.")
    display_name: str
    ward: Literal["POST_OP", "CASUALTY"]
    note: str = Field(description="What to watch for, 2 to 4 sentences, to be read aloud. No citations, no doses.")
    sources: List[str] = Field(description="Guidelines or papers the note rests on, shown on screen only.")


TEACH_SYSTEM = """You write short "watch for" teaching notes for junior doctors on Indian hospital wards.
Input JSON: "asked_about" (an operation or condition), "ward" (POST_OP or CASUALTY or unknown), "stage" (post-op day
band such as "day 2-3", or "any").
Write what a junior doctor should check and which complications to catch early at that stage, in 2 to 4 short
sentences that will be read aloud. Plain words; spell out abbreviations a listener might not know.
Never put citations, guideline names with years, or references in the note: list them only in "sources".
Never give drug names with doses; say "follow your hospital's protocol" for treatment.
"topic" is the standard snake_case name (use the procedure, not an eponym: Whipple's -> pancreatectomy)."""

_DOSE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|gm|units?|iu|meq|mmol|ml/kg|mg/kg)\b", re.I)
_CITATION = re.compile(r"\s*\((?:[^()]*\b(?:19|20)\d{2}\b[^()]*)\)")


def clean_note(note: str) -> Optional[str]:
    """Citations out of the spoken text; a note with a drug dose is refused."""
    if _DOSE.search(note):
        return None
    return re.sub(r"\s+", " ", _CITATION.sub("", note)).strip()


def teaching_note(asked_about: str, ward: Optional[str], stage: str, names: Iterable[str] = ()) -> Tuple[Optional[TeachingNote], Dict]:
    payload = {"asked_about": scrub(asked_about, names), "ward": ward or "unknown", "stage": stage}
    out, rec = _send("Draft a teaching note", TEACH_SYSTEM, payload, TeachingNote, names=names, effort="medium")
    if out is not None:
        cleaned = clean_note(out.note)
        if cleaned is None:
            rec["ok"], rec["error"] = False, "Claude's note contained a drug dose, so it was not used."
            return None, public(rec)
        out.note = cleaned
        out.topic = re.sub(r"[^a-z0-9_]+", "_", out.topic.lower()).strip("_") or "unknown"
    return out, public(rec)


# ------------------------------------------------------------------ district profile (NFHS-5)
# Claude sees only a district's published survey figures and the list of checks WardGuard can run. No patient data.

class DistrictCheck(BaseModel):
    check: Literal["glucose", "hypertension", "haemoglobin"]
    wards: List[Literal["CASUALTY", "POST_OP"]]
    why: str = Field(description="One sentence naming the district figure and India's figure that justify the check.")


class DistrictChecks(BaseModel):
    checks: List[DistrictCheck]


DISTRICT_SYSTEM = """You help an Indian hospital tune its bedside ward rounds to the health of the district it serves.
Input JSON: "district", "state", "level" ("district", or "state" when only state figures exist), "figures" (NFHS-5
2019-21 survey percentages for the population, each with India's value), and "available_checks" (the only checks
the app can run, with the wards each can run on and what triggers an alert).
Choose which available checks to add, and on which wards (CASUALTY, POST_OP), for patients from this population.
Add a check only when the district's figures give a real reason: a burden clearly above India's, or high enough in
absolute terms to matter for surgical or emergency patients (for example undiagnosed diabetes raising the risk of
post-operative hyperglycaemia and wound infection). Use only the figures given; do not add facts or numbers.
Each "why" is one short sentence that quotes the district's figure and India's. Return an empty list if nothing
is warranted. You cannot change the thresholds."""


def district_checks(payload: Dict) -> Tuple[Optional[DistrictChecks], Dict]:
    out, rec = _send("Choose district checks", DISTRICT_SYSTEM, payload, DistrictChecks, effort="low", max_tokens=2000)
    return out, public(rec)

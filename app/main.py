"""WardGuard FastAPI application: REST API, voice proxy, static UI."""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import clinical_engine as engine
from . import database as db
from . import llm_service as llm
from . import voice_service as voice
from .schemas import (RANGES, BedRequest, ClinicalFields, ConfirmRequest, KeyRequest, ModelRequest, NoteLookupRequest,
                      NoteReviewRequest, TTSRequest, TurnRequest, VteHistoryRequest)

log = logging.getLogger("wardguard")
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="WardGuard", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def revalidate_app_files(request, call_next):
    """The page and its scripts are revalidated on every load (a cheap 304 when unchanged), so a phone
    never keeps running an old handsfree.js after an update. The large wake-word files stay cacheable."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path == "/dashboard" or (path.startswith("/static/") and not path.startswith("/static/vendor/")):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response

# In-progress rounds (turns 1-2) live in memory until the doctor says "confirm".
_drafts: Dict[str, Dict] = {}
_drafts_lock = threading.Lock()


# ------------------------------------------------------------------ pages

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/manifest.webmanifest", include_in_schema=False)
def manifest():
    return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js", include_in_schema=False)
def service_worker():
    # served from the root so the service worker can control the whole app (installable PWA)
    return FileResponse(STATIC / "sw.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "dashboard.html")


# ------------------------------------------------------------------ config

@app.get("/api/config/status")
def config_status():
    return {
        "sarvam_configured": voice.api_key() is not None,
        "gemini_configured": voice.real_secret(os.environ.get("GEMINI_API_KEY")) is not None,
        "sarvam_key_source": voice.key_source(),
        "stt_model": voice.stt_model(),
        "tts_model": voice.tts_model(),
        "translate_model": voice.translate_model(),
        # on-device wake word ("Hey WardGuard"): needs the files from scripts/fetch_wakeword.py
        "handsfree_ready": (STATIC / "vendor" / "vosk.js").exists()
        and (STATIC / "vendor" / "vosk-model-small-en-us-0.15.tar.gz").exists(),
        **llm.status(),
    }


@app.post("/api/config/sarvam-key")
def set_sarvam_key(req: KeyRequest):
    voice.set_runtime_key(req.api_key)
    return config_status()


@app.delete("/api/config/sarvam-key")
def clear_sarvam_key():
    voice.set_runtime_key(None)
    return config_status()


@app.post("/api/config/claude-key")
def set_claude_key(req: KeyRequest):
    """Checked with Anthropic first, then kept in server memory only, like the Sarvam key. Never written to
    disk or the database. A key Anthropic rejects is not kept."""
    check = llm.check_key(req.api_key)
    if check.get("rejected"):
        raise HTTPException(400, check["message"])
    llm.set_runtime_key(req.api_key)
    return {**config_status(), "claude_key_check": check}


@app.delete("/api/config/claude-key")
def clear_claude_key():
    llm.set_runtime_key(None)
    return config_status()


@app.post("/api/config/claude-model")
def set_claude_model(req: ModelRequest):
    try:
        llm.set_model(req.model)
    except ValueError:
        raise HTTPException(422, f"Unknown model. Choose one of: {', '.join(llm.MODELS)}")
    return config_status()


@app.get("/api/claude/sent")
def claude_sent(limit: int = 20):
    """Every request made to Claude since the server started, with exactly what was sent."""
    return list(llm.SENT_LOG)[:min(max(limit, 1), 50)]


# ------------------------------------------------------------------ teaching-notes library

@app.get("/api/teaching-notes")
def teaching_notes():
    return db.list_notes()


@app.get("/api/teaching-notes/export")
def teaching_notes_export():
    """The library as JSON, for a clinician to review offline or to copy into another hospital's install."""
    notes = [{k: n[k] for k in ("ward_type", "topic", "display_name", "stage", "note", "sources", "status", "origin",
                                "model", "reviewed_by", "reviewed_at", "uses")} for n in db.list_notes()]
    return JSONResponse({"teaching_notes": notes}, headers={"Content-Disposition": 'attachment; filename="wardguard-teaching-notes.json"'})


@app.post("/api/teaching-notes/{note_id}/review")
def review_teaching_note(note_id: int, req: NoteReviewRequest):
    n = db.review_note(note_id, req.status, req.reviewer)
    if not n:
        raise HTTPException(404, "No Claude draft with that id (built-in notes are already reviewed)")
    return n


@app.post("/api/teaching-notes/lookup")
def teaching_note_lookup(req: NoteLookupRequest):
    """A note for any operation or condition: from the library if it has one, otherwise drafted by Claude."""
    return _teaching_note(req.topic, None, req.ward, req.stage)


def _teaching_note(asked_about: Optional[str], topic: Optional[str], ward: Optional[str], stage: str,
                   names=()) -> Dict:
    """Library lookup order: clinician-reviewed note, then a Claude draft, then ask Claude once and keep the
    answer as a draft for review. Only the operation name and the post-op stage are sent."""
    empty = {"teaching_note": None, "teaching_sources": [], "teaching_status": None, "teaching_origin": None,
             "teaching_note_id": None, "ai": None}
    topic = topic or (db.resolve_topic(asked_about) if asked_about else None)
    n = db.find_note(topic, stage) if topic else None
    ai = None
    if not n and asked_about and llm.enabled():
        drafted, ai = llm.teaching_note(asked_about, ward, stage, names)
        if drafted:
            db.add_alias(asked_about, drafted.topic)
            n = db.find_note(drafted.topic, stage)  # Claude may name a topic the library already has
            if not n:
                n = db.save_draft_note(drafted.ward, drafted.topic, drafted.display_name, stage, drafted.note,
                                       drafted.sources, llm.model())
    if not n:
        return {**empty, "ai": ai}
    return {"teaching_note": n["note"], "teaching_sources": n["sources"], "teaching_status": n["status"],
            "teaching_origin": n["origin"], "teaching_note_id": n["note_id"], "teaching_uses": n["uses"], "ai": ai}


# ------------------------------------------------------------------ beds / board

@app.get("/api/beds")
def beds():
    return db.list_beds()


@app.get("/api/beds/{bed_id}")
def bed_detail(bed_id: str):
    bed = db.get_bed(bed_id)
    if not bed:
        raise HTTPException(404, "Unknown bed")
    entry = db.latest_entry(bed_id)
    return {"bed": bed, "latest_entry": entry, "draft": _public_draft(bed_id),
            "escalations": db.list_escalations(bed_id)[:5]}


@app.put("/api/beds/{bed_id}/vte-history")
def set_vte_history(bed_id: str, req: VteHistoryRequest):
    """Wells history on the patient record (active cancer, previous DVT, paralysis or plaster, bedridden).
    A round in progress is re-scored on confirm, so it picks this up."""
    if not db.get_bed(bed_id):
        raise HTTPException(404, "Unknown bed")
    db.set_vte_history(bed_id, req.items)
    return db.get_bed(bed_id)


@app.get("/api/escalations")
def escalations(bed_id: Optional[str] = None):
    return db.list_escalations(bed_id)


@app.post("/api/escalations/{escalation_id}/ack")
def ack(escalation_id: int):
    if not db.acknowledge(escalation_id):
        raise HTTPException(404, "Escalation not found or already acknowledged")
    return {"status": "acknowledged", "escalation_id": escalation_id}


@app.get("/api/audit")
def audit(limit: int = 50):
    return db.list_audit(min(max(limit, 1), 500))


@app.get("/api/db/version")
def version():
    return {"version": db.get_version()}


@app.get("/api/db/snapshot")
def snapshot(since: Optional[int] = None):
    v = db.get_version()
    if since is not None and since == v:
        return {"version": v, "changed": False}
    return {"version": v, "changed": True, "tables": db.snapshot()}


@app.post("/api/demo/reset")
def demo_reset():
    with _drafts_lock:
        _drafts.clear()
    db.reset_demo()  # the teaching-notes library is kept: it holds no patient data
    voice.set_runtime_key(None)  # back to zero-key mode; a key from .env still applies
    llm.set_runtime_key(None)
    return {"status": "reset", "beds": db.list_beds()}


@app.get("/api/demo/scripts")
def demo_scripts():
    return engine.DEMO_SCRIPTS


# ------------------------------------------------------------------ voice rounds

def _public_draft(bed_id: str) -> Optional[Dict]:
    d = _drafts.get(bed_id)
    if not d:
        return None
    return {k: d[k] for k in ("scenario", "fields", "transcripts", "status")}


def _rejection_talkback(err: ValidationError, merged: Dict, evidence: Optional[Dict] = None) -> (str, List[Dict]):
    errors = []
    for e in err.errors():
        loc = e["loc"][0] if e["loc"] else None
        if loc in RANGES:
            label, lo, hi = RANGES[loc]
            errors.append({"field": loc, "value": merged.get(loc), "rule": f"must be {lo}–{hi}"})
        elif not loc and merged.get("systolic_bp") is not None:
            errors.append({"field": "blood_pressure", "value": f"{merged['systolic_bp']}/{merged.get('diastolic_bp')}",
                           "rule": "systolic must be greater than diastolic"})
        else:
            errors.append({"field": str(loc), "value": merged.get(loc) if loc else None, "rule": e["msg"]})
    first = errors[0]
    spoken_temp = (evidence or {}).get("temperature")
    if first["field"] == "temperature_c" and spoken_temp:
        first["value"] = spoken_temp
        return _temperature_talkback(spoken_temp), errors
    if first["field"] == "blood_pressure":
        s, d = first["value"].split("/")
        msg = (f"I heard blood pressure {s} by {d}. Systolic must be higher than diastolic, so this is not possible. "
               "Please repeat the blood pressure.")
    elif first["field"] in RANGES:
        label, lo, hi = RANGES[first["field"]]
        msg = (f"I heard {label} {first['value']}, which is not physiologically possible. "
               f"Please repeat the {label}.")
    else:
        msg = "One of the values was not valid. Please repeat that turn."
    return msg, errors


def _temperature_talkback(spoken: str) -> str:
    """Guardrail messages for an impossible temperature, in the words the doctor used."""
    value_text, unit = spoken.split()
    value = float(value_text)
    if unit == "F" and "." not in value_text and 950 <= value <= 1112:
        return (f"I heard temperature {value_text}. Did you mean {value / 10:g} Fahrenheit? "
                "Nothing was recorded. Please repeat the temperature.")
    if unit == "F" and 30 <= value <= 44:
        return (f"I heard {value_text} Fahrenheit, which is not possible. If you meant Celsius, say {value_text} C. "
                "Please repeat the temperature.")
    return (f"I heard temperature {value_text} {'Fahrenheit' if unit == 'F' else 'Celsius'}, which is not physiologically possible. "
            "The possible range is 86 to 111 Fahrenheit. Please repeat the temperature.")


def _turn_response(status: str, bed_id: str, talkback: str, **extra) -> Dict:
    return {"status": status, "bed_id": bed_id, "talkback": talkback, **extra}


@app.get("/api/beds/{bed_id}/briefing")
def bed_briefing(bed_id: str):
    """The spoken history WardGuard reads before a round: operation, post-op day, drains, background,
    allergies, last scores, and a 'watch for' teaching note. English only, never machine-translated."""
    if not db.get_bed(bed_id):
        raise HTTPException(404, "Unknown bed")
    return _briefing_response(bed_id)


@app.post("/api/rounds/turn")
def round_turn(req: TurnRequest):
    bed = db.get_bed(req.bed_id)
    if not bed:
        raise HTTPException(404, "Unknown bed")
    text = req.transcript.strip()

    # "Why is P-22 red?": explained from the rule outputs. Nothing is recorded.
    explain_bed = _explain_target(text, req.bed_id)
    if explain_bed:
        return _explain_response(explain_bed)

    # Claude reads what the rules missed. Done before taking the drafts lock, so a slow call never holds up
    # another bed; its values are suggestions that go through the same checks and the doctor's confirm.
    with _drafts_lock:
        held = _drafts.get(req.bed_id)
        already = dict(held["fields"]) if held and held["scenario"] == req.scenario_mode else {}
    ai = _claude_pass(text, bed, req.scenario_mode, already)

    with _drafts_lock:
        draft = _drafts.get(req.bed_id)
        if draft and draft["scenario"] != req.scenario_mode:
            draft = None
        if draft is None:
            draft = {"scenario": req.scenario_mode, "fields": {}, "transcripts": [], "status": "collecting", "assessment": None}

        if engine.is_cancel(text):
            _drafts.pop(req.bed_id, None)
            return _turn_response("cancelled", req.bed_id, f"Draft cleared for Bed {req.bed_id}. Start the round again.")

        if draft["status"] == "awaiting_confirm" and engine.is_affirm(text):
            return _do_confirm(bed, draft, voice_confirmed=True)

        if engine.is_confirm(text):
            if draft["status"] == "awaiting_confirm":
                return _do_confirm(bed, draft, voice_confirmed=True)
            return _turn_response("need_more", req.bed_id, (f"Nothing is waiting to be confirmed for Bed {req.bed_id}. Please say the round again."
                                   if not draft["fields"] else f"Nothing to confirm yet for Bed {req.bed_id}. Please finish the round first."),
                                  missing=engine.missing_fields(req.scenario_mode, draft["fields"]), fields=draft["fields"])

        parsed = engine.parse_transcript(text, req.scenario_mode)
        # "History of bed C-14" / "Brief me" / just "Bed P-22": read out the history, record nothing.
        # Checked before the bed-mismatch rule, so asking about another bed switches to it.
        target = None if (parsed.fields or parsed.negated_abdomen) else engine.briefing_target(text, req.bed_id)
        if target:
            return _briefing_response(target, draft if target == req.bed_id else None)
        if parsed.mentioned_bed and parsed.mentioned_bed != req.bed_id:
            msg = f"You said Bed {parsed.mentioned_bed}, but Bed {req.bed_id} is open. Nothing was recorded. Please select the right bed."
            db.log_rejection(req.bed_id, {"reason": "bed_mismatch", "heard_bed": parsed.mentioned_bed, "transcript": text})
            return _turn_response("rejected", req.bed_id, msg, errors=[{"field": "bed_id", "value": parsed.mentioned_bed, "rule": "must match open bed"}])

        ai_fields = {k: v for k, v in (ai or {}).get("fields", {}).items() if k not in parsed.fields
                     and not (k == "temperature_unit" and "temperature_c" in parsed.fields)}
        ai_clear = [k for k in (ai or {}).get("clear", []) if k not in parsed.fields]
        ai_negated = [f for f in (ai or {}).get("negated_abdomen", []) if f not in parsed.negated_abdomen]
        ai_used = bool(ai_fields or ai_clear or ai_negated)
        ai_info = _ai_info(ai, ai_fields, ai_clear, ai_negated)

        if not parsed.fields and not parsed.negated_abdomen and not ai_used:
            if draft["status"] == "awaiting_confirm":
                return _turn_response("awaiting_confirm", req.bed_id,
                                      f"Still waiting to log Bed {req.bed_id}. Say confirm to save it, say cancel to discard, or say a corrected value.",
                                      fields=draft["fields"], missing=[], assessment=draft["assessment"].to_dict() if draft["assessment"] else None)
            return _turn_response("no_fields", req.bed_id, f"I didn't catch any clinical values for Bed {req.bed_id}. Please repeat.",
                                  fields=draft["fields"], missing=engine.missing_fields(req.scenario_mode, draft["fields"]),
                                  ai=ai_info)

        # Rules win: Claude only fills fields the rules did not read in this turn.
        new = {**{k: v for k, v in ai_fields.items() if k != "abdomen_flags"},
               **{k: v for k, v in parsed.fields.items() if k != "abdomen_flags"}}
        merged = {**draft["fields"], **new}
        for k in ai_clear:
            merged.pop(k, None)
            if k == "temperature_c":
                merged.pop("temperature_unit", None)
        flags = (set(draft["fields"].get("abdomen_flags", [])) | set(parsed.fields.get("abdomen_flags", []))
                 | set(ai_fields.get("abdomen_flags", []))) - set(parsed.negated_abdomen) - set(ai_negated)
        merged["abdomen_flags"] = sorted(flags)
        if ai_used:
            draft.setdefault("ai_fields", set()).update(k for k in ai_fields if k != "temperature_unit")
        try:
            valid = ClinicalFields.model_validate(merged).model_dump()
        except ValidationError as err:
            msg, errors = _rejection_talkback(err, merged, parsed.evidence)
            log_id = db.log_rejection(req.bed_id, {"scenario": req.scenario_mode, "transcript": text, "errors": errors,
                                                   "parsed": parsed.fields})
            return _turn_response("rejected", req.bed_id, msg, errors=errors, parsed=parsed.fields, log_id=log_id,
                                  fields=draft["fields"], ai=ai_info)

        draft["fields"] = {k: v for k, v in valid.items() if v not in (None, [])} | {"abdomen_flags": valid["abdomen_flags"]}
        draft["transcripts"].append(text + (" [Claude-assisted]" if ai_used else ""))
        missing = engine.missing_fields(req.scenario_mode, draft["fields"])
        if missing:
            draft["status"] = "collecting"
            draft["assessment"] = None
            _drafts[req.bed_id] = draft
            return _turn_response("need_more", req.bed_id, _ai_prefix(ai_info) + engine.missing_question(req.bed_id, missing),
                                  parsed=parsed.fields, fields=draft["fields"], missing=missing, ai=ai_info)

        a = engine.assess(draft["fields"], req.scenario_mode, bed)
        draft["assessment"] = a
        _drafts[req.bed_id] = draft
        draft["status"] = "awaiting_confirm"
        return _turn_response("awaiting_confirm", req.bed_id,
                              _ai_prefix(ai_info) + engine.readback(req.bed_id, draft["fields"], a, req.scenario_mode),
                              parsed=parsed.fields, fields=draft["fields"], missing=[], assessment=a.to_dict(), ai=ai_info)


# ------------------------------------------------------------------ Claude helpers for a turn

_CORRECTION = re.compile(r"\b(?:scratch|strike|remove|delete|ignore|undo|wrong|correction|correct that|instead|not\s+\d)", re.I)
_NUMBER_WORD = re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
                          r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|"
                          r"ninety|hundred)\b", re.I)
_CLINICAL_WORD = re.compile(r"\b(?:pulse|heart|bp|pressure|sats?|saturation|spo2|oxygen|resp|breath|temp|fever|febrile|"
                            r"afebrile|urine|drain|ng|aspirate|gcs|alert|confus|drows|guard|rigid|distend|calf|swell|"
                            r"clammy|tachy|brady|hypo|hyper)", re.I)


def _claude_pass(text: str, bed: Dict, scenario: str, already: Dict) -> Optional[Dict]:
    """Ask Claude only when it can add something: the rules read nothing clinical, left a number unexplained,
    or the doctor is correcting a value. Returns None when Claude is off or not needed."""
    if not llm.enabled() or engine.is_cancel(text) or engine.is_confirm(text) or engine.is_affirm(text):
        return None
    parsed = engine.parse_transcript(text, scenario)
    if parsed.mentioned_bed and parsed.mentioned_bed != bed["bed_id"]:
        return None  # values for another bed are refused by the rules; nothing to send
    if not (parsed.fields or parsed.negated_abdomen) and engine.briefing_target(text, bed["bed_id"]):
        return None
    has_value_words = bool(re.search(r"\d", text) or _NUMBER_WORD.search(text) or _CLINICAL_WORD.search(text))
    if not has_value_words:
        return None
    nothing = not parsed.fields and not parsed.negated_abdomen
    leftover = llm.unexplained_numbers(text, parsed.evidence)
    if not (nothing or leftover or _CORRECTION.search(text)):
        return None
    return llm.extract(text, scenario, already, names=[bed.get("patient_name") or ""])


def _ai_info(ai: Optional[Dict], fields: Dict, clear: List[str], negated: List[str]) -> Optional[Dict]:
    if not ai:
        return None
    return {"used": bool(fields or clear or negated), "fields": fields, "cleared": clear, "negated": negated,
            "dropped": ai.get("dropped", []), "request": ai.get("ai")}


_FIELD_WORDS = {"respiration_rate": "respiratory rate", "spo2_percent": "oxygen saturation", "systolic_bp": "blood pressure",
                "diastolic_bp": "blood pressure", "pulse_rate": "pulse", "temperature_c": "temperature",
                "consciousness_acvpu": "consciousness", "gcs_score": "GCS", "urine_output_6h_ml": "urine output",
                "drain_output_ml": "drain output", "ng_output_ml": "NG output", "calf_diff_cm": "calf difference",
                "on_supplemental_o2": "oxygen", "abdomen_flags": "abdomen findings"}


def _ai_prefix(info: Optional[Dict]) -> str:
    """Say out loud which values came from Claude, so the doctor checks those in the read-back."""
    if not info or not info.get("used"):
        return ""
    words = []
    for k in list(info["fields"]) + info["cleared"]:
        w = _FIELD_WORDS.get(k, k.replace("_", " ").replace("wells ", ""))
        if k != "temperature_unit" and w not in words:
            words.append(w)
    if info["negated"] and "abdomen findings" not in words:
        words.append("abdomen findings")
    head = "AI assisted with " + ", ".join(words) + ". " if words else ""
    return head


_EXPLAIN = re.compile(r"\b(?:why|explain|reason)\b.{0,40}\b(?:red|amber|green|risk|score|news|flag|flagged|alert|escalat\w*|sick|worried)\b"
                      r"|\bwhat(?:'s| is) (?:driving|behind) the (?:risk|score)\b", re.I)


def _explain_target(text: str, current_bed: str) -> Optional[str]:
    t = engine.normalise(text)
    if not _EXPLAIN.search(t):
        return None
    m = re.search(engine._ANY_BED, t)
    return f"{m.group(1).upper()}-{int(m.group(2)):02d}" if m else current_bed


def _explain_response(bed_id: str) -> Dict:
    """Why a bed has its colour, from the rule outputs only. Claude words it when on; otherwise the rule
    reasons are read out as they are. Claude never changes a score or the colour."""
    bed = db.get_bed(bed_id)
    if not bed:
        return _turn_response("rejected", bed_id, f"There is no Bed {bed_id} on this ward. Nothing was recorded.",
                              errors=[{"field": "bed_id", "value": bed_id, "rule": "must be a bed on this ward"}])
    d = _drafts.get(bed_id)
    if d and d.get("assessment") is not None:
        fields, a, source = d["fields"], d["assessment"].to_dict(), "the round waiting for confirm"
    else:
        e = db.latest_entry(bed_id)
        if not e:
            return _turn_response("explain", bed_id, f"Bed {bed_id} is {bed['risk_level']} from the admission triage. "
                                  "No round has been recorded yet, so there are no scores to explain.",
                                  risk=bed["risk_level"], explain_points=[], source="admission triage")
        fields = {k: e[k] for k in db.ENTRY_COLUMNS if e.get(k) is not None}
        if isinstance(fields.get("abdomen_flags"), str):
            fields["abdomen_flags"] = json.loads(fields["abdomen_flags"])
        for k in ("on_supplemental_o2", "dvt_signs"):
            if k in fields:
                fields[k] = bool(fields[k])
        a = engine.assess(fields, e["scenario_mode"], bed).to_dict()
        source = "the last saved round"
    label = f"Bed {bed_id}"
    out, rec = (None, None)
    if llm.enabled():
        out, rec = llm.explain(bed, a, fields, names=[bed.get("patient_name") or ""])
    if out:
        return _turn_response("explain", bed_id, f"{label} is {a['risk']}. {out.spoken}", explain_points=out.on_screen,
                              risk=a["risk"], source=source, ai={"used": True, "request": rec})
    return _turn_response("explain", bed_id, llm.rules_explanation(label, a), explain_points=a.get("reasons", []),
                          risk=a["risk"], source=source, ai={"used": False, "request": rec} if rec else None)


def _briefing_response(bed_id: str, draft: Optional[Dict] = None) -> Dict:
    bed = db.get_bed(bed_id)
    if not bed:
        return _turn_response("rejected", bed_id, f"There is no Bed {bed_id} on this ward. Nothing was recorded.",
                              errors=[{"field": "bed_id", "value": bed_id, "rule": "must be a bed on this ward"}])
    b = engine.briefing(bed, db.latest_entry(bed_id))
    talk = b["spoken"]
    if draft and draft.get("status") == "awaiting_confirm":
        talk += " Your round is still waiting: say confirm to save it."
    t = _teaching_note(b["note_asked_about"], b["note_topic"], b["note_ward"], b["note_stage"],
                       names=[bed.get("patient_name") or ""])
    b["teaching_note"], b["teaching_sources"] = t["teaching_note"], t["teaching_sources"]
    ai = t.pop("ai")
    return _turn_response("briefing", bed_id, talk, briefing=b, **t,
                          ai={"used": bool(t["teaching_note"]), "request": ai} if ai else None)


def _do_confirm(bed: Dict, draft: Dict, voice_confirmed: bool) -> Dict:
    scenario = draft["scenario"]
    a = engine.assess(draft["fields"], scenario, bed)  # recompute: never trust a stale score
    ids = db.confirm_round(bed, scenario, " | ".join(draft["transcripts"]), draft["fields"], a, voice_confirmed)
    _drafts.pop(bed["bed_id"], None)
    return _turn_response("confirmed", bed["bed_id"], engine.confirm_message(bed["bed_id"], a, scenario),
                          assessment=a.to_dict(), fields=draft["fields"], scenario=scenario, **ids)


@app.post("/api/rounds/confirm")
def round_confirm(req: ConfirmRequest):
    bed = db.get_bed(req.bed_id)
    if not bed:
        raise HTTPException(404, "Unknown bed")
    with _drafts_lock:
        draft = _drafts.get(req.bed_id)
        if not draft or draft["status"] != "awaiting_confirm":
            return _turn_response("need_more", req.bed_id, f"Nothing to confirm yet for Bed {req.bed_id}.")
        return _do_confirm(bed, draft, voice_confirmed=req.voice_confirmed)


@app.post("/api/rounds/cancel")
def round_cancel(req: BedRequest):
    with _drafts_lock:
        _drafts.pop(req.bed_id, None)
    return {"status": "cancelled", "bed_id": req.bed_id}


@app.get("/api/rounds/{bed_id}/draft")
def round_draft(bed_id: str):
    d = _drafts.get(bed_id)
    if not d:
        return {"draft": None}
    return {"draft": _public_draft(bed_id), "assessment": d["assessment"].to_dict() if d.get("assessment") else None}


# ------------------------------------------------------------------ voice proxy

@app.post("/api/voice/stt")
async def stt(audio: UploadFile = File(...), language: str = Form("en-IN")):
    if not voice.api_key():
        return voice.KEY_NOT_SET
    data = await audio.read()
    if len(data) > 8 * 1024 * 1024:
        return {"status": "error", "message": "Audio too long (over about 4 minutes). Split the round into shorter turns."}
    try:
        return await voice.speech_to_text(data, audio.filename or "turn.wav", audio.content_type or "audio/wav", language)
    except Exception as exc:  # network errors must not break the ward round
        log.warning("Sarvam STT failed: %s: %s", exc.__class__.__name__, exc)
        return {"status": "error", "message": f"Sarvam STT unreachable ({exc.__class__.__name__}). Please try again."}


@app.post("/api/voice/tts")
async def tts(req: TTSRequest):
    if not voice.api_key():
        return voice.KEY_NOT_SET
    try:
        # Talkback is rewritten for the ear (C 14, H I S) and, for other languages, translated
        # with clinical terms kept in English sounds. If translation fails, speak English.
        text, lang = voice.speakable(req.text), req.language
        if req.translate and voice.tts_lang(req.language) != "en-IN":
            tr = await voice.translate_for_speech(req.text, req.language)
            if tr.get("status") == "ok":
                text, lang = tr["translated_text"], tr.get("language", req.language)
            else:
                lang = "en-IN"
        out = await voice.text_to_speech(text, lang)
        out["spoken_text"] = text
        return out
    except Exception as exc:
        log.warning("Sarvam TTS failed: %s: %s", exc.__class__.__name__, exc)
        return {"status": "error", "message": f"Sarvam TTS unreachable ({exc.__class__.__name__}). Please try again."}


@app.post("/api/voice/translate")
async def translate(req: TTSRequest):
    if not voice.api_key():
        return voice.KEY_NOT_SET
    try:
        return await voice.translate(req.text, req.language)
    except Exception as exc:
        log.warning("Sarvam Translate failed: %s: %s", exc.__class__.__name__, exc)
        return {"status": "error", "message": f"Sarvam Translate unreachable ({exc.__class__.__name__}). Please try again."}

"""WardGuard FastAPI application: REST API, voice proxy, static UI."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import clinical_engine as engine
from . import database as db
from . import district_profile as district
from . import llm_service as llm
from . import voice_service as voice
from . import whatsapp_service as wa
from .schemas import (RANGES, WhatsAppConfig, BedRequest, ClinicalFields, ConfirmRequest, DistrictProfileRequest, KeyRequest, ModelRequest, NoteLookupRequest,
                      NoteReviewRequest, TTSRequest, TurnRequest, VteHistoryRequest)

log = logging.getLogger("wardguard")
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    _load_district_profile()
    task = asyncio.create_task(_escalation_watch())
    yield
    task.cancel()


async def _escalation_watch():
    """Every 30 seconds: alerts past their acknowledge time go up to the consultant."""
    while True:
        try:
            made = await asyncio.to_thread(db.escalate_overdue)
            if made:
                log.warning("Auto-escalated to consultant: %s", made)
                for eid in made:  # the consultant hears about it on WhatsApp too
                    _whatsapp_in_background(eid)
        except Exception:  # the watch must never die
            log.exception("escalation watch failed")
        await asyncio.sleep(30)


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

# ------------------------------------------------------------------ district profile (NFHS-5)

def _load_district_profile() -> None:
    raw = db.get_setting("district_profile")
    try:
        district.set_active(json.loads(raw) if raw else None)
    except ValueError:
        district.set_active(None)


@app.get("/api/district-profile")
def get_district_profile():
    return {"profile": district.active()}


@app.get("/api/districts")
def find_districts(q: str = ""):
    return district.search(q) if len(q.strip()) >= 2 else []


@app.post("/api/district-profile")
def set_district_profile(req: DistrictProfileRequest):
    """Look the district up in NFHS-5, choose the extra round checks (Claude if asked and set up, otherwise the
    fixed rule) and turn them on for every new round. Only the district's survey figures go to Claude."""
    row = district.find_district(req.district, req.state)
    if not row:
        raise HTTPException(404, f"No NFHS-5 figures for '{req.district}'. Try the district's name as in the 2019-21 survey.")
    claude = None
    selection, chosen_by, model = district.rule_selection(row), "rule", None
    if req.use_claude and llm.enabled():
        payload = {"district": row.get("district"), "state": row.get("state"), "level": row.get("level"),
                   "figures": district.comparison(row),
                   "available_checks": {k: {"name": c["name"], "wards": c["wards"], "alert": c["alert"]}
                                        for k, c in district.CHECKS.items()}}
        out, claude = llm.district_checks(payload)
        if out is not None:
            selection = [c.model_dump() for c in out.checks]
            chosen_by, model = "claude", llm.model()
    profile = district.build(row, selection, chosen_by, model)
    db.set_setting("district_profile", json.dumps(profile, ensure_ascii=False))
    district.set_active(profile)
    log.info("District profile set: %s, checks %s (chosen by %s)", profile["district"] or profile["state"],
             [c["check"] for c in profile["checks"]], chosen_by)
    return {"profile": profile, "claude": claude}


@app.delete("/api/district-profile")
def clear_district_profile():
    db.set_setting("district_profile", None)
    district.set_active(None)
    return {"profile": None}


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
        **wa.status(),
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


@app.post("/api/config/whatsapp")
def set_whatsapp(req: WhatsAppConfig):
    """On-call numbers and optional Twilio credentials. Kept in server memory only, like the keys."""
    for label, n in (("senior resident", req.senior), ("consultant", req.consultant)):
        if n and not wa.clean_number(n):
            raise HTTPException(422, f"The {label} number is not a phone number. Use the full number, e.g. +91 98765 43210.")
    if req.meta_phone_id and not re.fullmatch(r"\d{6,20}", req.meta_phone_id.strip()):
        raise HTTPException(422, "The WhatsApp phone number ID is the long number from Meta's API Setup page, not the phone number.")
    wa.configure(req.senior, req.consultant, req.twilio_sid, req.twilio_token, req.twilio_from,
                 req.meta_token, req.meta_phone_id, req.meta_template)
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
    return {"bed": bed, "latest_entry": entry, "draft": _public_draft(bed_id), "trends": engine.trends(db.recent_entries(bed_id)),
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


def _whatsapp_for(escalation_id: int, really_send: bool = True) -> Optional[Dict]:
    e = db.get_escalation(escalation_id)
    if not e:
        return None
    bed = db.get_bed(e["bed_id"])
    if not really_send:
        return wa.compose(e, bed)
    out = wa.send(e, bed)
    st = out["result"]["status"]
    if st in ("sent", "failed"):
        db.log_event(e["bed_id"], {"event": "WHATSAPP_ALERT", "escalation_id": escalation_id, "status": st,
                                   "to": out["to_role"], "number": out["to"]})
    return out


def _whatsapp_in_background(escalation_id: int) -> None:
    """Twilio can take seconds on a slow network: never make the doctor wait for it."""
    if wa.auto_ready():
        threading.Thread(target=_whatsapp_for, args=(escalation_id,), daemon=True).start()


@app.get("/api/whatsapp/webhook")
def whatsapp_webhook_verify(request: Request):
    """Meta's one-time check when the callback URL is saved: echo hub.challenge if the verify token matches."""
    q = request.query_params
    if wa.verify_webhook(q.get("hub.mode"), q.get("hub.verify_token")):
        return PlainTextResponse(q.get("hub.challenge") or "")
    raise HTTPException(403, "Verify token does not match WHATSAPP_VERIFY_TOKEN.")


@app.post("/api/whatsapp/webhook")
async def whatsapp_webhook(request: Request):
    """A reply from the on-call doctor. 'ack' / 'seen' / 'coming' (optionally with a bed) acknowledges the
    open alert; the answer goes back on WhatsApp. Always 200, so Meta does not retry."""
    body = await request.body()
    if not wa.signature_ok(body, request.headers.get("x-hub-signature-256")):
        raise HTTPException(401, "Bad signature.")
    try:
        payload = json.loads(body or b"{}")
    except ValueError:
        return {"handled": []}
    return {"handled": [_whatsapp_reply(m) for m in wa.incoming(payload)]}


def _whatsapp_reply(m: Dict) -> Dict:
    role = wa.role_of(m["from"])
    if not role:
        return {"from": wa.mask(wa.clean_number(m["from"])), "result": "ignored: not an on-call number"}
    r = wa.parse_reply(m["text"])
    who = wa.ROLES[role]
    if not r["ack"]:
        wa.reply_text(m["from"], "WardGuard: reply ACK (or ACK and the bed, e.g. ACK C-14) to acknowledge an alert.")
        return {"from": wa.mask(wa.clean_number(m["from"])), "result": "not an acknowledgement"}
    mine = [e for e in db.list_escalations(r["bed"]) if not e["acknowledged"]
            and (e.get("level") or "senior_resident") == role and not e.get("escalated_to")]
    if not mine:
        wa.reply_text(m["from"], f"WardGuard: no open alert for you{' on Bed ' + r['bed'] if r['bed'] else ''}. Nothing changed.")
        return {"from": wa.mask(wa.clean_number(m["from"])), "result": "no open alert"}
    e = mine[0]  # newest first
    db.acknowledge(e["escalation_id"])
    db.log_event(e["bed_id"], {"event": "ACK_BY_WHATSAPP", "escalation_id": e["escalation_id"], "role": role,
                               "reply": m["text"][:200]})
    left = len(mine) - 1
    wa.reply_text(m["from"], f"WardGuard: {e['severity']} alert for Bed {e['bed_id']} acknowledged by the {who}. "
                             "It will not go to the consultant." + (f" {left} more open: reply ACK and the bed." if left else ""))
    return {"from": wa.mask(wa.clean_number(m["from"])), "result": "acknowledged", "bed_id": e["bed_id"],
            "escalation_id": e["escalation_id"]}


@app.get("/api/escalations/{escalation_id}/whatsapp")
def whatsapp_preview(escalation_id: int):
    out = _whatsapp_for(escalation_id, really_send=False)
    if not out:
        raise HTTPException(404, "Escalation not found")
    return out


@app.post("/api/escalations/{escalation_id}/whatsapp")
def whatsapp_send(escalation_id: int):
    out = _whatsapp_for(escalation_id)
    if not out:
        raise HTTPException(404, "Escalation not found")
    return out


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
    wa.reset()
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
    r = _round_turn(req)
    # a drug named in the middle of a round ("pulse 110, start amoxicillin") is still checked against the allergy
    drugs = engine.find_drugs(req.transcript) if r.get("status") in ("need_more", "awaiting_confirm", "rejected") else []
    bed = db.get_bed(req.bed_id) if drugs else None
    if bed:
        aki = bool((db.latest_entry(req.bed_id) or {}).get("aki_flag"))
        checks = engine.drug_check(drugs, bed.get("allergies") or "None", aki)
        flagged = [c for c in checks if c["level"] != "OK"]
        if flagged:
            r["drug_checks"] = checks
            r["talkback"] = engine.drug_sentence(req.bed_id, bed["patient_name"], bed.get("allergies") or "None", flagged) \
                .replace(" WardGuard does not record orders: write it on the drug chart.", "") + " " + r["talkback"]
            db.log_event(req.bed_id, {"event": "DRUG_CHECK", "said": req.transcript, "checks": [{"drug": c["drug"], "level": c["level"]} for c in checks]})
    try:
        r["trace"] = _trace(req, r)
    except Exception:  # the trace only explains; it must never break a round
        logging.getLogger("wardguard").exception("trace failed")
    return r


_ROUTES = {
    "briefing": "a history request: read from the patient record, nothing recorded",
    "explain": "a 'why' question: explained from the saved rule outputs, nothing recorded",
    "cancelled": "cancel: the draft was cleared",
    "confirmed": "confirm: the round was saved",
}
_WARD_ROUTES = {
    "sickest": "a ward question, who is sickest: beds ordered by risk colour, open alerts, then NEWS2",
    "alerts": "a ward question, open alerts: alerts not yet acknowledged or handed to the consultant",
    "pending": "a ward question, what is pending: unfinished rounds, open alerts, beds not rounded today",
    "ack": "acknowledge an alert: same as tapping Acknowledge, so it does not go up to the consultant",
    "help": "a request for help: no clinical values, so it lists what can be said",
    "whatsapp": "send the bed's latest alert on WhatsApp: ISBAR with initials only, to the on-call number",
    "handover": "a shift handover: sick beds first with why, alert status, allergy and trend, then what is left to do",
    "drug": "a drug named: checked against the bed's recorded allergy (drug class too) and the AKI flag; nothing is recorded",
    "allergy": "an allergy question: read from the bed's record",
}
_NEWS2_NAMES = {"respiration_rate": "RR", "spo2_percent": "SpO2", "on_supplemental_o2": "oxygen", "systolic_bp": "BP",
                "pulse_rate": "pulse", "consciousness_acvpu": "consciousness", "temperature_c": "temp"}


def _trace(req: TurnRequest, r: Dict) -> List[Dict]:
    """'How I decided', step by step, for the screen: what was heard, how it was read, which checks and
    rules ran, and what was saved. Built from the same rule outputs that made the decision."""
    text = req.transcript.strip()
    steps = [{"step": "Heard", "detail": text}]
    clean = engine.normalise(text)
    if clean != text.lower().strip():
        steps.append({"step": "Cleaned up", "detail": clean + "  (number words to digits, fillers removed)"})
    status = r.get("status")
    route = _WARD_ROUTES.get(r.get("ward_intent")) if status == "ward" else _ROUTES.get(status)
    parsed = engine.parse_transcript(text, req.scenario_mode)
    if route:
        steps.append({"step": "Understood as", "detail": route})
    if parsed.fields and status not in ("ward", "briefing", "explain"):
        ev = parsed.evidence
        read = []
        for k, v in parsed.fields.items():
            if k in ("temperature_unit", "diastolic_bp") or v in (None, []):
                continue
            if k == "systolic_bp":
                read.append(f"BP {v}/{parsed.fields.get('diastolic_bp')} from \"{ev.get('blood_pressure', '')}\"")
            elif k == "temperature_c":
                read.append(f"temperature {v} C from \"{ev.get('temperature', '')}\"")
            elif k == "on_supplemental_o2":
                read.append("on oxygen" if v else "on room air")
            elif k == "consciousness_acvpu":
                read.append("consciousness: " + {"A": "alert", "C": "new confusion", "V": "responds to voice",
                                                 "P": "responds to pain", "U": "unresponsive"}.get(v, v))
            elif k == "abdomen_flags":
                read.append("abdomen: " + ", ".join(x.replace("_", " ") for x in v))
            else:
                read.append(f"{_FIELD_WORDS.get(k, k)} {v}" + (f" from \"{ev[k]}\"" if ev.get(k) else ""))
        steps.append({"step": "Read by the rules", "detail": "; ".join(read)})
    ai = r.get("ai") or {}
    if ai.get("used") and ai.get("fields"):
        steps.append({"step": "Read by Claude", "detail": ", ".join(f"{_FIELD_WORDS.get(k, k)} {v}" for k, v in ai["fields"].items()
                                                                     if k != "temperature_unit") + "  (checked like any other value; said aloud for you to check)"})
    if status == "rejected" and r.get("errors"):
        steps.append({"step": "Safety check failed", "detail": "; ".join(f"{e['field'].replace('_', ' ')} {e['value']}: {e['rule']}" for e in r["errors"])})
    elif parsed.fields and status in ("need_more", "awaiting_confirm"):
        checked = [f"{RANGES[k][0]} {RANGES[k][1]}–{RANGES[k][2]}" for k in parsed.fields if k in RANGES]
        if checked:
            steps.append({"step": "Safety checks passed", "detail": "possible ranges: " + ", ".join(checked)})
    if status == "need_more" and r.get("missing"):
        steps.append({"step": "Still needed", "detail": engine.missing_question(req.bed_id, r["missing"]).split(": ", 1)[1]})
    a = r.get("assessment")
    if a and status in ("awaiting_confirm", "confirmed"):
        parts = " + ".join(f"{_NEWS2_NAMES.get(k, k)} {v}" for k, v in (a.get("news2_breakdown") or {}).items() if v)
        steps.append({"step": "Scores", "detail": f"NEWS2 {a['news2']}" + (f" = {parts}" if parts else "") + f"; qSOFA {a['qsofa']}"})
        steps.append({"step": f"Risk {a['risk']} because", "detail": "; ".join(a.get("reasons") or ["no rule fired"])})
    saved = {"confirmed": "Saved to HIS" + (" and an escalation was sent" if r.get("escalation_id") else "") + ". Logged in the audit trail.",
             "awaiting_confirm": "Nothing saved yet: waiting for you to say confirm.",
             "ward": "Alert acknowledged." if r.get("acknowledged") else "Nothing recorded."}.get(status, "Nothing recorded.")
    steps.append({"step": "Result", "detail": saved})
    steps.append({"step": "Claude", "detail": "used for this turn" if ai.get("used") else
                  ("asked, but its answer was not used" if ai.get("request") else "not used: rules and the database only")})
    return steps


def _round_turn(req: TurnRequest) -> Dict:
    bed = db.get_bed(req.bed_id)
    if not bed:
        raise HTTPException(404, "Unknown bed")
    text = req.transcript.strip()

    # "Why is P-22 red?": explained from the rule outputs. Nothing is recorded.
    explain_bed = _explain_target(text, req.bed_id)
    if explain_bed:
        return _explain_response(explain_bed)

    # "Who's sickest", "any alerts", "what's pending", "acknowledge P-22", "help": about the ward, not this round.
    pre = engine.parse_transcript(text, req.scenario_mode)
    intent = engine.ward_intent(text)
    # "WhatsApp the alert" / "acknowledge the alert" are commands even though "alert" also reads as a consciousness level
    only_alert_word = not (set(pre.fields) - {"consciousness_acvpu", "abdomen_flags"}) and not pre.fields.get("abdomen_flags")
    if (pre.fields or pre.negated_abdomen) and not (intent in ("whatsapp", "ack") and only_alert_word):
        intent = None
    if intent:
        return _ward_response(intent, req.bed_id, text, pre.mentioned_bed)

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
            draft = {"scenario": req.scenario_mode, "fields": {}, "transcripts": [], "status": "collecting", "assessment": None,
                     "vte_reviewed": bool(bed.get("vte_reviewed"))}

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
                                  missing=engine.missing_fields(req.scenario_mode, draft["fields"], draft.get("vte_reviewed", True)), fields=draft["fields"])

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
            return _turn_response("no_fields", req.bed_id, f"I didn't catch any clinical values for Bed {req.bed_id}. {engine.HELP_TEXT}",
                                  fields=draft["fields"], missing=engine.missing_fields(req.scenario_mode, draft["fields"], draft.get("vte_reviewed", True)),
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
        missing = engine.missing_fields(req.scenario_mode, draft["fields"], draft.get("vte_reviewed", True))
        if missing:
            draft["status"] = "collecting"
            draft["assessment"] = None
            _drafts[req.bed_id] = draft
            return _turn_response("need_more", req.bed_id, _ai_prefix(ai_info) + engine.missing_question(req.bed_id, missing),
                                  parsed=parsed.fields, fields=draft["fields"], missing=missing, ai=ai_info)

        a = engine.assess(draft["fields"], req.scenario_mode, bed, db.recent_entries(req.bed_id))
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
                            r"clammy|tachy|brady|hypo|hyper|sugar|glucose|grbs|haemoglobin|hemoglobin)", re.I)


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
        a = engine.assess(fields, e["scenario_mode"], bed, db.recent_entries(bed_id, before_entry=e["entry_id"])).to_dict()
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


def _open_alerts(bed_id: Optional[str] = None) -> List[Dict]:
    """Alerts still waiting for someone: not acknowledged and not already handed up to the consultant."""
    return [e for e in db.list_escalations(bed_id) if not e["acknowledged"] and not e.get("escalated_to")]


def _minutes_since(ts: str) -> int:
    return max(0, round((datetime.utcnow() - datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S")).total_seconds() / 60))


def _alert_phrase(e: Dict) -> str:
    who = "the consultant" if e.get("level") == "consultant" else "the senior resident"
    mins = _minutes_since(e["created_at"])
    p = f"Bed {e['bed_id']}, {e['severity']}, for {who}, raised " + ("just now" if mins < 1 else f"{mins} minute{'s' if mins > 1 else ''} ago")
    if e.get("escalates_at"):
        due = round((datetime.strptime(e["escalates_at"], "%Y-%m-%d %H:%M:%S") - datetime.utcnow()).total_seconds() / 60)
        p += f", goes to the consultant in {max(due, 0)} minutes" if due > 0 else ", going to the consultant now"
    return p


def _ward_response(intent: str, bed_id: str, text: str, mentioned_bed: Optional[str]) -> Dict:
    """Ward-level questions, answered from the database and the rule outputs. Nothing is recorded,
    except an acknowledgement, which is the same action as tapping Acknowledge."""
    beds = db.list_beds()
    names = {b["bed_id"]: b for b in beds}
    alerts = _open_alerts()
    rows: List[Dict] = []

    if intent == "help":
        return _turn_response("ward", bed_id, engine.HELP_TEXT, ward_intent=intent, ward_rows=[])

    if intent == "sickest":
        order = engine.sickest_first(beds)
        flagged = [b for b in order if b["risk_level"] != "GREEN"]
        rows = [{"bed_id": b["bed_id"], "name": b["patient_name"], "risk": b["risk_level"], "news2": b.get("latest_news2"),
                 "note": b["admitting_diagnosis"], "alerts": b.get("open_escalations") or 0} for b in order]
        if not flagged:
            talk = f"All {len(beds)} beds are GREEN. Nobody needs to be seen first."
        else:
            parts = [f"Bed {b['bed_id']}, {b['patient_name']}, {b['risk_level']}"
                     + (f", NEWS2 {b['latest_news2']}" if b.get("latest_news2") is not None else "")
                     + (", alert open" if b.get("open_escalations") else "") for b in flagged[:4]]
            green = sum(1 for b in beds if b["risk_level"] == "GREEN")
            talk = "Sickest first. " + ". ".join(parts) + "." + (f" The other {green} beds are GREEN." if green else "")
        return _turn_response("ward", bed_id, talk, ward_intent=intent, ward_rows=rows)

    if intent == "alerts":
        rows = [{"bed_id": e["bed_id"], "name": names.get(e["bed_id"], {}).get("patient_name"), "risk": e["severity"],
                 "note": _alert_phrase(e), "escalation_id": e["escalation_id"]} for e in alerts]
        if not alerts:
            talk = "No open alerts on the ward."
        else:
            talk = (f"{len(alerts)} open alert{'s' if len(alerts) > 1 else ''}. " + ". ".join(_alert_phrase(e) for e in alerts[:4])
                    + ". Say acknowledge and the bed to accept one.")
        return _turn_response("ward", bed_id, talk, ward_intent=intent, ward_rows=rows)

    if intent == "pending":
        with _drafts_lock:
            drafts = {k: (v["status"], engine.missing_fields(v["scenario"], v["fields"], v.get("vte_reviewed", True))) for k, v in _drafts.items()}
        today = datetime.utcnow().strftime("%Y-%m-%d")
        unseen = [b["bed_id"] for b in beds if b["bed_id"] not in drafts and not ((db.latest_entry(b["bed_id"]) or {}).get("created_at") or "").startswith(today)]
        parts = []
        for k, (status, missing) in sorted(drafts.items()):
            note = ("waiting for confirm" if status == "awaiting_confirm" else
                    "round started, " + engine.missing_question(k, missing).split(": ", 1)[1].rstrip(".").replace("I still need", "still needs"))
            parts.append(f"Bed {k}: {note}")
            rows.append({"bed_id": k, "name": names.get(k, {}).get("patient_name"), "risk": names.get(k, {}).get("risk_level"), "note": note})
        for e in alerts:
            parts.append(f"Bed {e['bed_id']}: {e['severity']} alert not acknowledged")
            rows.append({"bed_id": e["bed_id"], "name": names.get(e["bed_id"], {}).get("patient_name"), "risk": e["severity"],
                         "note": "alert not acknowledged", "escalation_id": e["escalation_id"]})
        if unseen:
            parts.append(f"Not rounded today: {engine._join(['Bed ' + b for b in unseen])}")
            rows += [{"bed_id": b, "name": names[b]["patient_name"], "risk": names[b]["risk_level"], "note": "not rounded today"} for b in unseen]
        talk = ("Pending. " + ". ".join(parts) + ".") if parts else "Nothing pending. Every bed has been rounded today and no alert is waiting."
        return _turn_response("ward", bed_id, talk, ward_intent=intent, ward_rows=rows)

    if intent == "handover":
        return _handover_response(bed_id, beds, alerts)

    # drug / allergy / ack / whatsapp: the bed named, else the open bed
    m = re.search(engine._ANY_BED, engine._normalise_bed_words(text.lower(), True))
    target = mentioned_bed or (f"{m.group(1).upper()}-{int(m.group(2)):02d}" if m else bed_id)
    if intent in ("drug", "allergy"):
        if target not in names:
            return _turn_response("rejected", bed_id, f"There is no Bed {target} on this ward. Nothing was checked.",
                                  errors=[{"field": "bed_id", "value": target, "rule": "must be a bed on this ward"}])
        b = names[target]
        alg = b.get("allergies") or "None"
        drugs = engine.find_drugs(text)
        if intent == "allergy" or not drugs:
            has = alg.strip().lower() not in ("", "none")
            talk = (f"Bed {target}, {b['patient_name']}: allergic to {alg.lower()}." if has
                    else f"Bed {target}, {b['patient_name']}: no allergies recorded.")
            return _turn_response("ward", bed_id, talk, ward_intent="allergy",
                                  ward_rows=[{"bed_id": target, "name": b["patient_name"], "risk": "RED" if has else "GREEN",
                                              "note": f"Allergies: {alg}"}])
        aki = bool((db.latest_entry(target) or {}).get("aki_flag"))
        checks = engine.drug_check(drugs, alg, aki)
        talk = engine.drug_sentence(target, b["patient_name"], alg, checks)
        db.log_event(target, {"event": "DRUG_CHECK", "said": text, "allergies": alg, "aki_flag": aki,
                              "checks": [{"drug": c["drug"], "level": c["level"]} for c in checks]})
        rows = [{"bed_id": target, "name": b["patient_name"],
                 "risk": {"STOP": "RED", "CAUTION": "AMBER"}.get(c["level"], "GREEN"),
                 "note": f"{c['level']}: {c['drug']}" + (f" ({engine._CLASS_NAME[c['class']]})" if c["class"] != "other" else "")
                         + (" · " + "; ".join(c["reasons"]) if c["reasons"] else " · no conflict on record")} for c in checks]
        return _turn_response("ward", bed_id, talk, ward_intent="drug", drug_checks=checks, ward_rows=rows)
    if intent == "whatsapp":
        if target not in names:
            return _turn_response("rejected", bed_id, f"There is no Bed {target} on this ward. Nothing was sent.",
                                  errors=[{"field": "bed_id", "value": target, "rule": "must be a bed on this ward"}])
        mine = [e for e in alerts if e["bed_id"] == target] or db.list_escalations(target)[:1]
        if not mine:
            return _turn_response("ward", bed_id, f"Bed {target} has no alert to send. Alerts are made when a round is AMBER or RED.",
                                  ward_intent=intent, ward_rows=[])
        w = _whatsapp_for(mine[0]["escalation_id"])
        st = w["result"]["status"]
        talk = (w["result"]["detail"] if st != "link" else
                f"The WhatsApp message for the {w['to_role']} about Bed {target} is ready: tap Send on WhatsApp.")
        return _turn_response("ward", bed_id, talk, ward_intent=intent, whatsapp=w, ward_rows=[])
    if target not in names:
        return _turn_response("rejected", bed_id, f"There is no Bed {target} on this ward. Nothing was acknowledged.",
                              errors=[{"field": "bed_id", "value": target, "rule": "must be a bed on this ward"}])
    mine = [e for e in alerts if e["bed_id"] == target]
    if not mine:
        others = engine._join(sorted({"Bed " + e["bed_id"] for e in alerts}))
        talk = f"Bed {target} has no open alert. Nothing was acknowledged." + (f" Open alerts: {others}." if others else "")
        return _turn_response("ward", bed_id, talk, ward_intent=intent, ward_rows=[])
    done = [e["escalation_id"] for e in mine if db.acknowledge(e["escalation_id"])]
    talk = (f"Acknowledged the {mine[0]['severity']} alert for Bed {target}, {names[target]['patient_name']}. "
            "It will not go up to the consultant.")
    return _turn_response("ward", bed_id, talk, ward_intent=intent, acknowledged=done,
                          ward_rows=[{"bed_id": target, "name": names[target]["patient_name"], "risk": mine[0]["severity"],
                                      "note": "acknowledged by voice"}])


def _handover_response(bed_id: str, beds: List[Dict], alerts: List[Dict]) -> Dict:
    """End-of-shift handover, spoken: the sick beds first (why, allergy, alert status, trend), then what is
    unfinished, then the stable beds. Built only from what is on record; nothing is recorded."""
    order = engine.sickest_first(beds)
    flagged = [b for b in order if b["risk_level"] != "GREEN"]
    green = [b["bed_id"] for b in order if b["risk_level"] == "GREEN"]
    parts, rows = [], []
    for b in flagged[:5]:
        esc = (db.list_escalations(b["bed_id"]) or [None])[0]
        why = (esc or {}).get("trigger_reason") or (f"NEWS2 {b['latest_news2']}" if b.get("latest_news2") is not None else "")
        if esc and not esc["acknowledged"] and not esc.get("escalated_to"):
            status = f"{esc['severity']} alert open, not acknowledged"
        elif esc and esc.get("escalated_to"):
            status = "handed up to the consultant"
        elif esc:
            status = "alert acknowledged"
        else:
            status = "no alert raised this shift"
        tr = engine.trend_sentence(engine.trends(db.recent_entries(b["bed_id"])))
        tr = "" if tr == "Readings steady." else tr
        alg = b.get("allergies") or "None"
        p = (f"Bed {b['bed_id']}, {b['patient_name']}, {b['age']}, {b['admitting_diagnosis']}. {b['risk_level']}"
             + (f": {why}" if why else "") + f". {status.capitalize()}."
             + (f" Allergic to {alg.lower()}." if alg.strip().lower() not in ("", "none") else "")
             + (f" {tr}" if tr else ""))
        parts.append(p)
        rows.append({"bed_id": b["bed_id"], "name": b["patient_name"], "risk": b["risk_level"], "news2": b.get("latest_news2"),
                     "note": f"{why} · {status}" if why else status, "alerts": b.get("open_escalations") or 0})
    with _drafts_lock:
        unfinished = sorted(_drafts)
    today = datetime.utcnow().strftime("%Y-%m-%d")
    unseen = [b["bed_id"] for b in beds if b["bed_id"] not in unfinished
              and not ((db.latest_entry(b["bed_id"]) or {}).get("created_at") or "").startswith(today)]
    todo = []
    if unfinished:
        todo.append("rounds not confirmed: " + engine._join(["Bed " + x for x in unfinished]))
    if unseen:
        todo.append("not rounded today: " + engine._join(["Bed " + x for x in unseen]))
    talk = (f"Handover for {len(beds)} beds. " + (" ".join(parts) if parts else "No bed is AMBER or RED. ")
            + (f" To do: {'; '.join(todo)}." if todo else "")
            + (f" Stable, GREEN: {engine._join(['Bed ' + x for x in green])}." if green else ""))
    rows += [{"bed_id": x, "name": next(b["patient_name"] for b in beds if b["bed_id"] == x), "risk": "GREEN", "note": "stable"}
             for x in green]
    return _turn_response("ward", bed_id, talk.replace("  ", " "), ward_intent="handover", ward_rows=rows)


def _briefing_response(bed_id: str, draft: Optional[Dict] = None) -> Dict:
    bed = db.get_bed(bed_id)
    if not bed:
        beds = [b["bed_id"] for b in db.list_beds()]
        return _turn_response("rejected", bed_id, f"There is no Bed {bed_id} on this ward. Nothing was recorded. "
                              f"The beds are {engine._join(sorted(beds))}.",
                              errors=[{"field": "bed_id", "value": bed_id, "rule": "must be a bed on this ward"}])
    b = engine.briefing(bed, db.latest_entry(bed_id), db.recent_entries(bed_id))
    talk = b["spoken"]
    if draft and draft.get("status") == "awaiting_confirm":
        talk += " Your round is still waiting: say confirm to save it."
    t = _teaching_note(b["note_asked_about"], b["note_topic"], b["note_ward"], b["note_stage"],
                       names=[bed.get("patient_name") or ""])
    b["teaching_note"], b["teaching_sources"] = t["teaching_note"], t["teaching_sources"]
    # kept in English if the briefing is spoken in Telugu, Hindi...: the operation, drugs, name, clinical words
    t["keep_terms"] = engine.briefing_keep_terms(bed, f"{talk} {t['teaching_note'] or ''}")
    ai = t.pop("ai")
    return _turn_response("briefing", bed_id, talk, briefing=b, **t,
                          ai={"used": bool(t["teaching_note"]), "request": ai} if ai else None)


def _do_confirm(bed: Dict, draft: Dict, voice_confirmed: bool) -> Dict:
    scenario = draft["scenario"]
    a = engine.assess(draft["fields"], scenario, bed, db.recent_entries(bed["bed_id"]))  # recompute: never trust a stale score
    ids = db.confirm_round(bed, scenario, " | ".join(draft["transcripts"]), draft["fields"], a, voice_confirmed)
    _drafts.pop(bed["bed_id"], None)
    talk, extra = engine.confirm_message(bed["bed_id"], a, scenario), {}
    # DVT history said in this round goes onto the patient record, so later rounds count it without being told
    record, added, removed = engine.vte_record_update(engine.record_vte(bed), draft["fields"])
    answered = any(draft["fields"].get(k) is not None for k in engine.VTE_RECORD_ITEMS)
    if added or removed or (answered and not bed.get("vte_reviewed")):
        db.set_vte_history(bed["bed_id"], record)
    said = {"wells_active_cancer": "active cancer", "wells_previous_dvt": "previous DVT",
            "wells_paralysis_or_cast": "paralysis or plaster", "wells_bedridden": "bedridden"}
    if added:
        talk += " Added to the record: " + engine._join([said[k] for k in added]) + "."
    if removed:
        talk += " Removed from the record: " + engine._join([said[k] for k in removed]) + "."
    if ids.get("escalation_id"):
        w = _whatsapp_for(ids["escalation_id"], really_send=False)
        if w["mode"] != "link":
            _whatsapp_in_background(ids["escalation_id"])
            w["result"] = {"status": "sending", "detail": f"Sending on WhatsApp to the {w['to_role']} ({w['to']})."}
            talk += f" Sending the WhatsApp alert to the {w['to_role']}."
        else:
            w["result"] = {"status": "link", "detail": "Tap Send on WhatsApp: the message is written and addressed."}
            talk += " " + wa.spoken(w)
        extra["whatsapp"] = w
    return _turn_response("confirmed", bed["bed_id"], talk,
                          assessment=a.to_dict(), fields=draft["fields"], scenario=scenario, **ids, **extra)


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
        text, lang, fallback = voice.speakable(req.text), req.language, None
        if req.translate and voice.tts_lang(req.language) != "en-IN":
            tr = await voice.translate_for_speech(req.text, req.language, req.keep_terms)
            if tr.get("status") == "ok":
                text, lang = tr["translated_text"], tr.get("language", req.language)
                fallback = "translation changed a clinical term" if tr.get("fallback") else None
            else:
                lang, fallback = "en-IN", "translation failed"
        out = await voice.text_to_speech(text, lang)
        out.update(spoken_text=text, spoken_language=voice.tts_lang(lang), translation_fallback=fallback)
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

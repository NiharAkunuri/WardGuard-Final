"""WardGuard verification suite: scoring maths, data sanctity, zero-key boot, demo flows.

Run:  docker compose run --rm wardguard pytest -q
"""
import os
import sqlite3
import tempfile

import pytest

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_PATH"] = os.path.join(_tmp, "test.db")
os.environ.pop("SARVAM_API_KEY", None)
os.environ.pop("GEMINI_API_KEY", None)

from fastapi.testclient import TestClient  # noqa: E402

from app import clinical_engine as e  # noqa: E402
from app import database as db  # noqa: E402
from app.main import app  # noqa: E402

CASUALTY_BED = {"bed_id": "C-14", "ward_type": "CASUALTY", "patient_name": "Ramesh Kumar", "age": 58, "sex": "M",
                "admitting_diagnosis": "High fever & abdominal pain", "allergies": "Penicillin"}
POSTOP_BED = {**CASUALTY_BED, "bed_id": "P-22", "ward_type": "POST_OP", "allergies": "Sulfa"}

NORMAL = dict(respiration_rate=16, spo2_percent=98, on_supplemental_o2=False, systolic_bp=120, diastolic_bp=80,
              pulse_rate=72, temperature_c=37.0, consciousness_acvpu="A")


@pytest.fixture()
def client():
    with TestClient(app) as c:
        c.post("/api/demo/reset")
        yield c


# ------------------------------------------------------------- 1. scoring maths

def test_news2_normal_is_zero():
    assert e.compute_news2(NORMAL)[0] == 0


def test_news2_c14_demo_is_exactly_7():
    f = dict(NORMAL, systolic_bp=92, diastolic_bp=60, pulse_rate=118, temperature_c=38.9, respiration_rate=22, spo2_percent=96)
    score, b = e.compute_news2(f)
    assert score == 7
    assert b == {"respiration_rate": 2, "spo2_percent": 0, "on_supplemental_o2": 0, "systolic_bp": 2,
                 "pulse_rate": 2, "consciousness_acvpu": 0, "temperature_c": 1}


@pytest.mark.parametrize("fn,cases", [
    (e.news2_rr, [(8, 3), (9, 1), (11, 1), (12, 0), (20, 0), (21, 2), (24, 2), (25, 3)]),
    (e.news2_spo2, [(91, 3), (92, 2), (93, 2), (94, 1), (95, 1), (96, 0)]),
    (e.news2_sbp, [(90, 3), (91, 2), (100, 2), (101, 1), (110, 1), (111, 0), (219, 0), (220, 3)]),
    (e.news2_pulse, [(40, 3), (41, 1), (50, 1), (51, 0), (90, 0), (91, 1), (110, 1), (111, 2), (130, 2), (131, 3)]),
    (e.news2_temp, [(35.0, 3), (35.1, 1), (36.0, 1), (36.1, 0), (38.0, 0), (38.1, 1), (39.0, 1), (39.1, 2)]),
])
def test_news2_band_boundaries(fn, cases):
    for value, pts in cases:
        assert fn(value) == pts, (fn.__name__, value)


def test_news2_oxygen_and_consciousness():
    assert e.compute_news2(dict(NORMAL, on_supplemental_o2=True))[0] == 2
    for c in "CVPU":
        assert e.compute_news2(dict(NORMAL, consciousness_acvpu=c))[0] == 3


def test_news2_missing_input_returns_none():
    f = dict(NORMAL)
    del f["respiration_rate"]
    assert e.compute_news2(f) is None


def test_qsofa():
    assert e.compute_qsofa(NORMAL) == 0
    assert e.compute_qsofa(dict(NORMAL, respiration_rate=22, systolic_bp=100)) == 2
    assert e.compute_qsofa(dict(NORMAL, respiration_rate=22, systolic_bp=100, consciousness_acvpu="C")) == 3
    assert e.compute_qsofa(dict(NORMAL, gcs_score=14)) == 1


def test_wells_and_aki():
    # Surgery alone is 1 point (MODERATE); a single sign no longer makes it HIGH.
    assert e.compute_wells({}, recent_surgery=True) == "MODERATE"
    assert e.compute_wells({"dvt_signs": True}, recent_surgery=True) == "MODERATE"
    assert e.compute_wells({}, recent_surgery=False) is None
    # Surgery + deep-vein tenderness + calf >= 3 cm = 3 -> HIGH
    f = {"wells_deep_vein_tenderness": True, "calf_diff_cm": 3.0}
    assert e.compute_wells(f, recent_surgery=True) == "HIGH"
    assert e.compute_wells(dict(f, calf_diff_cm=2.5), recent_surgery=True) == "MODERATE"
    # An alternative diagnosis subtracts 2
    assert e.compute_wells(dict(f, wells_alternative_dx=True), recent_surgery=True) == "MODERATE"
    assert e.compute_wells({"wells_alternative_dx": True}, recent_surgery=True) == "LOW"
    # Casualty: history items count, and bedridden replaces surgery
    assert e.compute_wells({"wells_active_cancer": True, "wells_previous_dvt": True, "wells_bedridden": True,
                            "wells_pitting_oedema": True}, recent_surgery=False) == "HIGH"
    assert sum(e.wells_breakdown({"wells_bedridden": True}, recent_surgery=True).values()) == 1  # not double counted
    # AKI: under 200 ml in 6 h. Drain output plays no part.
    assert e.compute_aki({"urine_output_6h_ml": 199}) is True
    assert e.compute_aki({"urine_output_6h_ml": 200}) is False
    assert e.compute_aki({"urine_output_6h_ml": 250, "drain_output_ml": 900}) is False
    assert e.compute_aki({}) is False


def test_wells_parser():
    f = e.parse_transcript("left calf 4 cm bigger than the right, tender along the deep veins, pitting oedema").fields
    assert f["calf_diff_cm"] == 4.0 and f["wells_deep_vein_tenderness"] and f["wells_pitting_oedema"] and f["dvt_signs"]
    f = e.parse_transcript("whole left leg swollen, history of DVT, known cancer on chemo, collateral veins seen").fields
    assert all(f[k] for k in ("wells_entire_leg_swollen", "wells_previous_dvt", "wells_active_cancer", "wells_collateral_veins"))
    f = e.parse_transcript("no pitting, no calf tenderness, cellulitis more likely").fields
    assert f["wells_pitting_oedema"] is False and f["wells_deep_vein_tenderness"] is False and f["wells_alternative_dx"]
    f = e.parse_transcript("calf circumference difference of 3.5 centimetres, pulse 88").fields
    assert f["calf_diff_cm"] == 3.5 and f["pulse_rate"] == 88


def test_unmeasured_calf_swelling_prompts_measurement():
    a = e.assess(dict(NORMAL, urine_output_6h_ml=400, dvt_signs=True), "POST_OP", POSTOP_BED)
    assert a.wells_dvt_risk == "MODERATE" and a.wells_score == 1 and "tibial tuberosity" in a.wells_note


def test_risk_tree():
    assert e.assess(NORMAL, "CASUALTY", CASUALTY_BED).risk == "GREEN"
    # single parameter scoring 3 -> AMBER
    assert e.assess(dict(NORMAL, spo2_percent=91), "CASUALTY", CASUALTY_BED).risk == "AMBER"
    # NEWS2 5 + acute abdomen -> RED
    f = dict(NORMAL, respiration_rate=21, pulse_rate=115, systolic_bp=105, abdomen_flags=["guarding"])
    a = e.assess(f, "CASUALTY", CASUALTY_BED)
    assert a.news2 == 5 and a.risk == "RED"
    # Post-op: two red flags -> RED even with a low NEWS2
    p = dict(NORMAL, dvt_signs=True, wells_deep_vein_tenderness=True, calf_diff_cm=4.0, urine_output_6h_ml=90)
    a = e.assess(p, "POST_OP", POSTOP_BED)
    assert a.news2 == 0 and a.wells_dvt_risk == "HIGH" and a.wells_score == 3 and a.aki_flag and a.risk == "RED"
    # Post-op: one flag -> AMBER
    assert e.assess(dict(NORMAL, urine_output_6h_ml=90), "POST_OP", POSTOP_BED).risk == "AMBER"
    assert e.assess(dict(NORMAL, urine_output_6h_ml=150), "POST_OP", POSTOP_BED).risk == "AMBER"
    assert e.assess(dict(NORMAL, urine_output_6h_ml=250), "POST_OP", POSTOP_BED).risk == "GREEN"


def test_hinglish_parser():
    r = e.parse_transcript("Bed C-14, BP 92 by 60, sats 93 on room air, pulse 118, temp 38.9, "
                           "pet mein guarding aur rigidity hai, skin thandi aur clammy, resp rate 26, newly confused")
    f = r.fields
    assert r.mentioned_bed == "C-14"
    assert (f["systolic_bp"], f["diastolic_bp"], f["spo2_percent"], f["pulse_rate"]) == (92, 60, 93, 118)
    assert f["temperature_c"] == 38.9 and f["respiration_rate"] == 26
    assert f["on_supplemental_o2"] is False and f["consciousness_acvpu"] == "C"
    assert f["skin_status"] == "COLD_CLAMMY" and set(f["abdomen_flags"]) == {"guarding", "rigidity"}


def test_parser_understands_sarvam_translated_english():
    # Real saaras:v4 translate output for a Hinglish turn ("hosh mein hai", "thandi aur chipchipi").
    t = ("Bed C14, BP 92/60, pulse 118, fever 38.9, guarding and rigidity in the abdomen, skin is cold and moist. "
         "Respiratory rate is 22, SPO2 is 96 on room air. The patient is conscious.")
    r = e.parse_transcript(t)
    assert r.mentioned_bed == "C-14"
    assert not e.missing_fields("CASUALTY", r.fields)
    assert r.fields["consciousness_acvpu"] == "A" and r.fields["skin_status"] == "COLD_CLAMMY"
    assert e.compute_news2(r.fields)[0] == 7
    assert e.parse_transcript("The patient is unconscious").fields["consciousness_acvpu"] == "U"
    assert e.parse_transcript("patient is not conscious").fields["consciousness_acvpu"] == "U"


def test_sarvam_tts_request_matches_docs():
    from app import voice_service as v
    body = v.tts_body("hello", "hi-IN", "bulbul:v4-flash", "shubh_enhi_ads")
    assert body == {"text": "hello", "language_code": "hi-IN", "model": "bulbul:v4-flash", "speaker": "shubh_enhi_ads"}
    # each model is paired with its own speaker (v3 names are rejected by v4-flash and vice versa)
    assert v.tts_attempts("bulbul:v4-flash", None) == [("bulbul:v4-flash", "shubh_enhi_ads"), ("bulbul:v3", "shubh")]
    assert v.tts_attempts("bulbul:v4-flash", "simran_en_customer")[0] == ("bulbul:v4-flash", "simran_en_customer")


def test_temperature_defaults_to_fahrenheit_and_reads_back_exactly():
    cases = {"temp 101.4": ("F", "temp 101.4 F"), "fever of 102 degrees F": ("F", "temp 102 F"),
             "Temp 101.4°F": ("F", "temp 101.4 F"), "bukhar 103": ("F", "temp 103 F"),
             "temperature 38.9": ("C", "temp 38.9 C"), "temp 38.9 C": ("C", "temp 38.9 C"),
             "temp one hundred and one point four": ("F", "temp 101.4 F")}
    for spoken, (unit, readback) in cases.items():
        f = e.parse_transcript(spoken).fields
        assert f["temperature_unit"] == unit and e.fmt_vitals(f) == readback, spoken
    # NEWS2 bands are defined in Celsius: 100.4 F = 38.0 C scores 0, 100.5 F scores 1
    assert e.news2_temp(e.parse_transcript("temp 100.4").fields["temperature_c"]) == 0
    assert e.news2_temp(e.parse_transcript("temp 100.5").fields["temperature_c"]) == 1


@pytest.mark.parametrize("spoken, hint", [
    ("temp 1014", "Did you mean 101.4 Fahrenheit?"),
    ("temp 38.9 F", "If you meant Celsius, say 38.9 C."),
    ("temp 60", "The possible range is 86 to 111 Fahrenheit."),
])
def test_impossible_temperature_is_rejected_with_a_specific_recheck(client, spoken, hint):
    r = client.post("/api/rounds/turn", json={"bed_id": "C-14", "scenario_mode": "CASUALTY", "transcript": spoken}).json()
    assert r["status"] == "rejected" and hint in r["talkback"]
    assert client.get("/api/audit").json()[0]["action_type"] == "VALIDATION_REJECTED"
    assert client.get("/api/rounds/C-14/draft").json()["draft"] is None  # nothing recorded


def test_talkback_is_rewritten_for_speech():
    from app import voice_service as v
    t = v.speakable("Logged to HIS. RED escalation for Bed C-14. NEWS2 5–6, SpO2 96, RR 22.")
    assert "C 14" in t and "C-14" not in t and "H I S" in t and "NEWS 2 5 to 6" in t and "S P O 2" in t
    assert "respiratory rate 22" in t
    assert v.speakable("temp 102 F, temp 38.9 C") == "temperature 102 Fahrenheit, temperature 38.9 Celsius"
    pearl = e.teaching_pearl(e.assess(dict(NORMAL, respiration_rate=22, systolic_bp=92, diastolic_bp=60,
                                           abdomen_flags=["rigidity"], consciousness_acvpu="C"), "CASUALTY", CASUALTY_BED),
                             {"abdomen_flags": ["rigidity"]}, "CASUALTY", CASUALTY_BED)
    spoken = v.speakable(pearl)
    assert "⚠" not in spoken and "Caution: Penicillin allergy" in spoken and "within 1 hour" in spoken and "at least 2" in spoken
    assert v.speakable("his red skin") == "his red skin"  # only the upper-case abbreviations change


def test_clinical_terms_survive_translation_in_english_sounds():
    from app import voice_service as v
    src = "Confirming Bed C-14: BP 92 by 60, pulse 118, temp 38.9, guarding and rigidity. Risk RED. Say confirm to escalate and log to HIS."
    masked, table = v.protect_terms(src, "te-IN")
    for word in ("guarding", "rigidity", "pulse", "temp", "HIS", "92 by 60", "C-14", "confirm to escalate"):
        assert word not in masked
    assert "If this is correct, say XQ" in masked  # clearer wording for the translator
    # a fake "translation" that keeps tokens, writes one in Devanagari, and reorders words
    fake = masked.replace("Confirming", "నిర్ధారణ").replace("XQ1 ", "एक्सक्यू1 ")
    out = v.restore_terms(fake, table)
    assert "గార్డింగ్" in out and "రిజిడిటీ" in out and "టెంపరేచర్" in out and "92 బై 60" in out and "హెచ్ ఐ ఎస్" in out
    assert "XQ" not in out
    assert v.restore_terms(masked.replace("XQ2", ""), table) is None  # a lost term means: speak English instead


# Plain English the translator may translate. Everything else WardGuard can say must be a protected clinical term.
PLAIN_ENGLISH = set("""and be bed c confirming correct did for heard higher hours i if in is log logged mean meant must need
needed no not nothing physiologically please possible range recorded repeat risk say sent so still than the then this
to was which will you a also check tell me history or added removed record from""".split())


def _every_talkback():
    import itertools
    from app.main import _temperature_talkback
    from app.schemas import RANGES
    bed = {"bed_id": "C-14", "ward_type": "POST_OP", "allergies": "None"}
    out = [e.missing_question("C-14", list(e.SPOKEN_NAMES)), e.missing_question("C-14", ["on_supplemental_o2"])]
    base = dict(respiration_rate=22, spo2_percent=94, systolic_bp=92, diastolic_bp=60, pulse_rate=118, temperature_c=38.9,
                gcs_score=13, urine_output_6h_ml=90, drain_output_ml=250, ng_output_ml=450, dvt_signs=True,
                calf_diff_cm=4.0, **{k: True for k, _, _ in e.WELLS_CRITERIA if k.startswith("wells_")},
                abdomen_flags=sorted(e_flag for e_flag in __import__("app.schemas", fromlist=["x"]).ABDOMEN_FLAGS))
    for skin, acv, o2, hyd, unit in itertools.product(["COLD_CLAMMY", "PALE", "FEBRILE", "WARM_DRY"], "ACVPU", (True, False),
                                                      ["EUVOLEMIC", "DEHYDRATED", "OVERHYDRATED"], "FC"):
        f = dict(base, skin_status=skin, consciousness_acvpu=acv, on_supplemental_o2=o2, hydration_status=hyd, temperature_unit=unit)
        out.append(e.readback("C-14", f, e.assess(f, "POST_OP", bed), "POST_OP"))
        g = {k: v for k, v in f.items() if k != "calf_diff_cm" and not k.startswith("wells_")}
        out.append(e.readback("C-14", g, e.assess(g, "POST_OP", bed), "POST_OP"))
    for risk in ("RED", "AMBER", "GREEN"):
        out.append(e.confirm_message("C-14", type("A", (), {"risk": risk})(), "CASUALTY"))
    out += [f"I heard {label} 999, which is not physiologically possible. Please repeat the {label}." for label, _, _ in RANGES.values()]
    out.append("I heard blood pressure 60 by 92. Systolic must be higher than diastolic, so this is not possible. Please repeat the blood pressure.")
    out += [_temperature_talkback(t) for t in ("1014 F", "38.9 F", "60 F")]
    return out


@pytest.mark.parametrize("lang", ["te-IN", "hi-IN", "kn-IN"])
def test_every_clinical_term_in_talkback_stays_english(lang):
    """Universal guard: mask every sentence WardGuard can speak; only plain English may reach the translator."""
    import re
    from app import voice_service as v
    for text in _every_talkback():
        masked, table = v.protect_terms(text, lang)
        leftover = {w.lower() for w in re.findall(r"[A-Za-z]+", re.sub(r"XQ\d+", "", masked))} - PLAIN_ENGLISH
        assert not leftover, f"unprotected clinical words {leftover} in: {text}"
        assert v.restore_terms(masked, table)  # every token restores


def test_tts_speaks_english_if_translation_mangles_terms(client, monkeypatch):
    from app import voice_service as v
    spoken = {}

    async def fake_translate(text, target):
        return {"status": "ok", "translated_text": "garbled without tokens"}

    async def fake_tts(text, language):
        spoken.update(text=text, language=language)
        return {"status": "ok", "audio_base64": "", "model": "bulbul:v4-flash"}

    monkeypatch.setenv("SARVAM_API_KEY", "real-looking-key")
    monkeypatch.setattr(v, "translate", fake_translate)
    monkeypatch.setattr(v, "text_to_speech", fake_tts)
    r = client.post("/api/voice/tts", json={"text": "Logged to HIS for Bed C-14.", "language": "te-IN", "translate": True}).json()
    assert r["status"] == "ok" and spoken == {"text": "Logged to H I S for Bed C 14.", "language": "en-IN"}


def _wav(seconds_loud_quiet, rate=16000):
    """Build a 16 kHz mono WAV from [(seconds, amplitude), ...] segments."""
    import io, math, wave
    from array import array
    samples = array("h")
    for secs, amp in seconds_loud_quiet:
        samples.extend(int(amp * math.sin(i / 5)) for i in range(int(secs * rate)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(samples.tobytes())
    return buf.getvalue()


def _secs(wav_bytes):
    import io, wave
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()


def test_long_audio_is_split_under_sarvam_30s_limit_at_a_pause():
    from app import voice_service as v
    short = _wav([(10, 8000)])
    assert v.split_wav(short) == [short]
    assert v.split_wav(b"not a wav") == [b"not a wav"]
    # 22 s speech, 0.5 s pause, 40 s speech: the first cut should land in the pause, not at 25 s
    long = _wav([(22, 8000), (0.5, 0), (40, 8000)])
    pieces = v.split_wav(long)
    lengths = [_secs(p) for p in pieces]
    assert all(s <= 25 for s in lengths) and len(pieces) == 3
    assert 22 <= lengths[0] <= 22.5
    assert abs(sum(lengths) - 62.5) < 0.01


def test_stt_joins_transcripts_of_all_pieces(monkeypatch):
    import asyncio
    from app import voice_service as v
    calls = []

    async def fake_one(client, key, audio, filename, content_type, language):
        calls.append(_secs(audio))
        return {"status": "ok", "transcript": f"part{len(calls)}", "model": "saaras:v4"}

    monkeypatch.setattr(v, "_stt_one", fake_one)
    monkeypatch.setenv("SARVAM_API_KEY", "real-looking-key")
    r = asyncio.run(v.speech_to_text(_wav([(60, 8000)]), "turn.wav", "audio/wav", "en-IN"))
    assert r["status"] == "ok" and r["transcript"] == "part1 part2 part3" and r["pieces"] == 3
    assert all(s <= 25 for s in calls)


def test_postop_parser_and_number_words():
    f = e.parse_transcript("drain output 250 ml, NG tube 450 ml, urine output 90 ml, calf swelling").fields
    assert (f["drain_output_ml"], f["ng_output_ml"], f["urine_output_6h_ml"], f["dvt_signs"]) == (250, 450, 90, True)
    f = e.parse_transcript("BP ninety two by sixty, temp thirty eight point nine, on 4 litres oxygen").fields
    assert (f["systolic_bp"], f["diastolic_bp"], f["temperature_c"], f["on_supplemental_o2"]) == (92, 60, 38.9, True)
    assert "abdomen_flags" not in e.parse_transcript("no guarding, abdomen soft").fields
    assert e.parse_transcript("temp 101.5").fields["temperature_c"] == 38.61  # Fahrenheit converted


# ------------------------------------------------------------- 2. data sanctity

def _raw_insert(**vals):
    conn = db.connect()
    try:
        cols = ", ".join(["bed_id", "scenario_mode", "raw_transcript", *vals])
        conn.execute(f"INSERT INTO clinical_entries ({cols}) VALUES ({', '.join(['?'] * (3 + len(vals)))})",
                     ("C-14", "CASUALTY", "test", *vals.values()))
        conn.commit()
    finally:
        conn.close()


def test_sqlite_rejects_impossible_spo2(client):
    with pytest.raises(sqlite3.IntegrityError):
        _raw_insert(spo2_percent=10)


def test_sqlite_rejects_systolic_below_diastolic(client):
    with pytest.raises(sqlite3.IntegrityError):
        _raw_insert(systolic_bp=60, diastolic_bp=92)


def test_sqlite_enforces_foreign_keys(client):
    conn = db.connect()
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO his_audit_log (bed_id, action_type, payload_json) VALUES ('Z-99', 'HIS_WRITEBACK', '{}')")
    conn.close()


def test_api_rejects_misheard_vital_and_logs_it(client):
    r = client.post("/api/rounds/turn", json={"bed_id": "C-08", "scenario_mode": "CASUALTY", "transcript": "sats 9 on room air"})
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "rejected" and "SpO2 9" in j["talkback"]
    assert client.get("/api/audit").json()[0]["action_type"] == "VALIDATION_REJECTED"
    r = client.post("/api/rounds/turn", json={"bed_id": "C-08", "scenario_mode": "CASUALTY", "transcript": "BP 60 by 92"})
    assert r.json()["status"] == "rejected"


# ------------------------------------------------------------- 3. zero-key boot + demo flows

def test_zero_key_endpoints(client):
    s = client.get("/api/config/status")
    assert s.status_code == 200 and s.json()["sarvam_configured"] is False and s.json()["gemini_configured"] is False
    b = client.get("/api/beds")
    assert b.status_code == 200 and len(b.json()) == 7
    stt = client.post("/api/voice/stt", files={"audio": ("t.wav", b"RIFF0000", "audio/wav")})
    assert stt.status_code == 200 and stt.json()["status"] == "key_not_set"
    tts = client.post("/api/voice/tts", json={"text": "hello"})
    assert tts.status_code == 200 and tts.json()["status"] == "key_not_set"
    assert client.get("/").status_code == 200 and client.get("/dashboard").status_code == 200


def test_env_example_placeholders_mean_key_not_set(client, monkeypatch):
    """A judge who runs `cp .env.example .env` unchanged must still get clean zero-key mode."""
    monkeypatch.setenv("SARVAM_API_KEY", "your_sarvam_api_key_here")
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    s = client.get("/api/config/status").json()
    assert s["sarvam_configured"] is False and s["gemini_configured"] is False
    assert client.post("/api/voice/tts", json={"text": "hi"}).json()["status"] == "key_not_set"


def test_env_example_lists_every_variable_the_code_reads():
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[1]
    used = set()
    for py in (root / "app").glob("*.py"):
        used |= set(re.findall(r'environ\.get\("([A-Z_]+)"', py.read_text()))
    listed = set(re.findall(r"^([A-Z_]+)=", (root / ".env.example").read_text(), re.M))
    assert used and used <= listed, f"missing from .env.example: {used - listed}"


def test_seeded_scores_match_engine(client):
    beds = {b["bed_id"]: b for b in client.get("/api/beds").json()}
    assert beds["C-08"]["latest_news2"] == 4 and beds["C-08"]["risk_level"] == "AMBER"
    assert beds["C-03"]["latest_news2"] == 1 and beds["P-19"]["latest_news2"] == 0
    assert all(b["status"] == "ADMITTED" for b in beds.values())


def _run(client, bed_id):
    s = e.DEMO_SCRIPTS[bed_id]
    out = [client.post("/api/rounds/turn", json={"bed_id": bed_id, "scenario_mode": s["scenario"], "transcript": t}).json()
           for t in s["turns"]]
    return out


def test_scenario_1_casualty_c14_red(client):
    t1, t2, t3 = _run(client, "C-14")
    assert t1["status"] == "need_more" and "respiratory rate" in t1["talkback"]
    assert t2["status"] == "awaiting_confirm" and t2["assessment"]["news2"] == 7 and t2["assessment"]["qsofa"] == 2
    assert "NEWS2 is 7" in t2["talkback"]
    assert t3["status"] == "confirmed" and t3["escalation_id"]
    beds = client.get("/api/beds").json()
    assert beds[0]["bed_id"] == "C-14" and beds[0]["risk_level"] == "RED"
    esc = client.get("/api/escalations?bed_id=C-14").json()[0]
    assert esc["severity"] == "RED" and "Serum lactate" in esc["pending_labs"]
    assert client.get("/api/audit").json()[0]["action_type"] == "HIS_WRITEBACK"
    assert client.post(f"/api/escalations/{esc['escalation_id']}/ack").status_code == 200


def test_scenario_2_postop_p22_red(client):
    t1, t2, t3 = _run(client, "P-22")
    a = t2["assessment"]
    assert a["news2"] == 3 and a["wells_dvt_risk"] == "HIGH" and a["wells_score"] == 4 and a["aki_flag"] and a["risk"] == "RED"
    assert any("AKI" in r and "urine 90 ml" in r for r in a["reasons"])
    assert any("drain" in r.lower() for r in a["reasons"]) and not any("AKI" in r and "drain" in r for r in a["reasons"])
    assert t3["status"] == "confirmed"


def test_scenario_3_general_c08_amber(client):
    t1, t2, t3 = _run(client, "C-08")
    assert t1["status"] == "need_more" and "blood pressure" in t1["talkback"]
    a = t2["assessment"]
    assert a["news2"] == 6 and a["qsofa"] == 1 and a["risk"] == "AMBER" and "urgent-response" in a["teaching_pearl"]
    assert t3["status"] == "confirmed" and t3["escalation_id"]
    assert client.get("/api/escalations?bed_id=C-08").json()[0]["severity"] == "AMBER"


def test_scenario_4_postop_p15_green_no_escalation(client):
    t1, t2, t3 = _run(client, "P-15")
    a = t2["assessment"]
    assert a["news2"] == 0 and a["risk"] == "GREEN" and not a["aki_flag"]
    assert t3["status"] == "confirmed" and t3["escalation_id"] is None
    assert client.get("/api/escalations?bed_id=P-15").json() == []
    snap = client.get("/api/db/snapshot").json()
    assert snap["tables"]["beds"]["count"] == 7


def test_discharge_is_not_available(client):
    r = client.post("/api/rounds/turn", json={"bed_id": "P-15", "scenario_mode": "DISCHARGE", "transcript": "pulse 80"})
    assert r.status_code == 422
    assert client.get("/api/beds/P-15/discharge-pdf").status_code == 404


def test_spoken_bed_numbers_keep_leading_zero():
    assert e.parse_transcript("Bed C-08 pulse 90").mentioned_bed == "C-08"
    assert e.parse_transcript("bed c 3 pulse 90").mentioned_bed == "C-03"
    assert e.parse_transcript("Bed P 22 pulse 90").mentioned_bed == "P-22"


def test_bed_mismatch_is_rejected(client):
    r = client.post("/api/rounds/turn", json={"bed_id": "C-14", "scenario_mode": "CASUALTY", "transcript": "Bed P-22 pulse 90"})
    assert r.json()["status"] == "rejected"


SPOKEN_C14 = ("So basically the BP is 92 by 60, temperature 102, pulse is 118, respiratory rate is 22, "
              "SpO2 is 96 on room air. There's no confusion, patient is alert. NEWS2 and qSOFA are to be calculated.")


def _turn(client, bed, text, mode="CASUALTY"):
    return client.post("/api/rounds/turn", json={"bed_id": bed, "transcript": text, "scenario_mode": mode}).json()


@pytest.mark.parametrize("reply", ["Okay.", "OK", "Yes", "Yes, that's correct.", "Correct", "Haan ji", "Confirm.", "Conform",
                                   "Confirmed", "Kanfarm", "Comfirm", "Confirm it please", "Yes confirm",
                                   "Confirm, log it to HIS and escalate to senior", "कन्फर्म", "కన్ఫర్మ్"])
def test_short_yes_after_readback_confirms_the_round(client, reply):
    client.post("/api/demo/reset")
    t1 = _turn(client, "C-14", SPOKEN_C14)
    assert t1["status"] == "awaiting_confirm" and t1["assessment"]["news2"] == 7
    t2 = _turn(client, "C-14", reply)
    assert t2["status"] == "confirmed", t2
    assert client.get("/api/audit").json()[0]["action_type"] == "HIS_WRITEBACK"


@pytest.mark.parametrize("reply", ["Okay wait", "No", "Not yet", "Yes but pulse is 120 wait", "Hmm", "Don't confirm",
                                   "Combine", "Okay, the patient is drowsy"])
def test_unclear_reply_keeps_waiting_and_never_says_no_values(client, reply):
    client.post("/api/demo/reset")
    _turn(client, "C-14", SPOKEN_C14)
    t2 = _turn(client, "C-14", reply)
    assert t2["status"] != "confirmed"
    assert "didn't catch" not in t2["talkback"]
    # the draft survives: confirm still works afterwards
    assert _turn(client, "C-14", "confirm")["status"] == "confirmed"


def test_okay_before_any_readback_does_not_confirm(client):
    client.post("/api/demo/reset")
    t = _turn(client, "C-14", "Okay")
    assert t["status"] != "confirmed"
    assert client.get("/api/escalations?bed_id=C-14").json() == []


def test_correction_after_readback_rescores_instead_of_confirming(client):
    client.post("/api/demo/reset")
    _turn(client, "C-14", SPOKEN_C14)
    t = _turn(client, "C-14", "pulse 90")
    assert t["status"] == "awaiting_confirm" and "pulse 90" in t["talkback"]


@pytest.mark.parametrize("bed", ["C-14", "C-08", "P-22", "P-15"])
@pytest.mark.parametrize("final", ["confirm", "Confirm.", "Okay", "Yes, log it to HIS"])
def test_every_original_scenario_confirms_by_voice(client, bed, final):
    client.post("/api/demo/reset")
    s = e.DEMO_SCRIPTS[bed]
    *rounds, _ = s["turns"]
    for t in rounds:
        r = _turn(client, bed, t, s["scenario"])
        assert "didn't catch" not in r["talkback"], (t, r)
    assert r["status"] == "awaiting_confirm", r
    done = _turn(client, bed, final, s["scenario"])
    assert done["status"] == "confirmed", done
    assert client.get("/api/audit").json()[0]["action_type"] == "HIS_WRITEBACK"
    # the bed board shows the scored result, and a second confirm has nothing left to confirm
    again = _turn(client, bed, "confirm", s["scenario"])
    assert again["status"] == "need_more" and "Nothing is waiting" in again["talkback"]


def test_confirm_after_server_restart_asks_for_the_round_again(client):
    client.post("/api/demo/reset")
    r = _turn(client, "C-14", "confirm")
    assert r["status"] == "need_more" and "say the round again" in r["talkback"]


def test_vte_history_on_record_counts_in_wells():
    bed = dict(POSTOP_BED, vte_history=["wells_previous_dvt", "wells_active_cancer"])
    a = e.assess(dict(NORMAL, urine_output_6h_ml=400), "POST_OP", bed)
    # surgery 1 + previous DVT (record) 1 + active cancer (record) 1 = 3 -> HIGH
    assert a.wells_score == 3 and a.wells_dvt_risk == "HIGH"
    assert "Previous DVT (record)" in a.wells_breakdown and "Active cancer (record)" in a.wells_breakdown
    # The round can overrule the record
    a = e.assess(dict(NORMAL, urine_output_6h_ml=400, wells_previous_dvt=False), "POST_OP", bed)
    assert a.wells_score == 2 and "Previous DVT (record)" not in a.wells_breakdown
    # Said aloud and on record: counted once, without the record tag
    a = e.assess(dict(NORMAL, urine_output_6h_ml=400, wells_active_cancer=True), "POST_OP", bed)
    assert a.wells_score == 3 and "Active cancer" in a.wells_breakdown
    # Casualty bed with a record item gets a Wells score even without leg findings
    assert e.assess(NORMAL, "CASUALTY", dict(CASUALTY_BED, vte_history=["wells_previous_dvt"])).wells_score == 1
    assert "Previous DVT" in e.build_isbar(bed, NORMAL, a)["B"]


def test_vte_history_api(client):
    assert client.get("/api/beds/P-15").json()["bed"]["vte_history"] == ["wells_previous_dvt"]
    r = client.put("/api/beds/P-22/vte-history", json={"items": ["wells_active_cancer"]})
    assert r.status_code == 200 and r.json()["vte_history"] == ["wells_active_cancer"]
    assert client.put("/api/beds/P-22/vte-history", json={"items": ["smoker"]}).status_code == 422
    assert client.put("/api/beds/X-99/vte-history", json={"items": []}).status_code == 404
    client.put("/api/beds/P-22/vte-history", json={"items": []})


def test_old_database_gets_vte_column(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(db.SCHEMA.replace("    vte_history TEXT NOT NULL DEFAULT '[]',  -- Wells history items on record, JSON list (see clinical_engine.VTE_RECORD_ITEMS)\n", ""))
    for bed_id in ("P-15", "P-22"):  # an existing database with patients already admitted
        conn.execute("INSERT INTO beds (bed_id, ward_type, patient_name, age, sex, admission_date, admitting_diagnosis) "
                     "VALUES (?, 'POST_OP', 'Test', 60, 'F', date('now'), 'Post-op')", (bed_id,))
    conn.commit()
    conn.close()
    monkeypatch.setenv("DATABASE_PATH", str(path))
    db.init_db()
    assert db.get_bed("P-15")["vte_history"] == ["wells_previous_dvt"]
    assert db.get_bed("P-22")["vte_history"] == []


# ------------------------------------------------------------- spoken briefing ("history of bed P-22")

@pytest.mark.parametrize("text,want", [
    ("history of bed C-14", "C-14"), ("Give me the history of bed P 08", "P-08"), ("Bed P 22", "P-22"),
    ("bed number p 22 please", "P-22"), ("brief me", "P-22"), ("tell me about C 8", "C-08"),
    ("P-15 ka history batao", "P-15"), ("pulse", None), ("hello", None), ("Bed P 22 is next to the window", None),
])
def test_briefing_target(text, want):
    assert e.briefing_target(text, "P-22") == want


@pytest.mark.parametrize("text", [
    "bed c-18 history", "Bed C 18 history", "c18 history", "history c 18", "history of bed number C18",
    "C-18 ka history batao", "c 18 ki history bataiye", "tell me about C-18", "what about bed C 18?",
    "what's going on with C-18", "brief me on c eighteen", "history of see 18", "bed see eighteen",
    "C-18 summary please", "give me the background of C.18", "what to watch for in C-18", "C-18 handover",
    "सी 18 की हिस्ट्री बताओ", "सी-१८ के बारे में बताओ", "సి 18 హిస్టరీ చెప్పు", "బెడ్ సి-18 గురించి చెప్పండి",
    "C 18 charitra cheppu", "ಸಿ 18 ಹಿಸ್ಟರಿ ಹೇಳಿ", "சி 18 ஹிஸ்டரி சொல்லு",
])
def test_briefing_target_hears_every_way_of_asking(text):
    assert e.briefing_target(text, "P-22") == "C-18"


@pytest.mark.parametrize("text,want", [
    ("history of bed p twenty two", "P-22"), ("brief me on c zero eight", "C-08"), ("Bed P 8", "P-08"),
    ("I'll see 2 more patients", None), ("see 18", None),  # "see" is a bed letter only when a history is asked for
])
def test_briefing_target_bed_number_words(text, want):
    assert e.briefing_target(text, "C-14") == want


def test_history_of_an_unknown_bed_lists_the_beds(client):
    r = client.post("/api/rounds/turn", json={"bed_id": "C-14", "scenario_mode": "CASUALTY",
                                              "transcript": "bed c-18 history"}).json()
    assert r["status"] == "rejected" and "There is no Bed C-18" in r["talkback"]
    assert "C-14" in r["talkback"] and "P-22" in r["talkback"]


def test_briefing_by_voice_in_hindi_script_gives_history_and_watch_for(client):
    r = client.post("/api/rounds/turn", json={"bed_id": "C-14", "scenario_mode": "CASUALTY",
                                              "transcript": "पी 22 की हिस्ट्री बताओ", "language": "hi-IN"}).json()
    assert r["status"] == "briefing" and r["bed_id"] == "P-22"
    assert "Day 2 after emergency laparotomy" in r["talkback"] and "anastomotic leak" in r["teaching_note"]
    keep = r["keep_terms"]
    assert "Kavita Devi" in keep and "anastomotic leak" in keep and "Sulfa" in keep
    assert any("laparotomy" in k for k in keep)


def test_briefing_translation_keeps_the_patient_terms_in_english(monkeypatch):
    """A fake translator: Telugu-ish words around the tokens. Every kept term comes back exactly."""
    import asyncio
    from app import voice_service as v
    sent = []

    async def fake(text, target):
        sent.append(text)
        return {"status": "ok", "translated_text": "తెలుగు " + text, "model": "fake"}
    monkeypatch.setattr(v, "translate", fake)
    src = ("Bed P-22, Kavita Devi, 62 year old woman. Day 2 after emergency laparotomy with adhesiolysis and "
           "small-bowel resection for adhesive small-bowel obstruction. Allergy: Sulfa. ") * 15
    keep = ["Kavita Devi", "emergency laparotomy with adhesiolysis and small-bowel resection", "Sulfa"]
    r = asyncio.run(v.translate_for_speech(src, "te-IN", keep))
    assert r["status"] == "ok" and "fallback" not in r
    assert len(sent) > 1 and all(len(x) <= 900 for x in sent)  # long briefings go in pieces
    assert all("Kavita" not in x and "Sulfa" not in x for x in sent)  # the translator never sees them
    out = r["translated_text"]
    assert out.count("Kavita Devi") == 15 and out.count("Sulfa") == 15
    assert out.count("emergency laparotomy with adhesiolysis and small-bowel resection") == 15


def test_briefing_translation_that_loses_a_term_falls_back_to_english(monkeypatch):
    import asyncio
    from app import voice_service as v

    async def lossy(text, target):
        return {"status": "ok", "translated_text": re.sub(r"XQ1\b", "", text)}
    import re
    monkeypatch.setattr(v, "translate", lossy)
    r = asyncio.run(v.translate_for_speech("Allergy: Sulfa.", "hi-IN", ["Sulfa"]))
    assert r["fallback"] == "english" and r["language"] == "en-IN" and "Sulfa" in r["translated_text"]


def test_post_op_briefing_has_the_operation_day_drains_and_a_watch_note(client):
    r = client.get("/api/beds/P-08/briefing").json()
    assert r["status"] == "briefing" and r["bed_id"] == "P-08"
    t = r["talkback"]
    assert "Day 4 after Whipple's pancreaticoduodenectomy" in t and "Admitted 5 days ago" in t
    assert "drain beside the pancreatic anastomosis" in t and "No known allergies" in t
    assert "amylase" in r["teaching_note"] and "3 times the upper limit" in r["teaching_note"]
    labels = {s["label"]: s["text"] for s in r["briefing"]["sections"]}
    assert labels["DVT history on record"] == "Active cancer" and labels["Post-op day"].startswith("Day 4")


def test_casualty_briefing_has_the_complaint_and_allergy(client):
    r = client.get("/api/beds/C-08/briefing").json()
    assert "Wheezing on admission" in r["talkback"] and "Admitted yesterday with 4 days of cough" in r["talkback"]
    assert "CURB-65" in r["teaching_note"]
    assert "Allergy: Penicillin" in client.get("/api/beds/C-14/briefing").json()["talkback"]


def test_asking_for_history_records_nothing_and_can_switch_bed(client):
    before = client.get("/api/beds/P-22").json()["latest_entry"]
    turn = lambda t: client.post("/api/rounds/turn", json={"bed_id": "P-22", "scenario_mode": "POST_OP", "transcript": t}).json()
    r = turn("Bed P 22")
    assert r["status"] == "briefing" and r["bed_id"] == "P-22" and "Day 2 after emergency laparotomy" in r["talkback"]
    r = turn("history of bed C-14")  # another bed: answered for that bed, not rejected as a mismatch
    assert r["status"] == "briefing" and r["bed_id"] == "C-14"
    assert turn("Bed P 30")["status"] == "rejected"
    assert turn("Bed C 14, pulse 104")["status"] == "rejected"  # values for another bed are still refused
    assert client.get("/api/beds/P-22").json()["latest_entry"] == before


def test_briefing_reminds_about_a_round_waiting_for_confirm(client):
    turn = lambda t: client.post("/api/rounds/turn", json={"bed_id": "P-19", "scenario_mode": "POST_OP", "transcript": t}).json()
    r = turn("RR 14, sats 98 on room air, BP 124 by 80, pulse 78, temperature 36.9, alert, urine 420 ml in 6 hours, calves soft, no DVT risk factors")
    assert r["status"] == "awaiting_confirm"
    assert turn("brief me")["talkback"].endswith("say confirm to save it.")
    assert turn("confirm")["status"] == "confirmed"


def test_old_database_gets_history_and_the_new_bed(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(db.SCHEMA.replace("    history TEXT NOT NULL DEFAULT '{}',      -- admission history for the spoken briefing, JSON (see SEED_HISTORY)\n", ""))
    conn.execute("INSERT INTO beds (bed_id, ward_type, patient_name, age, sex, admission_date, admitting_diagnosis) "
                 "VALUES ('P-22', 'POST_OP', 'Test', 60, 'F', date('now'), 'Post-op')")
    conn.commit()
    conn.close()
    monkeypatch.setenv("DATABASE_PATH", str(path))
    db.init_db()
    assert db.get_bed("P-22")["history"]["procedure_key"] == "laparotomy_resection"
    assert db.get_bed("P-08")["history"]["procedure_key"] == "pancreatectomy"


def test_risk_colours_and_ages_are_spoken_as_words():
    from app import voice_service as v
    t = v.speakable("Risk RED. AMBER escalation. GREEN. Bed C-08, Suresh Gowda, 67-year-old man.")
    assert "RED" not in t and "AMBER" not in t and "GREEN" not in t
    assert "Risk red" in t and "amber escalation" in t and "67 year old man" in t
    masked, table = v.protect_terms("Risk RED. Say confirm to escalate and log to HIS.", "te-IN")
    assert "రెడ్" in table.values()


# ------------------------------------------------------------- round-to-round trends

def test_trend_direction_and_meaning():
    h = [dict(pulse_rate=84, ng_output_ml=600, drain_output_ml=80, systolic_bp=130),
         dict(pulse_rate=90, ng_output_ml=380, drain_output_ml=85, systolic_bp=150)]
    tr = {t["key"]: t for t in e.trends(h, dict(pulse_rate=98, ng_output_ml=150, drain_output_ml=90, systolic_bp=120))}
    assert tr["pulse_rate"]["verdict"] == "worse" and tr["pulse_rate"]["values"] == [84, 90, 98]
    assert tr["ng_output_ml"]["verdict"] == "better" and tr["ng_output_ml"]["meaning"] == "gut function returning"
    assert tr["drain_output_ml"]["verdict"] == "steady"  # +10 ml is under the 30 ml that counts
    assert tr["systolic_bp"]["values"] == [150, 120] and tr["systolic_bp"]["verdict"] == "worse"  # zig-zag: last change only


def test_rising_pulse_with_fever_after_an_anastomosis_is_a_red_flag():
    bed = dict(POSTOP_BED, history={"procedure_key": "laparotomy_resection"})
    h = [dict(NORMAL, pulse_rate=84, temperature_c=37.1, drain_output_ml=80),
         dict(NORMAL, pulse_rate=92, temperature_c=37.4, drain_output_ml=90)]
    a = e.assess(dict(NORMAL, pulse_rate=102, temperature_c=37.9, drain_output_ml=95), "POST_OP", bed, h)
    assert any("anastomotic leak" in r for r in a.reasons) and a.risk == "AMBER"
    assert "anastomotic leak" in a.teaching_pearl
    assert not any("leak" in r for r in e.assess(dict(NORMAL, pulse_rate=102), "POST_OP", bed).reasons)  # no history, no trend


def test_seeded_rounds_are_spoken_as_trends(client):
    client.post("/api/demo/reset")
    t = client.get("/api/beds/P-08/briefing").json()["talkback"]
    assert "Over the last 3 rounds, getting better" in t and "NG output down from 600 to 380 to 150 ml" in t
    t = client.get("/api/beds/P-22/briefing").json()["talkback"]
    assert "getting worse: pulse up from 84 to 90 to 96" in t
    assert client.get("/api/beds/P-22").json()["trends"]
    s = e.DEMO_SCRIPTS["P-22"]
    r = [_turn(client, "P-22", x, "POST_OP") for x in s["turns"][:2]][-1]
    assert "Since the last round, getting worse: pulse up from 96 to 104" in r["talkback"]
    assert "NG output up from 350 to 450 ml" in r["talkback"]
    assert any("anastomotic leak" in x for x in r["assessment"]["reasons"])


# ------------------------------------------------------------- sepsis screen and auto-escalation

def test_fever_with_a_fast_pulse_is_possible_sepsis_even_when_news2_is_low():
    # The mortality-meeting picture at hour 2: 103.3 F with pulse 110, normal breathing. NEWS2 4 alone stays GREEN.
    f = dict(NORMAL, temperature_c=39.6, pulse_rate=110, systolic_bp=110)
    a = e.assess(f, "POST_OP", POSTOP_BED)
    assert a.news2 == 4 and a.sepsis_screen and not a.sepsis_alert and a.risk == "AMBER"
    assert "Possible sepsis: fever 103.3 F with pulse 110" in a.reasons
    assert "first antibiotic within 1 hour" in e.build_isbar(POSTOP_BED, f, a)["R"]
    assert "Blood cultures x2" in a.pending_labs and "Aspirate before antibiotics" in a.teaching_pearl
    assert "possible sepsis" in e.readback("P-22", f, a, "POST_OP")
    assert not e.assess(dict(NORMAL, temperature_c=37.9, pulse_rate=110), "POST_OP", POSTOP_BED).sepsis_screen  # no fever
    assert not e.assess(dict(NORMAL, temperature_c=39.0, pulse_rate=84), "POST_OP", POSTOP_BED).sepsis_screen  # pulse normal


def test_an_unacknowledged_alert_goes_to_the_consultant(client):
    from datetime import datetime, timedelta, timezone
    client.post("/api/demo/reset")
    s = e.DEMO_SCRIPTS["C-08"]
    for t in s["turns"]:
        r = _turn(client, "C-08", t, s["scenario"])
    esc_id = r["escalation_id"]
    x = client.get("/api/escalations?bed_id=C-08").json()[0]
    assert x["severity"] == "AMBER" and x["level"] == "senior_resident" and x["escalates_at"]
    now = datetime.now(timezone.utc)
    assert db.escalate_overdue(now + timedelta(minutes=59)) == []
    made = db.escalate_overdue(now + timedelta(minutes=61))
    assert len(made) == 1
    up = client.get("/api/escalations?bed_id=C-08").json()
    assert up[0]["level"] == "consultant" and up[0]["severity"] == "RED" and "escalates_at" not in up[0]
    assert up[0]["isbar_payload"]["S"].startswith("Not acknowledged by the senior resident in 60 minutes")
    assert up[1]["escalation_id"] == esc_id and up[1]["escalated_to"] == made[0]
    assert db.get_bed("C-08")["risk_level"] == "RED"
    assert client.get("/api/audit").json()[0]["payload_json"]
    assert db.escalate_overdue(now + timedelta(hours=5)) == []  # the consultant alert does not escalate again


def test_an_acknowledged_alert_does_not_escalate(client):
    from datetime import datetime, timedelta, timezone
    client.post("/api/demo/reset")
    s = e.DEMO_SCRIPTS["C-08"]
    for t in s["turns"]:
        r = _turn(client, "C-08", t, s["scenario"])
    client.post(f"/api/escalations/{r['escalation_id']}/ack")
    assert db.escalate_overdue(datetime.now(timezone.utc) + timedelta(hours=2)) == []


def test_spoken_numbers_with_hundred_and_teens_parse_and_never_hang():
    # Regression: the bed-number word table once shadowed the parser's, so "twelve" was not a number
    # and "hundred and twelve" looped forever (the health check then restarted the server).
    assert e.words_to_digits("heart rate one hundred and twelve") == "heart rate 112"
    assert e.words_to_digits("hundred and twelve") == "112"
    assert e.words_to_digits("BP ninety over sixty, sats ninety four") == "BP 90 over 60, sats 94"
    r = e.parse_transcript("heart rate one hundred and twelve, BP ninety over sixty, temp thirty eight point nine")
    assert r.fields["pulse_rate"] == 112
    assert (r.fields["systolic_bp"], r.fields["diastolic_bp"]) == (90, 60)
    assert r.fields["temperature_c"] == 38.9


def test_spoken_fillers_do_not_hide_a_vital():
    r = e.parse_transcript("um so pulse is uh 110 and then temp er 38")
    assert r.fields["pulse_rate"] == 110
    assert r.fields["temperature_c"] == 38.0


@pytest.mark.parametrize("text,intent", [
    ("who is sickest", "sickest"), ("who should I see first", "sickest"), ("ward summary", "sickest"),
    ("sabse serious kaun hai", "sickest"), ("what are the alerts", "alerts"), ("any alerts", "alerts"),
    ("what's pending", "pending"), ("who's left to see", "pending"), ("acknowledge P-22", "ack"),
    ("hello", "help"), ("what can I say", "help"),
])
def test_ward_questions_are_recognised(text, intent):
    assert e.ward_intent(text) == intent


def test_ward_words_inside_a_clinical_turn_are_values_not_questions(client):
    r = _turn(client, "C-14", "patient is alert, pulse 100")
    assert r["status"] == "need_more" and r["fields"]["consciousness_acvpu"] == "A"


def test_sickest_first_puts_a_new_red_bed_on_top_and_records_nothing(client):
    full = "pulse 120, resp rate 28, sats 90 on room air, BP 95 over 60, temp 39, confused"
    _turn(client, "C-08", full)
    _turn(client, "C-08", "confirm")
    before = client.get("/api/audit").json()
    r = _turn(client, "C-14", "who should I see first")
    assert r["status"] == "ward" and r["ward_rows"][0]["bed_id"] == "C-08" and r["ward_rows"][0]["risk"] == "RED"
    assert r["talkback"].startswith("Sickest first. Bed C-08")
    assert client.get("/api/audit").json() == before


def test_alerts_and_acknowledge_by_voice(client):
    _turn(client, "C-08", "pulse 120, resp rate 28, sats 90 on room air, BP 95 over 60, temp 39, confused")
    _turn(client, "C-08", "confirm")
    r = _turn(client, "C-14", "any alerts")
    assert "1 open alert" in r["talkback"] and "Bed C-08, RED" in r["talkback"]
    r = _turn(client, "C-14", "acknowledge C-03")
    assert "no open alert" in r["talkback"] and not r.get("acknowledged")
    r = _turn(client, "C-14", "acknowledge bed C-08")
    assert r["acknowledged"] and "Acknowledged the RED alert for Bed C-08" in r["talkback"]
    assert _turn(client, "C-14", "any alerts")["talkback"] == "No open alerts on the ward."


def test_pending_lists_an_unfinished_round(client):
    _turn(client, "C-14", "pulse 100")
    r = _turn(client, "P-22", "what's pending", "POST_OP")
    assert "Bed C-14: round started, still needs" in r["talkback"]


def test_unrecognised_turn_says_what_can_be_said(client):
    r = _turn(client, "C-14", "discharge this patient")
    assert r["status"] == "no_fields" and "Who is sickest" in r["talkback"]


def test_every_turn_carries_a_how_i_decided_trace(client):
    r = _turn(client, "C-08", "pulse one hundred and twenty, resp rate 28, sats 90 on room air, BP 95 over 60, temp 39, confused")
    steps = {s["step"]: s["detail"] for s in r["trace"]}
    assert "120" in steps["Cleaned up"] and 'pulse 120 from "pulse 120"' in steps["Read by the rules"]
    assert steps["Scores"].startswith("NEWS2 ") and "qSOFA 3" in steps["Scores"]
    assert "Risk RED because" in steps and steps["Result"].startswith("Nothing saved yet")
    assert steps["Claude"].startswith("not used")
    r = _turn(client, "C-08", "pulse 400")
    assert any(s["step"] == "Safety check failed" for s in r["trace"])
    r = _turn(client, "C-08", "who is sickest")
    assert any("ward question" in s["detail"] for s in r["trace"])


# ------------------------------------------------------------- WhatsApp alerts

from app import whatsapp_service as wa  # noqa: E402

RED_ROUND = "pulse 120, resp rate 28, sats 90 on room air, BP 95 over 60, temp 39, confused"


@pytest.fixture()
def no_whatsapp_setup(monkeypatch):
    for k in ("WHATSAPP_SENIOR", "WHATSAPP_CONSULTANT", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_WHATSAPP_FROM",
              "WHATSAPP_TOKEN", "WHATSAPP_PHONE_NUMBER_ID", "WHATSAPP_TEMPLATE", "WHATSAPP_TEMPLATE_LANG", "WHATSAPP_API_VERSION"):
        monkeypatch.delenv(k, raising=False)
    wa._runtime.clear()
    wa._sent.clear()
    yield
    wa._runtime.clear()
    wa._sent.clear()


def test_number_cleaning():
    assert wa.clean_number("98765 43210") == "919876543210"
    assert wa.clean_number("+91 98765-43210") == "919876543210"
    assert wa.clean_number("12") is None


def test_red_confirm_writes_a_whatsapp_link_with_initials_only(client, no_whatsapp_setup):
    client.post("/api/config/whatsapp", json={"senior": "98765 43210"})
    _turn(client, "C-08", RED_ROUND)
    r = _turn(client, "C-08", "confirm")
    w = r["whatsapp"]
    assert w["mode"] == "link" and w["to_role"] == "senior resident" and w["to"] == "+91 ••••• 3210"
    assert w["link"].startswith("https://wa.me/919876543210?text=")
    assert "*WardGuard RED alert* · Bed C-08" in w["text"] and "S.G." in w["text"] and "Suresh Gowda" not in w["text"]
    assert "ready: tap Send on WhatsApp" in r["talkback"]


def test_green_confirm_sends_nothing(client, no_whatsapp_setup):
    _turn(client, "C-03", "pulse 80, resp rate 16, sats 98 on room air, BP 120 over 80, temp 98.6, alert")
    assert "whatsapp" not in _turn(client, "C-03", "confirm")


def test_twilio_send_and_failure_fall_back_to_the_link(client, no_whatsapp_setup, monkeypatch):
    calls = []

    class Resp:
        def __init__(self, code, body):
            self.status_code, self._b, self.headers = code, body, {"content-type": "application/json"}

        def json(self):
            return self._b

    def fake_post(url, auth, timeout, data):
        calls.append(data)
        return Resp(201, {"sid": "SM1"}) if len(calls) == 1 else Resp(400, {"message": "not in sandbox"})

    monkeypatch.setattr(wa.httpx, "post", fake_post)
    client.post("/api/config/whatsapp", json={"senior": "+919876543210", "twilio_sid": "AC123",
                                              "twilio_token": "tok", "twilio_from": "+14155238886"})
    assert client.get("/api/config/status").json()["whatsapp_mode"] == "twilio"
    _turn(client, "C-08", RED_ROUND)
    r = _turn(client, "C-08", "confirm")
    assert r["whatsapp"]["result"]["status"] == "sending" and "Sending the WhatsApp alert" in r["talkback"]
    eid = r["escalation_id"]
    w = client.post(f"/api/escalations/{eid}/whatsapp").json()  # sent again by hand: this one fails
    import time
    for _ in range(50):
        if len(calls) >= 2:
            break
        time.sleep(0.05)
    assert calls[0]["To"] == "whatsapp:+919876543210" and calls[0]["From"] == "whatsapp:+14155238886"
    assert calls[0]["Body"].startswith("🔴 *WardGuard RED alert*")
    assert w["result"]["status"] in ("sent", "failed") and w["link"].startswith("https://wa.me/")
    for _ in range(50):  # the background send logs to the audit trail just after it posts
        events = [a for a in client.get("/api/audit").json() if "WHATSAPP_ALERT" in a["payload_json"]]
        if len(events) >= 2:
            break
        time.sleep(0.05)
    assert len(events) == 2


def test_whatsapp_by_voice(client, no_whatsapp_setup):
    assert _turn(client, "C-14", "send it on whatsapp")["talkback"].startswith("Bed C-14 has no alert to send")
    _turn(client, "C-08", RED_ROUND)
    _turn(client, "C-08", "confirm")
    r = _turn(client, "C-14", "WhatsApp the alert for C-08")
    assert r["ward_intent"] == "whatsapp" and "about Bed C-08 is ready" in r["talkback"] and r["whatsapp"]["text"]


def test_a_round_with_i_will_see_him_still_records_the_values(client):
    r = _turn(client, "C-14", "pulse 100, patient alert, I'll see him")
    assert r["status"] == "need_more" and r["fields"]["pulse_rate"] == 100


class _MetaResp:
    def __init__(self, code, body):
        self.status_code, self._b, self.headers = code, body, {"content-type": "application/json"}

    def json(self):
        return self._b


def _red_alert(client):
    _turn(client, "C-08", RED_ROUND)
    return _turn(client, "C-08", "confirm")["escalation_id"]


def test_whatsapp_cloud_api_sends_the_isbar_text(client, no_whatsapp_setup, monkeypatch):
    calls = []
    monkeypatch.setattr(wa.httpx, "post", lambda url, timeout, headers, json: calls.append((url, headers, json))
                        or _MetaResp(200, {"messages": [{"id": "wamid.1"}]}))
    r = client.post("/api/config/whatsapp", json={"senior": "98765 43210", "meta_token": "EAAtest", "meta_phone_id": "1234567890"})
    assert r.json()["whatsapp_mode"] == "meta"
    eid = _red_alert(client)
    w = client.post(f"/api/escalations/{eid}/whatsapp").json()
    url, headers, body = calls[-1]
    assert url == "https://graph.facebook.com/v25.0/1234567890/messages" and headers["Authorization"] == "Bearer EAAtest"
    assert body["to"] == "919876543210" and body["type"] == "text" and "WardGuard RED alert" in body["text"]["body"]
    assert "Suresh Gowda" not in body["text"]["body"]
    assert w["result"]["status"] == "sent" and w["result"]["message_id"] == "wamid.1"


def test_whatsapp_cloud_api_outside_24h_uses_the_template_or_says_why(client, no_whatsapp_setup, monkeypatch):
    calls = []

    def post(url, timeout, headers, json):
        calls.append(json)
        if json["type"] == "text":
            return _MetaResp(400, {"error": {"code": 131047, "message": "Re-engagement message"}})
        return _MetaResp(200, {"messages": [{"id": "wamid.2"}]})

    monkeypatch.setattr(wa.httpx, "post", post)
    client.post("/api/config/whatsapp", json={"senior": "+919876543210", "meta_token": "EAAtest", "meta_phone_id": "1234567890"})
    eid = _red_alert(client)
    w = client.post(f"/api/escalations/{eid}/whatsapp").json()
    assert w["result"]["status"] == "failed" and "has not messaged the WardGuard number" in w["result"]["detail"]
    client.post("/api/config/whatsapp", json={"meta_template": "wardguard_alert"})
    w = client.post(f"/api/escalations/{eid}/whatsapp").json()
    tpl = calls[-1]["template"]
    assert w["result"]["status"] == "sent" and tpl["name"] == "wardguard_alert"
    assert [p["text"] for p in tpl["components"][0]["parameters"]][:2] == ["Bed C-08", "RED"]


def test_whatsapp_phone_number_id_is_checked(client, no_whatsapp_setup):
    r = client.post("/api/config/whatsapp", json={"meta_phone_id": "+91 98765 43210"})
    assert r.status_code == 422


def test_read_back_never_reports_an_unchanged_value_as_a_trend(client):
    r = _turn(client, "P-08", "BP 124 by 78, pulse 88, resp rate 18, sats 96 on room air, temp 99, alert, "
                              "urine output 300 ml in 6 hours, drain output 80 ml", "POST_OP")
    assert "from 80 to 80" not in r["talkback"]
    r = _turn(client, "P-19", "BP 118 by 76, pulse 84, resp rate 16, sats 98 on room air, temp 98.8, alert, "
                              "urine output 420 ml in 6 hours", "POST_OP")
    assert "from 420 to 420" not in r["talkback"]


# ---------------------------------------------------------------- drug safety, handover, WhatsApp replies

def test_drug_check_rules_out_the_recorded_allergy_and_its_class():
    c = e.drug_check(["amoxicillin", "ceftriaxone", "paracetamol"], "Penicillin")
    assert [x["level"] for x in c] == ["STOP", "CAUTION", "OK"]
    assert e.drug_check(["co-trimoxazole"], "Sulfa")[0]["level"] == "STOP"
    assert e.drug_check(["amoxicillin"], "None")[0]["level"] == "OK"
    assert e.drug_check(["diclofenac"], "None", aki=True)[0]["level"] == "CAUTION"


def test_find_drugs_reads_brand_and_generic_names_once():
    assert e.find_drugs("start Augmentin and amoxicillin, then augmentin again") == ["augmentin", "amoxicillin"]
    assert e.find_drugs("pulse 110, BP 120 by 80") == []


def test_spoken_drug_order_is_checked_and_never_recorded(client):
    r = _turn(client, "C-14", "Can I give amoxicillin 500 mg?")
    assert r["status"] == "ward" and r["ward_intent"] == "drug"
    assert r["talkback"].startswith("Stop. Do not give amoxicillin")
    r = _turn(client, "C-14", "pulse 110, start amoxicillin")  # in the middle of a round: the round goes on
    assert r["status"] == "need_more" and r["talkback"].startswith("Stop. Do not give amoxicillin")
    r = _turn(client, "C-14", "allergies of P-22")
    assert r["ward_intent"] == "allergy" and "sulfa" in r["talkback"].lower()


def test_handover_puts_the_sick_beds_first(client):
    r = _turn(client, "C-03", "Hey Wardy, handover")
    assert r["ward_intent"] == "handover"
    talk = r["talkback"]
    assert talk.startswith("Handover for 7 beds.") and "Stable, GREEN" in talk
    assert talk.index("AMBER") < talk.index("Stable, GREEN")


def _hook(client, sender, body):
    return client.post("/api/whatsapp/webhook", json={"entry": [{"changes": [{"value": {"messages": [
        {"from": sender, "type": "text", "text": {"body": body}}]}}]}]}).json()["handled"][0]


def test_whatsapp_reply_ack_acknowledges_only_from_the_on_call_number(client):
    client.post("/api/config/whatsapp", json={"senior": "+91 98000 00001"})
    try:
        _turn(client, "C-14", "BP 92 by 60, pulse 118, temp 102, resp rate 22, sats 96 on room air, alert, pet mein guarding hai")
        assert _turn(client, "C-14", "confirm")["status"] == "confirmed"
        assert _hook(client, "919999999999", "ack C-14")["result"].startswith("ignored")
        assert _hook(client, "919800000001", "hello")["result"] == "not an acknowledgement"
        assert _hook(client, "919800000001", "ACK C-14")["result"] == "acknowledged"
        assert _hook(client, "919800000001", "ack")["result"] == "no open alert"
    finally:
        client.post("/api/config/whatsapp", json={"senior": ""})


def test_whatsapp_webhook_verification():
    from app import whatsapp_service as wa
    import os
    os.environ["WHATSAPP_VERIFY_TOKEN"] = "t0k"
    try:
        assert wa.verify_webhook("subscribe", "t0k") and not wa.verify_webhook("subscribe", "x")
    finally:
        del os.environ["WHATSAPP_VERIFY_TOKEN"]
    assert wa.parse_reply("Ack c 14") == {"ack": True, "bed": "C-14"}



# ---------------------------------------------------------------- calves on every post-op round

@pytest.mark.parametrize("said,expected", [
    ("no calf swelling", False), ("calves soft and non tender", False), ("both calves normal", False),
    ("non-tender calves", False), ("no DVT signs", False), ("pindli normal hai", False), ("calves not tender", False),
    ("left calf tender", True), ("left calf swollen", True), ("calf 4 cm bigger", True), ("pitting oedema", True),
    ("pulse 110", None), ("stop the IV fluids", None)])
def test_calf_examination_is_read_normal_or_abnormal(said, expected):
    assert e.parse_transcript(said, "POST_OP").fields.get("dvt_signs") is expected


def test_post_op_round_asks_for_the_calves_and_then_the_wells_findings(client):
    t = lambda x: _turn(client, "P-08", x, "POST_OP")
    r = t("pulse 112, BP 118 by 76, resp rate 20, sats 96 on room air, alert, temp 99, urine output 150 ml in 6 hours")
    assert r["status"] == "need_more" and r["talkback"].endswith("I still need a calf check.")
    r = t("left calf swollen")  # an abnormal calf: the Wells leg findings are now required
    assert r["status"] == "need_more"
    assert r["talkback"] == "Bed P-08: for Wells DVT, I still need calf circumference difference, pitting oedema and deep-vein tenderness."
    assert t("confirm")["status"] == "need_more"  # cannot be confirmed on a partial Wells score
    r = t("calf 4 cm bigger, pitting oedema")
    assert r["status"] == "need_more" and r["talkback"].endswith("I still need deep-vein tenderness.")
    r = t("no deep vein tenderness")
    assert r["status"] == "awaiting_confirm" and r["assessment"]["wells_dvt_risk"] == "HIGH"  # surgery, cancer on record, 4 cm, pitting
    assert _turn(client, "C-14", "pulse 90, BP 120 by 80, resp rate 16, sats 98 on room air, alert, temp 98.6")["status"] == "awaiting_confirm"  # casualty: no calf check


@pytest.mark.parametrize("text,expect", [
    ("no deep vein tenderness", {"wells_deep_vein_tenderness": False}),
    ("calf not tender", {"wells_deep_vein_tenderness": False}),
    ("no calf difference", {"calf_diff_cm": 0.0, "dvt_signs": None}),
    ("calves equal", {"calf_diff_cm": 0.0, "dvt_signs": False}),
    ("calves swollen", {"dvt_signs": True}),
    ("no DVT risk factors", {"wells_active_cancer": False, "wells_previous_dvt": False,
                             "wells_paralysis_or_cast": False, "wells_bedridden": False}),
])
def test_wells_answers_are_read(text, expect):
    got = e.parse_transcript(text, "POST_OP").fields
    assert {k: got.get(k) for k in expect} == expect
    if "wells_bedridden" in expect:
        assert "dvt_signs" not in got  # history, not a calf examination


def test_first_post_op_round_asks_for_dvt_history_once(client):
    t = lambda x: _turn(client, "P-19", x, "POST_OP")
    r = t("RR 14, sats 98 on room air, BP 124 by 80, pulse 78, temp 98.6, alert, urine 420 ml in 6 hours, calves soft")
    assert r["status"] == "need_more"
    assert r["talkback"].endswith("I still need DVT history: previous DVT, active cancer, paralysis or plaster, or bedridden.")
    r = t("previous DVT, nothing else")
    assert r["status"] == "awaiting_confirm"
    r = t("confirm")
    assert r["status"] == "confirmed" and r["talkback"].endswith("Added to the record: previous DVT.")
    bed = client.get("/api/beds/P-19").json()["bed"]
    assert bed["vte_history"] == ["wells_previous_dvt"] and bed["vte_reviewed"] == 1
    r = t("RR 14, sats 98 on room air, BP 124 by 80, pulse 78, temp 98.6, alert, urine 420 ml in 6 hours, calves soft")
    assert r["status"] == "awaiting_confirm"  # asked once only
    assert "Previous DVT (record)" in r["assessment"]["wells_breakdown"]
    t("cancel")


def test_casualty_leg_signs_ask_for_dvt_history_when_none_is_known(client):
    r = _turn(client, "C-03", "pulse 90, BP 120 by 80, resp rate 16, sats 98 on room air, alert, temp 98.6, "
                              "left calf 3 cm bigger, pitting oedema, tender along the deep veins")
    assert r["status"] == "need_more" and r["talkback"].endswith("I still need DVT history: previous DVT, active cancer, paralysis or plaster, or bedridden.")
    r = _turn(client, "C-03", "no risk factors")
    assert r["status"] == "awaiting_confirm"
    _turn(client, "C-03", "cancel")


def test_history_said_in_a_round_goes_on_the_record(client):
    t = lambda x: _turn(client, "P-15", x, "POST_OP")
    t("BP 130 by 80, pulse 82, resp rate 16, sats 97 on room air, temp 98.4, alert, urine output 400 ml in 6 hours, "
      "calves soft, no previous DVT, on chemo")
    r = t("confirm")
    assert r["status"] == "confirmed"
    assert "Added to the record: active cancer." in r["talkback"] and "Removed from the record: previous DVT." in r["talkback"]
    assert client.get("/api/beds/P-15").json()["bed"]["vte_history"] == ["wells_active_cancer"]

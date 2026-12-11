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
to was which will you""".split())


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
    r = turn("RR 14, sats 98 on room air, BP 124 by 80, pulse 78, temperature 36.9, alert, urine 420 ml in 6 hours")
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

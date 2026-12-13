"""District profile (NFHS-5): extra round checks chosen from the district's survey figures, and their alerts."""
import os
import tempfile

import pytest

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))

from fastapi.testclient import TestClient  # noqa: E402

from app import clinical_engine as e  # noqa: E402
from app import database as db  # noqa: E402
from app import district_profile as dp  # noqa: E402
from app import llm_service as llm  # noqa: E402
from app.main import app  # noqa: E402

POSTOP = {"bed_id": "P-19", "ward_type": "POST_OP"}
NORMAL = dict(respiration_rate=16, spo2_percent=97, on_supplemental_o2=False, systolic_bp=130, diastolic_bp=80,
              pulse_rate=80, temperature_c=37.0, consciousness_acvpu="A", urine_output_6h_ml=400, dvt_signs=False)


@pytest.fixture()
def client():
    with TestClient(app) as c:
        c.post("/api/demo/reset")
        c.delete("/api/district-profile")
        yield c
        c.delete("/api/district-profile")
    llm.set_runtime_key(None)


@pytest.fixture()
def godavari():
    dp.set_active(dp.build(dp.find_district("East Godavari"), dp.rule_selection(dp.find_district("East Godavari")), "rule"))
    yield
    dp.set_active(None)


def turn(c, text, bed="P-19", mode="POST_OP"):
    return c.post("/api/rounds/turn", json={"bed_id": bed, "scenario_mode": mode, "transcript": text}).json()


# ------------------------------------------------------------------ the NFHS-5 data

def test_east_godavari_figures_are_the_published_ones():
    r = dp.find_district("east godavari")
    assert r["state"] == "Andhra Pradesh" and r["level"] == "district"
    assert (r["sugar_w"], r["sugar_m"], r["bp_w"], r["bp_m"]) == (21.7, 27.6, 29.0, 32.2)
    assert r["overweight_w"] == 44.4 and r["anaemia_w"] == 63.0
    nat = dp.data()["national"]
    assert (nat["sugar_w"], nat["sugar_m"], nat["bp_w"], nat["bp_m"]) == (13.5, 15.6, 21.3, 24.0)


def test_west_godavari_and_search():
    assert dp.find_district("West Godavari")["sugar_w"] == 23.8
    assert {x["district"] for x in dp.search("godavari")} == {"East Godavari", "West Godavari"}


def test_state_fallback_and_unknown():
    assert dp.find_district("Uttar Pradesh")["level"] == "state"
    assert dp.find_district("Atlantis") is None


def test_rule_picks_sugar_bp_and_hb_for_east_godavari():
    sel = {s["check"]: s for s in dp.rule_selection(dp.find_district("East Godavari"))}
    assert set(sel) == {"glucose", "hypertension", "haemoglobin"}
    assert "27.6% against 15.6% for India" in sel["glucose"]["why"]


# ------------------------------------------------------------------ parsing and alerts

def test_parses_sugar_and_hb():
    p = e.parse_transcript("GRBS 236, Hb 7.8, pulse 90", "POST_OP")
    assert p.fields["glucose_mg_dl"] == 236 and p.fields["hb_g_dl"] == 7.8 and p.fields["pulse_rate"] == 90
    assert e.parse_transcript("blood sugar is 152", "CASUALTY").fields["glucose_mg_dl"] == 152


def test_no_profile_changes_nothing():
    assert "glucose_mg_dl" not in e.missing_fields("POST_OP", NORMAL)
    a = e.assess({**NORMAL, "glucose_mg_dl": 320}, "POST_OP", POSTOP)
    assert a.risk == "GREEN" and not a.district_flags


@pytest.mark.parametrize("sugar,risk", [(160, "GREEN"), (180, "GREEN"), (236, "AMBER"), (320, "RED"), (62, "RED")])
def test_sugar_thresholds(godavari, sugar, risk):
    assert "glucose_mg_dl" in e.missing_fields("POST_OP", NORMAL)
    a = e.assess({**NORMAL, "glucose_mg_dl": sugar}, "POST_OP", POSTOP)
    assert a.risk == risk
    if risk != "GREEN":
        assert a.district_flags and "Repeat finger-prick sugar in 1 hour" in a.pending_labs


def test_severe_bp_and_low_hb(godavari):
    a = e.assess({**NORMAL, "glucose_mg_dl": 150, "hb_g_dl": 10.5, "systolic_bp": 188, "diastolic_bp": 112}, "POST_OP", POSTOP)
    assert a.risk == "AMBER" and any("Severe hypertension" in r for r in a.reasons)
    a = e.assess({**NORMAL, "glucose_mg_dl": 150, "hb_g_dl": 6.8}, "POST_OP", POSTOP)
    assert a.risk == "RED" and any("Low haemoglobin 6.8" in r for r in a.reasons)


def test_haemoglobin_is_post_op_only(godavari):
    assert "hb_g_dl" in e.missing_fields("POST_OP", NORMAL)
    assert "hb_g_dl" not in e.missing_fields("CASUALTY", NORMAL) and "glucose_mg_dl" in e.missing_fields("CASUALTY", NORMAL)


# ------------------------------------------------------------------ API and the full round

def test_set_profile_by_rule_without_claude(client):
    r = client.post("/api/district-profile", json={"district": "East Godavari"}).json()
    p = r["profile"]
    assert p["chosen_by"] == "rule" and p["district"] == "East Godavari"
    assert {c["check"] for c in p["checks"]} == {"glucose", "hypertension", "haemoglobin"}
    assert p["figures"]["sugar_m"] == {"label": dp.data()["fields"]["sugar_m"], "value": 27.6, "india": 15.6, "ratio": 1.77}
    assert client.get("/api/district-profile").json()["profile"]["district"] == "East Godavari"
    assert db.get_setting("district_profile")  # survives a restart
    assert client.post("/api/district-profile", json={"district": "Atlantis"}).status_code == 404


def test_district_round_alerts_the_senior_resident(client):
    client.post("/api/district-profile", json={"district": "East Godavari", "use_claude": False})
    dp.set_active(dp.build(dp.find_district("East Godavari"),
                           [{"check": "glucose", "wards": ["POST_OP"], "why": "test"}], "rule"))
    s = e.DEMO_SCRIPTS["P-19"]
    out = [turn(client, t) for t in s["turns"]]
    assert out[1]["status"] == "need_more" and "bedside blood sugar" in out[1]["talkback"]
    assert out[2]["status"] == "awaiting_confirm" and out[2]["assessment"]["risk"] == "AMBER"
    assert "high blood sugar 236 mg/dl" in out[2]["talkback"]
    assert out[3]["status"] == "confirmed" and out[3]["escalation_id"]
    esc = client.get("/api/escalations?bed_id=P-19").json()[0]
    assert esc["severity"] == "AMBER" and esc["level"] == "senior_resident"
    assert "High blood sugar 236 mg/dl (target 140–180)" in esc["trigger_reason"]


def test_p19_demo_is_green_without_a_profile(client):
    s = e.DEMO_SCRIPTS["P-19"]
    out = [turn(client, t) for t in s["turns"]]
    assert out[-1]["status"] == "confirmed" and not out[-1].get("escalation_id")


class _Out:
    def __init__(self, parsed):
        self.parsed_output, self.stop_reason = parsed, "end_turn"
        self.usage = type("U", (), {"input_tokens": 500, "output_tokens": 80})()


class _FakeClaude:
    def __init__(self):
        self.sent = []
        self.messages = self

    def parse(self, **kw):
        self.sent.append(kw)
        return _Out(llm.DistrictChecks(checks=[llm.DistrictCheck(check="glucose", wards=["POST_OP", "CASUALTY"],
                                                                 why="Men 27.6% vs India 15.6%.")]))


def test_claude_chooses_from_figures_only(client, monkeypatch):
    fake = _FakeClaude()
    monkeypatch.setattr(llm, "check_key", lambda key: {"ok": True})
    monkeypatch.setattr(llm, "_get_client", lambda: fake)
    client.post("/api/config/claude-key", json={"api_key": "test-key-not-real-0000"})
    p = client.post("/api/district-profile", json={"district": "East Godavari"}).json()["profile"]
    assert p["chosen_by"] == "claude" and [c["check"] for c in p["checks"]] == ["glucose"]
    sent = fake.sent[0]["messages"][0]["content"]
    assert "East Godavari" in sent and "27.6" in sent
    assert "Kavita" not in sent and "P-22" not in sent  # no patient data

"""Claude-in-the-loop helpers, with a fake Claude client: no key and no network are needed.

Checks the privacy gate (what is sent), that Claude's values are checked against what was said, that the
rules win, that a failure falls back to the rules, and the teaching-notes library.
"""
import json
import os
import tempfile
from types import SimpleNamespace

import pytest

if "DATABASE_PATH" not in os.environ:
    os.environ["DATABASE_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("CLAUDE_MODEL", None)

from fastapi.testclient import TestClient  # noqa: E402

from app import llm_service as llm  # noqa: E402
from app.main import app  # noqa: E402

FAKE_KEY = "test-key-not-real-0000"


class FakeClaude:
    """Stands in for anthropic.Anthropic: returns queued answers and records every request."""

    def __init__(self):
        self.answers, self.requests = [], []
        self.messages = self

    def parse(self, **kw):
        self.requests.append(kw)
        if not self.answers:
            raise AssertionError("Claude was called but no answer was queued")
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return SimpleNamespace(stop_reason="end_turn", parsed_output=a,
                               usage=SimpleNamespace(input_tokens=120, output_tokens=40))

    def sent(self, i=-1):
        return json.loads(self.requests[i]["messages"][0]["content"])


@pytest.fixture()
def client():
    with TestClient(app) as c:
        c.post("/api/demo/reset")
        yield c
    llm.set_runtime_key(None)


@pytest.fixture(autouse=True)
def no_key_check(monkeypatch):
    monkeypatch.setattr(llm, "check_key", lambda key: {"ok": True})


@pytest.fixture()
def claude(client, monkeypatch):
    fake = FakeClaude()
    monkeypatch.setattr(llm, "_get_client", lambda: fake)
    client.post("/api/config/claude-key", json={"api_key": FAKE_KEY})
    return fake


def turn(c, text, bed="C-14", mode="CASUALTY"):
    return c.post("/api/rounds/turn", json={"bed_id": bed, "scenario_mode": mode, "transcript": text}).json()


def reading(field, value, evidence, action="set"):
    return llm.Reading(field=field, action=action, value=value, evidence=evidence)


# ------------------------------------------------------------------ zero-key

def test_without_a_key_the_app_runs_on_the_rules_and_sends_nothing(client, monkeypatch):
    monkeypatch.setattr(llm, "_get_client", lambda: pytest.fail("Claude must not be called without a key"))
    s = client.get("/api/config/status").json()
    assert s["claude_configured"] is False and s["claude_model"] == "claude-haiku-5-5"
    r = turn(client, "monitor reads 110 beats")
    assert r["status"] == "no_fields" and r.get("ai") is None
    assert turn(client, "why is bed P-22 red")["status"] == "explain"
    assert client.get("/api/claude/sent").json() == [] or all(not x["ok"] for x in client.get("/api/claude/sent").json())


def test_key_is_never_returned_and_reset_removes_it(client):
    s = client.post("/api/config/claude-key", json={"api_key": FAKE_KEY}).json()
    assert s["claude_configured"] and s["claude_key_source"] == "settings" and FAKE_KEY not in json.dumps(s)
    client.post("/api/demo/reset")
    assert client.get("/api/config/status").json()["claude_configured"] is False


# ------------------------------------------------------------------ privacy gate

def test_scrub_removes_names_beds_ids_and_dates():
    t = llm.scrub("Mr Ramesh Kumar on bed C-14, UHID 1234567, operated 12/03/2026, pulse 110", ["Ramesh Kumar"])
    for bad in ("Ramesh", "Kumar", "C-14", "1234567", "12/03/2026"):
        assert bad not in t
    assert "pulse 110" in t


def test_gate_refuses_a_payload_that_still_identifies_the_patient():
    with pytest.raises(llm.PrivacyBlocked):
        llm.check_clean({"sentence": "Ramesh pulse 110"}, ["Ramesh Kumar"])
    with pytest.raises(llm.PrivacyBlocked):
        llm.check_clean({"sentence": "bed P-22 pulse 110"})
    llm.check_clean({"sentence": "pulse 110", "age_band": "50-59"}, ["Ramesh Kumar"])


# ------------------------------------------------------------------ 1. reading what the rules missed

def test_claude_reads_a_value_the_rules_missed_and_only_deidentified_text_is_sent(client, claude):
    claude.answers.append(llm.Extraction(readings=[reading("pulse_rate", "110", "monitor reads 110 beats")]))
    r = turn(client, "Ramesh on bed C-14, monitor reads 110 beats")
    assert r["status"] == "need_more" and r["fields"]["pulse_rate"] == 110
    assert r["ai"]["used"] and r["ai"]["fields"] == {"pulse_rate": 110}
    assert r["talkback"].startswith("AI assisted with pulse.")
    sent = claude.sent()
    assert "Ramesh" not in json.dumps(sent) and "C-14" not in json.dumps(sent)
    assert sent["sentence"] == "the patient on , monitor reads 110 beats" or "monitor reads 110 beats" in sent["sentence"]
    assert claude.requests[-1]["model"] == "claude-haiku-5-5"
    assert r["ai"]["request"]["sent"] == sent  # the screen shows exactly what left the server


def test_a_value_whose_quote_is_not_in_the_sentence_is_dropped(client, claude):
    claude.answers.append(llm.Extraction(readings=[reading("spo2_percent", "94", "sats 94"),
                                                   reading("pulse_rate", "120", "monitor reads 110")]))
    r = turn(client, "monitor reads 110 beats")
    assert r["status"] == "no_fields"
    assert len(r["ai"]["dropped"]) == 2 and not r["ai"]["used"]


def test_rules_win_over_claude(client, claude):
    claude.answers.append(llm.Extraction(readings=[reading("pulse_rate", "120", "monitor reads 120")]))
    r = turn(client, "pulse 104, monitor reads 120")
    assert r["fields"]["pulse_rate"] == 104 and not r["ai"]["used"]


def test_claude_values_get_the_same_range_checks(client, claude):
    claude.answers.append(llm.Extraction(readings=[reading("spo2_percent", "9", "saturating 9")]))
    r = turn(client, "he is saturating 9 on the monitor")
    assert r["status"] == "rejected" and r["errors"][0]["field"] == "spo2_percent"


def test_claude_is_not_asked_when_the_rules_read_everything(client, claude):
    r = turn(client, "RR 20 sats 95")
    assert r["status"] == "need_more" and not claude.requests


def test_a_failed_call_falls_back_to_the_rules_silently(client, claude):
    claude.answers.append(RuntimeError("network down"))
    r = turn(client, "monitor reads 110 beats")
    assert r["status"] == "no_fields" and r["ai"]["request"]["ok"] is False


# ------------------------------------------------------------------ 2. corrections

def test_scratch_the_temperature(client, claude):
    r = turn(client, "RR 20, sats 95 on room air, BP 120 by 80, pulse 90, temperature 38.2, alert")
    assert r["fields"]["temperature_c"] == 38.2
    claude.answers.append(llm.Extraction(readings=[reading("temperature_c", "", "scratch the temperature", "clear")]))
    r = turn(client, "scratch the temperature")
    assert "temperature_c" not in r["fields"] and "temperature_c" in r["missing"] and r["ai"]["cleared"] == ["temperature_c"]


# ------------------------------------------------------------------ 3. explain

def test_explain_words_the_rule_result_and_never_changes_it(client, claude):
    claude.answers.append(llm.Explanation(spoken="Urine output is low and the drain is high.",
                                          on_screen=["Low urine output", "High drain output"]))
    board = client.get("/api/beds/C-08").json()["bed"]["risk_level"]
    r = turn(client, "why is bed C-08 amber", bed="P-22", mode="POST_OP")
    assert r["status"] == "explain" and r["bed_id"] == "C-08" and r["risk"] == board
    assert r["talkback"].startswith(f"Bed C-08 is {board}. ") and r["ai"]["used"]
    sent = json.dumps(claude.sent())
    assert "C-08" not in sent and "patient_name" not in sent and claude.sent()["result"]["risk"] == board
    assert claude.sent()["patient"]["age_band"].endswith("9")  # an age band, never the exact age


# ------------------------------------------------------------------ 4. teaching notes

def test_builtin_note_keeps_citations_out_of_the_spoken_text(client):
    r = client.get("/api/beds/P-08/briefing").json()
    assert "ISGPS" not in r["teaching_note"] and "ISGPS" not in r["talkback"]
    assert any("ISGPS 2016" in s for s in r["teaching_sources"]) and r["teaching_status"] == "reviewed"


def test_new_operation_is_drafted_once_then_reused_and_survives_reset(client, claude):
    claude.answers.append(llm.TeachingNote(
        topic="Thyroidectomy", display_name="Thyroidectomy", ward="POST_OP",
        note="After a thyroidectomy, watch the neck for a haematoma that can block the airway (ATA 2015). "
             "Ask about tingling around the mouth, a sign of low calcium.",
        sources=["American Thyroid Association 2015"]))
    r = client.post("/api/teaching-notes/lookup", json={"topic": "Total thyroidectomy", "stage": "day 0-1"}).json()
    assert r["teaching_origin"] == "claude" and r["teaching_status"] == "draft"
    assert "2015" not in r["teaching_note"] and r["teaching_sources"] == ["American Thyroid Association 2015"]
    assert claude.sent() == {"asked_about": "Total thyroidectomy", "ward": "unknown", "stage": "day 0-1"}
    n_calls = len(claude.requests)
    client.post("/api/demo/reset")  # also removes the key: the library must answer on its own
    r2 = client.post("/api/teaching-notes/lookup", json={"topic": "total thyroidectomy", "stage": "day 0-1"}).json()
    assert r2["teaching_note"] == r["teaching_note"] and r2["ai"] is None and len(claude.requests) == n_calls
    nid = r2["teaching_note_id"]
    rv = client.post(f"/api/teaching-notes/{nid}/review", json={"status": "reviewed", "reviewer": "Dr Test"}).json()
    assert rv["status"] == "reviewed" and rv["reviewed_by"] == "Dr Test"
    exported = client.get("/api/teaching-notes/export").json()["teaching_notes"]
    assert any(n["topic"] == "thyroidectomy" and n["status"] == "reviewed" for n in exported)


def test_a_note_with_a_drug_dose_is_refused(client, claude):
    claude.answers.append(llm.TeachingNote(topic="tonsillectomy", display_name="Tonsillectomy", ward="POST_OP",
                                           note="Give paracetamol 15 mg/kg for pain and watch for bleeding.",
                                           sources=[]))
    r = client.post("/api/teaching-notes/lookup", json={"topic": "tonsillectomy"}).json()
    assert r["teaching_note"] is None and "dose" in r["ai"]["error"]


def test_a_key_anthropic_rejects_is_not_kept(client, monkeypatch):
    monkeypatch.setattr(llm, "check_key", lambda key: {"ok": False, "rejected": True, "message": "Anthropic rejected this key."})
    r = client.post("/api/config/claude-key", json={"api_key": FAKE_KEY})
    assert r.status_code == 400 and "rejected" in r.json()["detail"]
    assert client.get("/api/config/status").json()["claude_configured"] is False


def test_pasted_quotes_are_stripped_from_the_key():
    assert llm._real(' "test-key-not-real" ') == "test-key-not-real"

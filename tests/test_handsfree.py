"""Hands-free mode and installable-app plumbing: routes, config flag, and the zero-download fallback.

Run:  docker compose run --rm wardguard pytest -q
"""
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402

client = TestClient(main.app)


def test_manifest_is_installable():
    r = client.get("/manifest.webmanifest")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/manifest+json")
    m = json.loads(r.text)
    assert m["display"] == "standalone" and m["start_url"] == "/"
    sizes = {i["sizes"] for i in m["icons"]}
    assert {"192x192", "512x512"} <= sizes
    for icon in m["icons"]:
        png = client.get(icon["src"])
        assert png.status_code == 200 and png.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_service_worker_served_from_root_and_never_caches_api():
    r = client.get("/sw.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert r.headers["cache-control"] == "no-cache"
    assert "'/api/'" in r.text  # API responses are excluded from the cache: patient data stays live


def test_page_links_manifest_and_handsfree():
    html = client.get("/").text
    assert 'rel="manifest"' in html and 'id="hfBtn"' in html and "/static/handsfree.js" in html
    assert client.get("/static/handsfree.js").status_code == 200


def test_config_reports_handsfree_ready_flag(tmp_path, monkeypatch):
    assert isinstance(client.get("/api/config/status").json()["handsfree_ready"], bool)
    # with no wake-word files (download failed at build time) the app still starts and says so
    monkeypatch.setattr(main, "STATIC", tmp_path)
    assert client.get("/api/config/status").json()["handsfree_ready"] is False


def test_fetch_script_pins_checksums():
    src = open(os.path.join(os.path.dirname(__file__), "..", "scripts", "fetch_wakeword.py")).read()
    assert src.count("sha") >= 3 and "return 0" in src  # verified downloads; never fails the build


def test_handsfree_uses_hey_wardy_and_ends_on_a_pause():
    js = (Path(__file__).resolve().parent.parent / "app" / "static" / "handsfree.js").read_text()
    assert "Hey Wardy" in js and "Hey Ward Guard" not in js
    assert "DONE_GRAMMAR" not in js and "doneRec" not in js  # no end-of-turn word
    assert "endSilence: 2000" in js


def test_sarvam_call_is_retried_once_when_the_connection_drops(monkeypatch):
    import asyncio
    import httpx
    from app import voice_service as v
    calls = []

    async def flaky_post(self, url, **kw):
        calls.append(url)
        if len(calls) == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200, json={"transcript": "pulse 110", "language_code": "en-IN"})

    monkeypatch.setattr(httpx.AsyncClient, "post", flaky_post)
    monkeypatch.setattr(v, "api_key", lambda: "test-key-not-real")
    real_sleep = asyncio.sleep
    monkeypatch.setattr(v.asyncio, "sleep", lambda s: real_sleep(0))
    r = asyncio.run(v.speech_to_text(b"not a wav", "turn.wav", "audio/wav", "en-IN"))
    assert r["status"] == "ok" and r["transcript"] == "pulse 110" and len(calls) == 2


def test_barge_in_acts_on_the_partial_wake_phrase_while_speaking():
    # While WardGuard talks, a final Vosk result only arrives after the speech ends, so barge-in must
    # listen to partial results ("Hey Wardy, stop" cuts the reply mid-sentence)
    js = (Path(__file__).resolve().parent.parent / "app" / "static" / "handsfree.js").read_text()
    assert "rec.on('partialresult'" in js
    assert "if (HF.state !== 'speaking' || !text) return;" in js

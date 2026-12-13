"""Sarvam AI client: saaras STT (translate mode), bulbul TTS, Sarvam Translate.

Design rules
  * The key lives only on the server (env var or runtime setting) and is never
    returned to the browser.
  * No key -> every call returns {"status": "key_not_set", ...} (HTTP 200), and
    the browser falls back to its own speech engine.
  * Sarvam has renamed models and parameters between releases, so each call
    tries the configured model and then a known fallback.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import wave
from array import array
from typing import Dict, List, Optional, Tuple

import httpx

log = logging.getLogger("wardguard.sarvam")
BASE = "https://api.sarvam.ai"
# Documented defaults (docs.sarvam.ai, Nov 2026). Speakers are model-specific: a v3 name is a 400 on v4-flash.
DEFAULT_SPEAKER = {"bulbul:v4-flash": "shubh_enhi_ads", "bulbul:v3": "shubh"}
KEY_NOT_SET = {"status": "key_not_set", "message": "Sarvam API key not set — using local browser voice fallback."}

STT_KEYTERMS = ["NEWS2", "qSOFA", "GCS", "SpO2", "room air", "guarding", "rigidity", "distension", "free fluid",
                "clammy", "DVT", "calf swelling", "NG tube", "drain output", "oliguria", "AKI", "ISBAR", "confirm"]

# Languages Sarvam accepts as BCP-47 codes. Hinglish is spoken back in Hindi.
SARVAM_LANGS = {"en-IN", "hi-IN", "kn-IN", "ta-IN", "te-IN", "mr-IN", "bn-IN", "gu-IN", "ml-IN", "pa-IN", "od-IN"}

_runtime_key: Optional[str] = None


def real_secret(value: Optional[str]) -> Optional[str]:
    """Treat empty values and .env.example placeholders (e.g. 'your_sarvam_api_key_here') as 'key not set',
    so a judge who copies .env.example unchanged still gets clean zero-key mode."""
    v = (value or "").strip()
    if not v or v.lower().startswith(("your_", "your-", "<", "changeme", "xxx")) or v.lower().endswith("_here"):
        return None
    return v


def set_runtime_key(key: Optional[str]) -> None:
    global _runtime_key
    _runtime_key = real_secret(key)


def api_key() -> Optional[str]:
    return _runtime_key or real_secret(os.environ.get("SARVAM_API_KEY"))


def key_source() -> Optional[str]:
    if _runtime_key:
        return "runtime"
    return "env" if real_secret(os.environ.get("SARVAM_API_KEY")) else None


def stt_model() -> str:
    return os.environ.get("SARVAM_STT_MODEL") or "saaras:v4"


def tts_model() -> str:
    return os.environ.get("SARVAM_TTS_MODEL") or "bulbul:v4-flash"


def translate_model() -> str:
    return os.environ.get("SARVAM_TRANSLATE_MODEL") or "sarvam-translate:v1"


def tts_lang(language: str) -> str:
    return "hi-IN" if language == "codemix" else language if language in SARVAM_LANGS else "en-IN"


def _headers(key: str) -> Dict[str, str]:
    return {"api-subscription-key": key}


def _err(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        msg = body.get("error", {}).get("message") if isinstance(body.get("error"), dict) else body.get("message") or body
    except Exception:
        msg = resp.text[:200]
    return f"HTTP {resp.status_code}: {msg}"


# Sarvam's real-time STT rejects audio longer than 30 s, so longer turns are cut into pieces.
STT_MAX_SECONDS = 25
STT_SEARCH_SECONDS = 5  # look for a pause in the last 5 s before each cut


def split_wav(audio: bytes, max_seconds: int = STT_MAX_SECONDS, search_seconds: int = STT_SEARCH_SECONDS) -> List[bytes]:
    """Split a 16-bit PCM WAV into pieces of at most max_seconds, cutting at the quietest
    100 ms in the search window so words are not chopped in half. Non-WAV audio and short
    clips are returned unchanged as a single piece."""
    try:
        with wave.open(io.BytesIO(audio)) as w:
            rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return [audio]
    total = len(frames) // (ch * width)
    limit = rate * max_seconds
    if total <= limit or width != 2:
        return [audio]
    samples = array("h", frames)
    if ch > 1:
        samples = samples[::ch]
        ch = 1
    win = max(1, rate // 10)
    cuts, start = [], 0
    while total - start > limit:
        lo, hi = start + limit - rate * search_seconds, start + limit
        best, best_energy = hi, None
        for i in range(lo, hi - win + 1, win):
            e = sum(abs(x) for x in samples[i:i + win])
            if best_energy is None or e < best_energy:
                best, best_energy = i + win // 2, e
        cuts.append((start, best))
        start = best
    cuts.append((start, total))
    out = []
    for a, b in cuts:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(samples[a:b].tobytes())
        out.append(buf.getvalue())
    return out


_TRANSIENT = (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError, httpx.ConnectError, httpx.PoolTimeout)


async def _post(client: httpx.AsyncClient, url: str, **kw) -> httpx.Response:
    """POST with one retry when Sarvam drops the connection ("server disconnected without sending a
    response"). That happens on a reused keep-alive connection the server has already closed; the
    retry goes out on a fresh connection, so a ward round does not lose the turn."""
    try:
        return await client.post(url, **kw)
    except _TRANSIENT as exc:
        log.warning("Sarvam %s: %s: %s. Retrying once.", url.rsplit("/", 1)[-1], exc.__class__.__name__, exc)
        await asyncio.sleep(0.4)
        async with httpx.AsyncClient(timeout=client.timeout) as fresh:
            return await fresh.post(url, **kw)


async def speech_to_text(audio: bytes, filename: str, content_type: str, language: str) -> Dict:
    key = api_key()
    if not key:
        return dict(KEY_NOT_SET)
    pieces = split_wav(audio)
    texts, result = [], {}
    async with httpx.AsyncClient(timeout=30) as client:
        for piece in pieces:
            result = await _stt_one(client, key, piece, filename, content_type, language)
            if result["status"] != "ok":
                return result
            texts.append(result["transcript"].strip())
    result["transcript"] = " ".join(t for t in texts if t)
    result["pieces"] = len(pieces)
    return result


async def _stt_one(client: httpx.AsyncClient, key: str, audio: bytes, filename: str, content_type: str, language: str) -> Dict:
    models = list(dict.fromkeys([stt_model(), "saaras:v3"]))
    last = ""
    for model in models:
        # translate mode returns English whatever was spoken. Doctors code-mix, so let Sarvam
        # auto-detect ("unknown") unless a specific Indian language is selected in the UI.
        base = {"model": model, "mode": "translate",
                "language_code": language if language in SARVAM_LANGS and language != "en-IN" else "unknown"}
        # keyterms (saaras:v4 only) boosts clinical vocabulary; retry without it if the API rejects it.
        extras = [{"keyterms": json.dumps(STT_KEYTERMS)}, {}] if model.startswith("saaras:v4") else [{}]
        for extra in extras:
            try:
                r = await _post(client, f"{BASE}/speech-to-text", headers=_headers(key),
                                data={**base, **extra}, files={"file": (filename, audio, content_type)})
            except _TRANSIENT as exc:  # Sarvam hung up on this variant: try the next one
                last = f"connection dropped ({exc.__class__.__name__})"
                log.warning("Sarvam STT %s %s dropped: %s", model, "with keyterms" if extra else "", exc)
                continue
            if r.status_code == 200:
                j = r.json()
                return {"status": "ok", "transcript": j.get("transcript", ""), "model": model,
                        "detected_language": j.get("language_code")}
            last = _err(r)
            log.warning("Sarvam STT %s %s failed: %s", model, "with keyterms" if extra else "", last)
            if r.status_code in (401, 403, 429):
                return {"status": "error", "message": last}
    return {"status": "error", "message": last}


async def translate(text: str, target: str) -> Dict:
    key = api_key()
    if not key:
        return dict(KEY_NOT_SET)
    target = tts_lang(target)
    if target == "en-IN":
        return {"status": "ok", "translated_text": text}
    last = ""
    async with httpx.AsyncClient(timeout=30) as client:
        for model in dict.fromkeys([translate_model(), "mayura:v1"]):
            r = await _post(client, f"{BASE}/translate", headers=_headers(key), json={
                "input": text[:1900], "source_language_code": "en-IN", "target_language_code": target, "model": model})
            if r.status_code == 200:
                return {"status": "ok", "translated_text": r.json().get("translated_text", text), "model": model}
            last = _err(r)
            log.warning("Sarvam Translate %s failed: %s", model, last)
            if r.status_code in (401, 403, 429):
                break
    return {"status": "error", "message": last}


async def text_to_speech(text: str, language: str) -> Dict:
    key = api_key()
    if not key:
        return dict(KEY_NOT_SET)
    lang = tts_lang(language)
    last = ""
    async with httpx.AsyncClient(timeout=30) as client:
        for model, speaker in tts_attempts(tts_model(), os.environ.get("SARVAM_TTS_SPEAKER")):
            body = tts_body(text, lang, model, speaker)
            r = await _post(client, f"{BASE}/text-to-speech", headers=_headers(key), json=body)
            if r.status_code == 200:
                audios = r.json().get("audios") or []
                if audios:
                    return {"status": "ok", "audio_base64": audios[0], "format": "wav", "model": model,
                            "speaker": speaker, "language": lang}
                last = "empty audio"
                continue
            last = _err(r)
            log.warning("Sarvam TTS %s speaker=%s failed: %s", model, speaker, last)
            if r.status_code in (401, 403, 429):
                break
    return {"status": "error", "message": last}


def tts_attempts(model: str, speaker_env: Optional[str]) -> List[Tuple[str, Optional[str]]]:
    """Configured model + speaker first, then that model's documented default speaker, then bulbul:v3."""
    out: List[Tuple[str, Optional[str]]] = []
    if (speaker_env or "").strip():
        out.append((model, speaker_env.strip()))
    out.append((model, DEFAULT_SPEAKER.get(model)))
    out.append(("bulbul:v3", DEFAULT_SPEAKER["bulbul:v3"]))
    return list(dict.fromkeys(out))


def tts_body(text: str, lang: str, model: str, speaker: Optional[str]) -> Dict:
    """Request body as documented: text (<= 2500 chars), language_code (required), model, speaker."""
    body = {"text": text[:2500], "language_code": lang, "model": model}
    if speaker:
        body["speaker"] = speaker
    return body


# ---------------------------------------------------------------------------
# Speech-friendly talkback
#   1. speakable(): rewrite abbreviations the way a doctor says them aloud
#      ("C-14" -> "C 14", "HIS" -> "H I S"), so TTS never says "C minus 14" or "his".
#   2. translate_for_speech(): hide clinical terms and BP values behind tokens
#      (XQ1, XQ2...) during translation, then put them back as English terms,
#      written in Telugu / Hindi script where we have it. Doctors say "guarding",
#      not the literal word for a sentry. If any token is lost, speak English instead.
# ---------------------------------------------------------------------------

import re  # noqa: E402

_SPEAKABLE = [
    (r"\b([CP])-(\d{1,3})\b", r"\1 \2"),
    (r"\b(\d{1,3})-year-old\b", r"\1 year old"),
    (r"≥\s*", "at least "),
    (r"\s*⚠\s*", " Caution: "),
    (r"ml/kg/h\b", "ml per kg per hour"),
    (r"(\d) h\b", r"\1 hour"),
    (r"\bHb\b", "H B"),
    (r"(\d) F\b", r"\1 Fahrenheit"),
    (r"(\d) C\b", r"\1 Celsius"),
    (r"(\d)\s*–\s*(\d)", r"\1 to \2"),
]

# canonical English (spoken form), Telugu, Hindi. Longest patterns first.
_TERMS = [
    (r"6-hour urine output", "6 hour urine output", "6 గంటల యూరిన్ అవుట్‌పుట్", "6 घंटे का यूरिन आउटपुट"),
    (r"SpO2 with oxygen status", "S P O 2 with oxygen status", "ఎస్ పి ఓ టూ, ఆక్సిజన్ స్టేటస్", "एस पी ओ टू, ऑक्सीजन स्टेटस"),
    (r"consciousness level", "consciousness level", "కాన్షియస్‌నెస్ లెవెల్", "कॉन्शियसनेस लेवल"),
    (r"respiratory rate|resp(?:iration)? rate|\bRR\b", "respiratory rate", "రెస్పిరేటరీ రేట్", "रेस्पिरेटरी रेट"),
    (r"blood pressure|\bBP\b", "B P", "బీపీ", "बीपी"),
    (r"temperature|\btemp\b", "temperature", "టెంపరేచర్", "टेम्परेचर"),
    (r"rebound tenderness", "rebound tenderness", "రీబౌండ్ టెండర్‌నెస్", "रिबाउंड टेंडरनेस"),
    (r"free fluid", "free fluid", "ఫ్రీ ఫ్లూయిడ్", "फ्री फ्लूइड"),
    (r"calf swelling", "calf swelling", "కాఫ్ స్వెల్లింగ్", "काफ स्वेलिंग"),
    (r"senior resident", "senior resident", "సీనియర్ రెసిడెంట్", "सीनियर रेज़िडेंट"),
    (r"on room air", "on room air", "రూమ్ ఎయిర్ మీద", "रूम एयर पर"),
    (r"on oxygen", "on oxygen", "ఆక్సిజన్ మీద", "ऑक्सीजन पर"),
    (r"room air", "room air", "రూమ్ ఎయిర్", "रूम एयर"),
    (r"urine output", "urine output", "యూరిన్ అవుట్‌పుట్", "यूरिन आउटपुट"),
    (r"Wells DVT", "Wells D V T", "వెల్స్ డి వి టి", "वेल्स डी वी टी"),
    (r"\bSpO2\b", "S P O 2", "ఎస్ పి ఓ టూ", "एस पी ओ टू"),
    (r"\bNEWS2\b", "NEWS 2", "న్యూస్ టూ", "न्यूज़ टू"),
    (r"\bqSOFA\b", "Q SOFA", "క్యూ సోఫా", "क्यू सोफ़ा"),
    (r"\bDVT\b", "D V T", "డి వి టి", "डी वी टी"),
    (r"\bAKI\b", "A K I", "ఎ కె ఐ", "ए के आई"),
    (r"\bHIS\b", "H I S", "హెచ్ ఐ ఎస్", "एच आई एस"),
    (r"\bISBAR\b", "I S BAR", "ఐ ఎస్ బార్", "आई एस बार"),
    (r"\bNG\b", "N G", "ఎన్ జి", "एन जी"),
    (r"\bguarding\b", "guarding", "గార్డింగ్", "गार्डिंग"),
    (r"\brigidity\b", "rigidity", "రిజిడిటీ", "रिजिडिटी"),
    (r"\bdistension\b", "distension", "డిస్టెన్షన్", "डिस्टेंशन"),
    (r"\bpulse\b", "pulse", "పల్స్", "पल्स"),
    (r"\boxygen\b", "oxygen", "ఆక్సిజన్", "ऑक्सीजन"),
    (r"\bsepsis\b", "sepsis", "సెప్సిస్", "सेप्सिस"),
    (r"\burine\b", "urine", "యూరిన్", "यूरिन"),
    (r"\bdrain\b", "drain", "డ్రెయిన్", "ड्रेन"),
    (r"\bconfirm\b", "confirm", "కన్ఫర్మ్", "कन्फर्म"),
    (r"\bescalate\b", "escalate", "ఎస్కలేట్", "एस्केलेट"),
    (r"\balert\b", "alert", "అలర్ట్", "अलर्ट"),
    (r"\bconfused\b", "confused", "కన్ఫ్యూజ్డ్", "कन्फ्यूज़्ड"),
    (r"\bRED\b", "red", "రెడ్", "रेड"),
    (r"\bAMBER\b", "amber", "యాంబర్", "एम्बर"),
    (r"\bGREEN\b", "green", "గ్రీన్", "ग्रीन"),
    (r"\bml\b", "ml", "ఎం ఎల్", "एम एल"),
    (r"\bFahrenheit\b", "Fahrenheit", "ఫారెన్‌హీట్", "फ़ारेनहाइट"),
    (r"\bCelsius\b", "Celsius", "సెల్సియస్", "सेल्सियस"),
]
_TERMS += [
    # skin, consciousness, hydration: every phrase fmt_vitals / fmt_findings can say
    (r"cold clammy skin", "cold clammy skin", "కోల్డ్ క్లామీ స్కిన్", "कोल्ड क्लैमी स्किन"),
    (r"pale skin", "pale skin", "పేల్ స్కిన్", "पेल स्किन"),
    (r"febrile skin", "febrile skin", "ఫీబ్రైల్ స్కిన్", "फीब्राइल स्किन"),
    (r"warm dry skin", "warm dry skin", "వార్మ్ డ్రై స్కిన్", "वार्म ड्राई स्किन"),
    (r"new confusion", "new confusion", "న్యూ కన్ఫ్యూజన్", "न्यू कन्फ्यूज़न"),
    (r"responds to voice", "responds to voice", "రెస్పాండ్స్ టు వాయిస్", "रिस्पॉन्ड्स टू वॉइस"),
    (r"responds to pain", "responds to pain", "రెస్పాండ్స్ టు పెయిన్", "रिस्पॉन्ड्स टू पेन"),
    (r"\bunresponsive\b", "unresponsive", "అన్‌రెస్పాన్సివ్", "अनरिस्पॉन्सिव"),
    (r"\beuvolemic\b", "euvolemic", "యూవోలెమిక్", "यूवोलेमिक"),
    (r"\bdehydrated\b", "dehydrated", "డీహైడ్రేటెడ్", "डिहाइड्रेटेड"),
    (r"\boverhydrated\b", "overhydrated", "ఓవర్‌హైడ్రేటెడ్", "ओवरहाइड्रेटेड"),
    # vitals and outputs named in missing-value questions and rejections
    (r"room air or oxygen", "room air or oxygen", "రూమ్ ఎయిర్ ఆర్ ఆక్సిజన్", "रूम एयर या ऑक्सीजन"),
    (r"systolic BP", "systolic B P", "సిస్టోలిక్ బీపీ", "सिस्टोलिक बीपी"),
    (r"diastolic BP", "diastolic B P", "డయాస్టోలిక్ బీపీ", "डायस्टोलिक बीपी"),
    (r"\bsystolic\b", "systolic", "సిస్టోలిక్", "सिस्टोलिक"),
    (r"\bdiastolic\b", "diastolic", "డయాస్టోలిక్", "डायस्टोलिक"),
    (r"drain output", "drain output", "డ్రెయిన్ అవుట్‌పుట్", "ड्रेन आउटपुट"),
    (r"NG output", "N G output", "ఎన్ జి అవుట్‌పుట్", "एन जी आउटपुट"),
    (r"\bGCS\b", "G C S", "జి సి ఎస్", "जी सी एस"),
    # scores and escalation wording
    (r"Wells DVT high", "Wells D V T high", "వెల్స్ డి వి టి హై", "वेल्स डी वी टी हाई"),
    (r"AKI flag on", "A K I flag on", "ఎ కె ఐ ఫ్లాగ్ ఆన్", "ए के आई फ्लैग ऑन"),
    (r"\bescalation\b", "escalation", "ఎస్కలేషన్", "एस्केलेशन"),
    # Wells DVT findings (fmt_findings) and the measurement prompt
    (r"[Cc]alf circumference not measured", "calf circumference not measured", "కాఫ్ సర్కంఫరెన్స్ నాట్ మెజర్డ్", "काफ सरकमफरेंस नॉट मेज़र्ड"),
    (r"calf circumference difference", "calf circumference difference", "కాఫ్ సర్కంఫరెన్స్ డిఫరెన్స్", "काफ सरकमफरेंस डिफरेंस"),
    (r"\bcm bigger\b", "centimetres bigger", "సెంటీమీటర్లు ఎక్కువ", "सेंटीमीटर ज़्यादा"),
    (r"\bcalf\b", "calf", "కాఫ్", "काफ"),
    (r"deep-vein tenderness", "deep vein tenderness", "డీప్ వెయిన్ టెండర్‌నెస్", "डीप वेन टेंडरनेस"),
    (r"whole leg swollen", "whole leg swollen", "హోల్ లెగ్ స్వోలెన్", "होल लेग स्वोलन"),
    (r"pitting oedema", "pitting edema", "పిట్టింగ్ ఎడీమా", "पिटिंग एडीमा"),
    (r"collateral veins", "collateral veins", "కొలాటరల్ వెయిన్స్", "कोलैटरल वेन्स"),
    (r"active cancer", "active cancer", "యాక్టివ్ క్యాన్సర్", "एक्टिव कैंसर"),
    (r"paralysis or plaster", "paralysis or plaster", "పెరాలిసిస్ ఆర్ ప్లాస్టర్", "पैरालिसिस या प्लास्टर"),
    (r"\bbedridden\b", "bedridden", "బెడ్‌రిడెన్", "बेडरिडन"),
    (r"previous DVT", "previous D V T", "ప్రీవియస్ డి వి టి", "प्रीवियस डी वी टी"),
    # district-profile checks (district_profile.py)
    (r"bedside blood sugar", "bedside blood sugar", "బెడ్‌సైడ్ బ్లడ్ షుగర్", "बेडसाइड ब्लड शुगर"),
    (r"[Vv]ery high blood sugar", "very high blood sugar", "వెరీ హై బ్లడ్ షుగర్", "वेरी हाई ब्लड शुगर"),
    (r"[Hh]igh blood sugar", "high blood sugar", "హై బ్లడ్ షుగర్", "हाई ब्लड शुगर"),
    (r"blood sugar", "blood sugar", "బ్లడ్ షుగర్", "ब्लड शुगर"),
    (r"\bsugar\b", "sugar", "షుగర్", "शुगर"),
    (r"\b[Hh]ypoglycaemia\b", "hypoglycaemia", "హైపోగ్లైసీమియా", "हाइपोग्लाइसीमिया"),
    (r"[Ss]evere hypertension", "severe hypertension", "సివియర్ హైపర్‌టెన్షన్", "सीवियर हाइपरटेंशन"),
    (r"[Ll]ow haemoglobin", "low haemoglobin", "లో హీమోగ్లోబిన్", "लो हीमोग्लोबिन"),
    (r"\bhaemoglobin\b", "haemoglobin", "హీమోగ్లోబిన్", "हीमोग्लोबिन"),
    (r"\bmg/dl\b", "milligrams per decilitre", "మిల్లీగ్రాములు పర్ డెసిలీటర్", "मिलीग्राम प्रति डेसीलीटर"),
    (r"\bg/dl\b", "grams per decilitre", "గ్రాములు పర్ డెసిలీటర్", "ग्राम प्रति डेसीलीटर"),
    (r"alternative diagnosis likely", "alternative diagnosis likely", "ఆల్టర్నేటివ్ డయాగ్నోసిస్ లైక్లీ", "ऑल्टरनेटिव डायग्नोसिस लाइकली"),
]
# Longest phrase first, so "cold clammy skin" or "systolic BP" is kept whole before "BP" alone is.
_TERMS.sort(key=lambda row: -len(row[1]))
_BP_VALUE = r"\b(\d{2,3}) (?:by|over|/) (\d{2,3})\b"
_BY = {"te-IN": "బై", "hi-IN": "बाय"}
_URINE_6H = {"te-IN": "యూరిన్ {} ఎం ఎల్ 6 గంటల్లో", "hi-IN": "यूरिन {} एम एल 6 घंटे में"}
_TOKEN = "XQ{}"
_TOKEN_NATIVE = "एक्सक्यू|ఎక్స్\u200c?క్యూ"


def speakable(text: str) -> str:
    """English talkback rewritten for the ear: bed IDs, abbreviations, ranges."""
    for pat, rep in _SPEAKABLE:
        text = re.sub(pat, rep, text)
    for pat, en, _te, _hi in _TERMS:
        text = re.sub(pat, en, text, flags=_flags(pat))
    return text


def _flags(pat: str) -> int:
    """Upper-case abbreviations (HIS, RED, BP) match case-sensitively so "his" or "red skin" stay untouched."""
    return 0 if re.sub(r"\\b", "", pat).isupper() else re.I


# English that is clear to a listener but ambiguous to a translator, reworded before translation.
_FOR_TRANSLATION = [
    (r"Say confirm to (escalate and log|log) to HIS\.", r"If this is correct, say confirm. Then I will \1 to HIS."),
]


def protect_terms(text: str, lang: str, keep_terms: Optional[List[str]] = None) -> Tuple[str, Dict[str, str]]:
    """Swap clinical terms and BP values for XQn tokens. Returns (text, token -> spoken form).
    keep_terms: extra phrases kept exactly as written (in English), e.g. a patient's operation, drugs and name."""
    col = {"te-IN": 2, "hi-IN": 3}.get(lang, 1)
    for pat, rep in _FOR_TRANSLATION:
        text = re.sub(pat, rep, text)
    for pat, rep in _SPEAKABLE:
        text = re.sub(pat, rep, text)
    table: Dict[str, str] = {}

    def keep(spoken: str) -> str:
        tok = _TOKEN.format(len(table) + 1)
        table[tok] = spoken
        return f" {tok} "

    # longest first, so "small-bowel resection" is kept whole before "resection" alone
    for term in sorted({t.strip() for t in keep_terms or [] if t and len(t.strip()) > 2}, key=lambda t: -len(t)):
        text = re.sub(rf"(?<![\w-]){re.escape(term)}(?![\w-])", lambda m: keep(speakable(m.group(0))), text, flags=re.I)

    text = re.sub(_BP_VALUE, lambda m: keep(f"{m.group(1)} {_BY.get(lang, 'by')} {m.group(2)}"), text)
    # value + unit phrases stay whole, so the translator cannot split or reorder them
    native = {row[1]: row[col] for row in _TERMS}
    text = re.sub(r"\b(\d{2,3}(?:\.\d+)?) (Fahrenheit|Celsius)\b",
                  lambda m: keep(f"{m.group(1)} {native[m.group(2)]}"), text)
    text = re.sub(r"\burine (\d{1,4}) ml in 6 hours\b",
                  lambda m: keep(_URINE_6H.get(lang, "urine {} ml in 6 hours").format(m.group(1))), text)
    text = re.sub(r"\b(\d{1,4}) ml\b", lambda m: keep(f"{m.group(1)} {native['ml']}"), text)
    text = re.sub(r"\b(RED|AMBER) escalation\b", lambda m: keep(f"{native[m.group(1).lower()]} {native['escalation']}"), text)
    for row in _TERMS:
        pat, spoken = row[0], row[col]
        text = re.sub(pat, lambda _m, s=spoken: keep(s), text, flags=_flags(pat))
    return re.sub(r"\s+", " ", text).strip(), table


def restore_terms(translated: str, table: Dict[str, str]) -> Optional[str]:
    """Put the clinical terms back. None if the translator lost or altered any token."""
    out = translated
    for tok in sorted(table, key=lambda t: -int(t[2:])):  # XQ12 before XQ1
        # the translator sometimes writes the token in the target script (एक्सक्यू3, ఎక్స్‌క్యూ3)
        pat = rf"(?:XQ|{_TOKEN_NATIVE})\s?{tok[2:]}(?!\d)"
        if len(re.findall(pat, out)) != 1:
            return None
        out = re.sub(pat, table[tok], out)
    return re.sub(r"\s+([,.।])", r"\1", re.sub(r"\s+", " ", out)).strip()


def split_sentences(text: str, limit: int = 900) -> List[str]:
    """Pieces of at most about `limit` characters, cut after a full stop, so a long briefing fits the translator."""
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.?!])\s+", text):
        if cur and len(cur) + 1 + len(sent) > limit:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    return parts + ([cur] if cur else [])


async def translate_for_speech(text: str, target: str, keep_terms: Optional[List[str]] = None) -> Dict:
    """Translate talkback for TTS, keeping clinical terms in English sounds."""
    lang = tts_lang(target)
    if lang == "en-IN":
        return {"status": "ok", "translated_text": speakable(text), "protected": 0}
    masked, table = protect_terms(text, lang, keep_terms)
    pieces = []
    for part in split_sentences(masked):
        tr = await translate(part, lang)
        if tr.get("status") != "ok":
            return tr
        pieces.append(tr["translated_text"])
    tr = {**tr, "translated_text": " ".join(pieces)}
    restored = restore_terms(tr["translated_text"], table)
    if restored is None:
        log.warning("Sarvam Translate altered a protected term; speaking English instead")
        return {"status": "ok", "translated_text": speakable(text), "fallback": "english", "language": "en-IN"}
    return {"status": "ok", "translated_text": restored, "protected": len(table), "model": tr.get("model")}

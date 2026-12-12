"""AMBER / RED alerts on WhatsApp.

Three ways out, picked automatically, first one set up wins:
  * WhatsApp Cloud API (Meta, official): WHATSAPP_TOKEN and WHATSAPP_PHONE_NUMBER_ID. Free-form text reaches a
    doctor who has messaged the WardGuard number in the last 24 hours (WhatsApp's customer-service window).
    Outside it, WhatsApp only delivers approved templates: set WHATSAPP_TEMPLATE to a utility template whose
    body takes {{1}} bed, {{2}} severity, {{3}} reason, and it is sent instead.
  * Twilio WhatsApp: when TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN and TWILIO_WHATSAPP_FROM are set (in .env or
    pasted in Settings, memory only), the alert is sent the moment the round is confirmed, with no tap.
  * Link (zero keys): a wa.me link with the message already written. One tap opens WhatsApp on the phone or
    WhatsApp Web, addressed to the on-call number, ready to send.

Privacy: the message carries the bed, initials, age and sex, never the full name. The full record stays in
the app. Numbers and Twilio credentials are kept in server memory only unless they come from .env.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional
from urllib.parse import quote

import httpx

log = logging.getLogger("wardguard.whatsapp")

_runtime: Dict[str, Optional[str]] = {}
_sent: Dict[int, Dict] = {}  # escalation_id -> last send result (this process only; the audit log keeps it)
_lock = threading.Lock()

ROLES = {"senior_resident": "senior resident", "consultant": "consultant"}
_ENV = {"senior_resident": "WHATSAPP_SENIOR", "consultant": "WHATSAPP_CONSULTANT", "sid": "TWILIO_ACCOUNT_SID",
        "token": "TWILIO_AUTH_TOKEN", "from": "TWILIO_WHATSAPP_FROM", "meta_token": "WHATSAPP_TOKEN",
        "meta_phone_id": "WHATSAPP_PHONE_NUMBER_ID", "meta_template": "WHATSAPP_TEMPLATE",
        "meta_template_lang": "WHATSAPP_TEMPLATE_LANG", "meta_version": "WHATSAPP_API_VERSION",
        "verify_token": "WHATSAPP_VERIFY_TOKEN", "app_secret": "WHATSAPP_APP_SECRET"}
OUTSIDE_WINDOW = 131047  # WhatsApp: more than 24 hours since the person last messaged this number


def _real(v: Optional[str]) -> Optional[str]:
    v = (v or "").strip()
    return None if not v or "your_" in v or v.endswith("_here") else v


def _get(key: str) -> Optional[str]:
    return _real(_runtime.get(key)) or _real(os.environ.get(_ENV[key]))


def clean_number(n: Optional[str]) -> Optional[str]:
    """'+91 98765-43210' -> '919876543210'. A 10-digit Indian mobile gets 91 in front."""
    digits = re.sub(r"\D", "", n or "")
    if len(digits) == 10 and digits[0] in "6789":
        digits = "91" + digits
    return digits if 10 <= len(digits) <= 15 else None


def configure(senior: Optional[str] = None, consultant: Optional[str] = None, sid: Optional[str] = None,
              token: Optional[str] = None, sender: Optional[str] = None, meta_token: Optional[str] = None,
              meta_phone_id: Optional[str] = None, meta_template: Optional[str] = None) -> None:
    with _lock:
        for key, val in (("senior_resident", senior), ("consultant", consultant), ("sid", sid), ("token", token),
                         ("from", sender), ("meta_token", meta_token), ("meta_phone_id", meta_phone_id),
                         ("meta_template", meta_template)):
            if val is not None:
                _runtime[key] = val.strip() or None


def reset() -> None:
    """Demo reset: forget what was sent. The on-call numbers and Twilio setup are kept."""
    with _lock:
        _sent.clear()


def number_for(role: str) -> Optional[str]:
    return clean_number(_get(role))


def twilio_ready() -> bool:
    return bool(_get("sid") and _get("token") and clean_number(_get("from")))


def meta_ready() -> bool:
    return bool(_get("meta_token") and re.fullmatch(r"\d{6,20}", _get("meta_phone_id") or ""))


def provider() -> str:
    """'meta', 'twilio' or 'link': how an alert leaves the app."""
    return "meta" if meta_ready() else "twilio" if twilio_ready() else "link"


def auto_ready() -> bool:
    return provider() != "link"


def mask(n: Optional[str]) -> Optional[str]:
    return f"+{n[:2]} ••••• {n[-4:]}" if n else None


def status() -> Dict:
    return {"whatsapp_mode": provider(), "whatsapp_template": _get("meta_template") if meta_ready() else None,
            "whatsapp_senior": mask(number_for("senior_resident")),
            "whatsapp_consultant": mask(number_for("consultant"))}


def initials(name: str) -> str:
    return ".".join(p[0].upper() for p in (name or "").split() if p) + "." if name else "patient"


def message(esc: Dict, bed: Dict) -> str:
    """The WhatsApp text: ISBAR, short, with the patient's name reduced to initials."""
    isbar = dict(esc["isbar_payload"])
    name = bed.get("patient_name") or ""
    if name:
        isbar = {k: v.replace(name, initials(name)) for k, v in isbar.items()}
    role = esc.get("level") or "senior_resident"
    dot = "🔴" if esc["severity"] == "RED" else "🟠"
    review = "review within 30 min" if esc["severity"] == "RED" else "review within 1 hour"
    if role == "consultant":
        review = "consultant review now"
    lines = [f"{dot} *WardGuard {esc['severity']} alert* · Bed {esc['bed_id']}",
             f"For: {ROLES.get(role, role)} · {review}", ""]
    lines += [f"*{k}* {v}" for k, v in isbar.items()]
    if esc.get("pending_labs"):
        lines += ["", "Pending: " + ", ".join(esc["pending_labs"])]
    if esc.get("escalates_at"):
        lines += ["", f"Not acknowledged by {esc['escalates_at'][11:16]} UTC: goes to the consultant."]
    lines += [f"Reply *ACK {esc['bed_id']}* to acknowledge, or say \"acknowledge {esc['bed_id']}\" in WardGuard. "
              f"Alert #{esc['escalation_id']}."]
    return "\n".join(lines)


def link(text: str, number: Optional[str]) -> str:
    return f"https://wa.me/{number or ''}?text={quote(text)}"


def compose(esc: Dict, bed: Dict) -> Dict:
    role = esc.get("level") or "senior_resident"
    number = number_for(role)
    text = message(esc, bed)
    return {"escalation_id": esc["escalation_id"], "to_role": ROLES.get(role, role), "to": mask(number),
            "text": text, "link": link(text, number), "mode": provider() if number else "link",
            "last_send": _sent.get(esc["escalation_id"])}


def send(esc: Dict, bed: Dict) -> Dict:
    """Send through Twilio when it is set up and the on-call number is known; otherwise return the link.
    Never raises: a failed send is reported, and the link is always there as the fallback."""
    out = compose(esc, bed)
    number = number_for(esc.get("level") or "senior_resident")
    if number and provider() == "meta":
        result = _send_meta(out, esc, number)
        result["at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        _sent[esc["escalation_id"]] = result
        out["result"], out["last_send"] = result, result
        return out
    if not (twilio_ready() and number):
        out["result"] = {"status": "link", "detail": ("Tap to open WhatsApp with the message ready."
                                                      if number else "Tap to open WhatsApp and pick who to send it to.")}
        return out
    sid, token, sender = _get("sid"), _get("token"), clean_number(_get("from"))
    try:
        r = httpx.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json", auth=(sid, token), timeout=8,
                       data={"From": f"whatsapp:+{sender}", "To": f"whatsapp:+{number}", "Body": out["text"]})
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code < 300:
            result = {"status": "sent", "detail": f"Sent on WhatsApp to the {out['to_role']} ({mask(number)}).",
                      "message_sid": body.get("sid")}
        else:
            result = {"status": "failed", "detail": f"WhatsApp send failed: {body.get('message') or r.status_code}. "
                                                    "Use the link instead."}
    except Exception as exc:  # network down at the venue, etc.
        log.warning("WhatsApp send failed: %s", exc)
        result = {"status": "failed", "detail": "WhatsApp send failed: no connection to Twilio. Use the link instead."}
    result["at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    _sent[esc["escalation_id"]] = result
    out["result"], out["last_send"] = result, result
    return out


def _meta_post(body: Dict) -> httpx.Response:
    version = _get("meta_version") or "v25.0"
    return httpx.post(f"https://graph.facebook.com/{version}/{_get('meta_phone_id')}/messages", timeout=8,
                      headers={"Authorization": f"Bearer {_get('meta_token')}"}, json=body)


def _meta_error(r: httpx.Response) -> Dict:
    try:
        return r.json().get("error") or {}
    except Exception:
        return {}


def _send_meta(out: Dict, esc: Dict, number: str) -> Dict:
    """WhatsApp Cloud API. Free-form ISBAR text first; if WhatsApp says the 24-hour window is closed, the
    approved template (when one is set). Any failure leaves the wa.me link as the fallback."""
    who = f"the {out['to_role']} ({mask(number)})"
    try:
        r = _meta_post({"messaging_product": "whatsapp", "recipient_type": "individual", "to": number, "type": "text",
                        "text": {"preview_url": False, "body": out["text"][:4096]}})
        if r.status_code < 300:
            mid = ((r.json().get("messages") or [{}])[0]).get("id")
            return {"status": "sent", "via": "WhatsApp API", "detail": f"Sent on WhatsApp to {who}.", "message_id": mid}
        err = _meta_error(r)
        template = _get("meta_template")
        if err.get("code") == OUTSIDE_WINDOW and template:
            reason = (esc.get("trigger_reason") or "")[:200]
            params = [{"type": "text", "text": t} for t in (f"Bed {esc['bed_id']}", esc["severity"], reason)]
            body = {"messaging_product": "whatsapp", "to": number, "type": "template",
                    "template": {"name": template, "language": {"code": _get("meta_template_lang") or "en"},
                                 "components": [] if template == "hello_world" else [{"type": "body", "parameters": params}]}}
            r2 = _meta_post(body)
            if r2.status_code < 300:
                return {"status": "sent", "via": "WhatsApp API template",
                        "detail": f"Sent on WhatsApp to {who} as the '{template}' template (no chat in the last 24 hours)."}
            err = _meta_error(r2)
        if err.get("code") == OUTSIDE_WINDOW:
            return {"status": "failed", "detail": f"WhatsApp did not deliver: {who} has not messaged the WardGuard number "
                                                  "in the last 24 hours. Use the link, or set an approved template."}
        if err.get("code") == 190 or r.status_code == 401 or "authenticat" in (err.get("message") or "").lower():
            return {"status": "failed", "detail": "WhatsApp did not send: Meta no longer accepts the access token (the "
                                                  "temporary token from API Setup expires). Generate a new token on Meta's "
                                                  "API Setup page and paste it in Settings. Use the link for now."}
        return {"status": "failed", "detail": f"WhatsApp send failed: {err.get('message') or r.status_code}. Use the link instead."}
    except Exception as exc:
        log.warning("WhatsApp API send failed: %s", exc)
        return {"status": "failed", "detail": "WhatsApp send failed: no connection to WhatsApp. Use the link instead."}


def spoken(out: Dict) -> str:
    """One sentence for the talkback after confirm."""
    st = (out.get("result") or {}).get("status")
    if st == "sent":
        return f"WhatsApp alert sent to the {out['to_role']}."
    if st == "failed":
        return f"The WhatsApp send failed; the message for the {out['to_role']} is ready to send from the screen."
    return f"WhatsApp message for the {out['to_role']} is ready: tap Send on WhatsApp."


def sent_numbers() -> List[int]:
    return [k for k, v in _sent.items() if v.get("status") == "sent"]


# ---------------------------------------------------------------------------
# Replies: the senior answers the alert on WhatsApp ("ack", "ack C-14", "seen", "coming") and the alert is
# acknowledged in WardGuard, exactly as if the Acknowledge button were tapped. Meta calls the webhook
# (needs a public URL, e.g. a cloudflared or ngrok tunnel to port 8000). Only the on-call numbers set in
# Settings are listened to; anything else is ignored.
# ---------------------------------------------------------------------------

ACK_RE = re.compile(r"^\s*(?:ack(?:nowledged?)?|ok(?:ay)?|seen|noted|received|coming|on my way|will see|"
                    r"accepted?|roger|done|👍|✅)\b", re.I)
BED_RE = re.compile(r"\b([cp])\s*-?\s*(\d{1,2})\b", re.I)


def verify_webhook(mode: Optional[str], token: Optional[str]) -> bool:
    want = _get("verify_token")
    return bool(want) and mode == "subscribe" and token == want


def signature_ok(body: bytes, header: Optional[str]) -> bool:
    """If WHATSAPP_APP_SECRET is set, Meta's X-Hub-Signature-256 must match; if not set, accept (demo)."""
    secret = _get("app_secret")
    if not secret:
        return True
    import hashlib, hmac
    good = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return bool(header) and hmac.compare_digest(good, header)


def role_of(number: str) -> Optional[str]:
    n = clean_number(number)
    for role in ROLES:
        if n and n == number_for(role):
            return role
    return None


def incoming(payload: Dict) -> List[Dict]:
    """Text messages from Meta's webhook body: [{'from': '9198...', 'text': 'ack C-14', 'id': 'wamid...'}]."""
    out = []
    for entry in payload.get("entry") or []:
        for ch in entry.get("changes") or []:
            for m in (ch.get("value") or {}).get("messages") or []:
                text = (m.get("text") or {}).get("body") or (m.get("button") or {}).get("text") or ""
                if m.get("type") == "reaction":
                    text = (m.get("reaction") or {}).get("emoji") or ""
                out.append({"from": m.get("from") or "", "text": text, "id": m.get("id")})
    return out


def parse_reply(text: str) -> Dict:
    """{'ack': bool, 'bed': 'C-14' | None}"""
    m = BED_RE.search(text or "")
    bed = f"{m.group(1).upper()}-{int(m.group(2)):02d}" if m else None
    return {"ack": bool(ACK_RE.search(text or "")), "bed": bed}


def reply_text(number: str, text: str) -> None:
    """A short confirmation back to the senior, inside the 24-hour window they just opened. Best effort."""
    if not meta_ready():
        return
    try:
        _meta_post({"messaging_product": "whatsapp", "to": clean_number(number), "type": "text", "text": {"body": text[:1000]}})
    except Exception as exc:
        log.warning("WhatsApp reply failed: %s", exc)

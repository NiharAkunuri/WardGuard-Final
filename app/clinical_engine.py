"""WardGuard deterministic clinical engine.

Every score and every risk decision in WardGuard is computed here, in plain
Python, with no LLM and no randomness. The same transcript always produces the
same fields, the same scores and the same escalation.

Contents
  1. Speech-to-fields parser (English / Hinglish / Sarvam-translated English)
  2. NEWS2 (RCP 2017, SpO2 scale 1), qSOFA, Wells DVT, AKI and post-op rules
  3. Risk decision tree with explicit reasons
  4. Talkback: missing-field question, numeric read-back, ISBAR, teaching pearl
"""
from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. Parser
# ---------------------------------------------------------------------------

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_NUMWORDS = set(_UNITS) | set(_TENS) | {"hundred"}


def words_to_digits(text: str) -> str:
    """'ninety two by sixty' -> '92 by 60'; 'thirty eight point nine' -> '38.9'."""
    toks = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text).split(" ")
    out: List[str] = []
    i = 0
    while i < len(toks):
        word = toks[i].lower().strip(",.;:")
        if word not in _NUMWORDS:
            out.append(toks[i])
            i += 1
            continue
        total, cur, j, trail = 0, 0, i, ""
        while j < len(toks):
            w = toks[j].lower()
            core = w.strip(",.;:")
            if core in _UNITS:
                cur += _UNITS[core]
            elif core in _TENS:
                cur += _TENS[core]
            elif core == "hundred":
                cur = (cur or 1) * 100
            elif core == "and" and cur >= 100 and j + 1 < len(toks) and toks[j + 1].lower().strip(",.;:") in _NUMWORDS:
                pass
            else:
                break
            trail = w[len(core):] if w.endswith(tuple(",.;:")) else ""
            j += 1
            if trail:
                break
        total = cur
        num = str(total)
        if not trail and j + 1 < len(toks) and toks[j].lower() == "point":
            digits = []
            k = j + 1
            while k < len(toks) and toks[k].lower().strip(",.;:") in _UNITS and _UNITS[toks[k].lower().strip(",.;:")] < 10:
                digits.append(str(_UNITS[toks[k].lower().strip(",.;:")]))
                k += 1
            if digits:
                num += "." + "".join(digits)
                j = k
        out.append(num + trail)
        i = j
    return " ".join(out)


_FILL = r"[\s:=\-,]*(?:(?:is|of|was|at|to|now|around|about|reading|are|were|it's|its)\s+)*"
_NUM = r"(\d{1,3}(?:\.\d+)?)"
_NUM4 = r"(\d{1,4})"


# Indian wards chart temperature in Fahrenheit. A unit spoken after the number wins;
# otherwise <= 45 is read as Celsius and anything higher as Fahrenheit. The value is
# stored in Celsius (NEWS2 is defined in Celsius) with 2 decimals, so a spoken 101.4 F
# is read back as exactly 101.4 F.
_TEMP = (r"\b(?:temp(?:erature)?|fever(?:\s*of)?|bukh[aā]a?r|jvaram|jwaram)\b" + _FILL
         + r"(\d{1,4}(?:\.\d+)?)\s*(?:degrees?\s*)?(fahrenheit|farenheit|f|celsius|centigrade|c)?\b")


def to_fahrenheit(c: float) -> float:
    return round(c * 9 / 5 + 32, 1)


def _negated(text: str, start: int) -> bool:
    before = text[max(0, start - 22):start]
    return bool(re.search(r"\b(?:no|not|nil|without|denies|absent|koi)\s+(?:\w+\s+){0,2}$", before))


def _blank(text: str, span: Tuple[int, int]) -> str:
    return text[:span[0]] + " " * (span[1] - span[0]) + text[span[1]:]


_NUMERIC_PATTERNS = [
    ("spo2_percent", r"\b(?:spo2|sp\s*o2|sats?|saturations?|saturating|oxygen\s*saturation|o2\s*sat(?:uration)?s?|pulse\s*ox(?:imetry)?)\b" + _FILL + _NUM),
    ("ng_output_ml", r"\b(?:ng(?:\s*tube)?(?:\s*output)?|nasogastric(?:\s*(?:tube|output|aspirate))?|ryles?(?:\s*tube)?(?:\s*output)?)\b" + _FILL + _NUM4),
    ("drain_output_ml", r"\bdrains?(?:\s*output)?\b" + _FILL + _NUM4),
    ("urine_output_6h_ml", r"\b(?:urine(?:\s*output)?|u\.?o\.?p?|urine\s*was)\b" + _FILL + _NUM4),
    ("gcs_score", r"\bgcs\b" + _FILL + r"(\d{1,2})"),
    ("respiration_rate", r"\b(?:resp(?:iratory|iration)?(?:\s*rate)?|rr|breathing\s*rate|respirations?)\b" + _FILL + _NUM),
    ("pulse_rate", r"\b(?:pulse(?:\s*rate)?|heart\s*rate|hr|pr|heartbeat|nabz)\b" + _FILL + _NUM),
]

_ACVPU = [
    ("U", r"\b(?:unresponsive|unconscious|not\s*(?:responding|conscious)|no\s*response|behosh|behoshi)\b"),
    ("P", r"\b(?:responds?\s*(?:only\s*)?to\s*pain(?:ful\s*stimuli)?|pain\s*responsive)\b"),
    ("V", r"\b(?:responds?\s*(?:only\s*)?to\s*(?:voice|verbal\s*commands?|speech)|voice\s*responsive|drowsy)\b"),
    ("C", r"\b(?:new(?:ly)?\s*confus(?:ed|ion)|confused|disoriented|disorientated|delirious|altered\s*sensorium)\b"),
    # Sarvam translate renders "hosh mein hai" as "conscious"; "unconscious" is caught above first.
    ("A", r"\b(?:alert|conscious|fully\s*conscious|oriented|awake|hosh\s*mein|responsive|talking\s*normally)\b"),
]

_SKIN = [
    ("COLD_CLAMMY", r"\b(?:clammy|cold\s*(?:and\s*)?(?:clammy|moist|sweaty|wet|damp)|moist\s*and\s*cold|sweaty|diaphoretic|chipchip\w*|thand[aie]|cold\s*peripher(?:y|ies)|cool\s*peripher(?:y|ies))\b"),
    ("PALE", r"\b(?:pale|pallor)\b"),
    ("FEBRILE", r"\b(?:febrile|hot\s*to\s*touch|garam)\b"),
    ("WARM_DRY", r"\b(?:warm\s*(?:and\s*)?dry|well\s*perfused)\b"),
]

_HYDRATION = [
    ("DEHYDRATED", r"\b(?:dehydrat\w*|dry\s*tongue|dry\s*mucos\w*|sunken\s*eyes|poor\s*skin\s*turgor)\b"),
    ("OVERHYDRATED", r"\b(?:fluid\s*overload\w*|overload\w*|overhydrat\w*|positive\s*(?:fluid\s*)?balance)\b"),
    ("EUVOLEMIC", r"\b(?:euvol\w*|well\s*hydrated|hydration\s*(?:is\s*)?(?:fine|normal|ok|okay))\b"),
]

_ABDOMEN = [
    ("guarding", r"\bguarding\b"),
    ("rigidity", r"\b(?:rigidity|rigid|board[\s-]*like)\b"),
    ("distension", r"\b(?:distension|distention|distended|bloated|pet\s*phool\w*)\b"),
    ("free_fluid", r"\bfree\s*fluid\b"),
    ("rebound_tenderness", r"\brebound(?:\s*tenderness)?\b"),
]

_DVT = r"\b(?:calf\s*(?:swelling|swollen|tender(?:ness)?|pain)|swollen\s*calf|leg\s*swelling|swollen\s*leg|pindli\s*(?:mein\s*)?(?:sujan|dard))\b"

# Wells DVT criteria (Wells et al. 2003). Each is a boolean field so a later turn can add or negate it.
# Calf circumference is a number (cm bigger than the other calf, measured 10 cm below the tibial tuberosity).
_CALF_CM = r"\bcalf\b[^.;\d]{0,40}?(\d{1,2}(?:\.\d)?)\s*(?:cm|cms|centimet(?:er|re)s?)\b"
_WELLS_PATTERNS = [
    ("wells_deep_vein_tenderness", r"\b(?:tender(?:ness)?\s*(?:along|over|on)\s*(?:the\s*)?(?:deep\s*veins?|(?:deep\s*)?venous\s*(?:system|line)|veins?|calf|thigh)|calf\s*(?:is\s*)?(?:tender(?:ness)?|pain(?:ful)?)|tender\s*calf|(?:swelling|swollen)\s*(?:and|with)\s*tender(?:ness)?|pindli\s*(?:mein\s*)?dard)\b"),
    ("wells_entire_leg_swollen", r"\b(?:(?:whole|entire|full)\s*(?:left\s*|right\s*)?leg\s*(?:is\s*)?(?:swollen|swelling|o?edematous)|swelling\s*of\s*the\s*(?:whole|entire)\s*(?:left\s*|right\s*)?leg|(?:whole|entire)\s*(?:left\s*|right\s*)?leg\s*swelling)\b"),
    ("wells_pitting_oedema", r"\bpitting\b"),
    ("wells_collateral_veins", r"\b(?:collateral\s*(?:superficial\s*)?veins?|(?:dilated|prominent|distended)\s*superficial\s*veins?)\b"),
    ("wells_active_cancer", r"\b(?:cancer|malignancy|carcinoma|metastatic|on\s*chemo\w*)\b"),
    ("wells_paralysis_or_cast", r"\b(?:paralys\w*|paresis|paretic|hemipleg\w*|parapleg\w*|plaster|in\s*(?:a\s*)?cast)\b"),
    ("wells_bedridden", r"\b(?:bed\s*ridden|bed\s*bound|immobile\s*(?:for|since))\b"),
    ("wells_previous_dvt", r"\b(?:(?:previous|prior|past|old|history\s*of|h/o|known)\s*(?:a\s*)?(?:dvt|deep\s*vein\s*thrombosis|clot)|(?:dvt|deep\s*vein\s*thrombosis)\s*(?:before|in\s*the\s*past))\b"),
    ("wells_alternative_dx", r"\b(?:(?:alternative|other)\s*diagnosis\s*(?:is\s*)?(?:as\s*|more\s*)?likely|(?:likely|probably|more\s*likely)\s*(?:cellulitis|baker'?s?\s*cyst|ha?ematoma|muscle\s*(?:strain|injury))|(?:cellulitis|baker'?s?\s*cyst)\s*(?:is\s*)?(?:more\s*)?likely)\b"),
]
_LEG_SIGNS = ("wells_deep_vein_tenderness", "wells_entire_leg_swollen", "wells_pitting_oedema", "wells_collateral_veins")

_O2_ON = r"\b(?:on\s*(?:oxygen|o2)|(?:on\s*)?\d+\s*(?:l|litres?|liters?)\s*(?:of\s*)?(?:oxygen|o2|per\s*min\w*|/min|via|nasal|mask)|on\s*\d+\s*(?:l|litres?|liters?)\b|nasal\s*(?:prongs?|cannula)|face\s*mask|venturi|nrbm|non[\s-]*rebreather|hfnc|high\s*flow)"
_O2_OFF = r"\b(?:room\s*air|on\s*ra|ra|on\s*air|no\s*oxygen|off\s*oxygen)\b"

_BED = r"\bbed\s*(?:number\s*|no\.?\s*)?([cp])\s*-?\s*(\d{1,3})\b"

@dataclass
class ParseResult:
    fields: Dict[str, object] = field(default_factory=dict)
    negated_abdomen: List[str] = field(default_factory=list)
    mentioned_bed: Optional[str] = None
    evidence: Dict[str, str] = field(default_factory=dict)


def normalise(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = t.replace("%", " percent ").replace("°", " degrees ")
    t = words_to_digits(t)
    t = re.sub(r"(\d)\s*(?:ml|mls|milliliters?|millilitres?)\b", r"\1 ml", t)
    return re.sub(r"\s+", " ", t).strip()


_CONFIRM_WORDS = {"confirm", "confirmed", "confirming", "confirmation", "conform", "conformed", "kanfarm",
                  "kanform", "conferm", "comfirm", "confirms", "कन्फर्म", "కన్ఫర్మ్", "కన్ఫామ్"}
_NEGATION = re.compile(r"\b(?:no|not|dont|don't|do not|wait|stop|cancel|wrong|incorrect|change|hold on|mat|vaddu)\b")
_AFFIRM_START = {"yes", "yeah", "yep", "ok", "okay", "okey", "correct", "right", "sure", "approved", "haan", "han",
                 "ha", "avunu", "sari", "theek", "thik", "fine", "good", "proceed", "done", "go"}
_AFFIRM_WORDS = _AFFIRM_START | {"ji", "hai", "that's", "that", "is", "it's", "its", "all", "ahead", "please",
                                 "log", "it", "save", "the", "values", "are", "to", "his", "and", "escalate", "send",
                                 "senior", "sir", "madam"}


def _words(text: str) -> List[str]:
    return re.sub(r"[^\w'\s\u0900-\u0DFF]", " ", text.lower()).split()


def _is_confirm_word(w: str) -> bool:
    if w in _CONFIRM_WORDS:
        return True
    return len(w) >= 6 and w[0] in "ck" and difflib.SequenceMatcher(None, w, "confirm").ratio() >= 0.8


def is_confirm(text: str) -> bool:
    """An explicit spoken 'confirm' (tolerant of common STT spellings), with no negation and no numbers."""
    t = _words(text)
    if not t or len(t) > 12 or re.search(r"\d", text) or _NEGATION.search(" ".join(t)):
        return False
    return any(_is_confirm_word(w) for w in t)


def is_affirm(text: str) -> bool:
    """A short spoken yes ('okay', 'yes that's correct', 'haan ji'), accepted ONLY while a read-back is
    awaiting confirmation. Any digit, negation or unrelated word means it is not an affirmation."""
    t = _words(text)
    if not t or len(t) > 8 or re.search(r"\d", text) or _NEGATION.search(" ".join(t)):
        return False
    return t[0] in _AFFIRM_START and all(w in _AFFIRM_WORDS for w in t)


def is_cancel(text: str) -> bool:
    t = re.sub(r"[^a-z\s]", " ", text.lower())
    return bool(re.fullmatch(r"\s*(?:cancel|start over|clear(?: draft)?|reset round)\s*", t))


def _parse_temperature(work: str, res: "ParseResult") -> None:
    m = re.search(_TEMP, work)
    if not m:
        return
    value = float(m.group(1))
    unit = m.group(2)
    unit = ("F" if unit.startswith("f") else "C") if unit else ("C" if value <= 45 else "F")
    celsius = (value - 32) * 5 / 9 if unit == "F" else value
    res.fields["temperature_c"] = round(celsius, 2)
    res.fields["temperature_unit"] = unit
    res.evidence["temperature"] = f"{m.group(1)} {unit}"


def parse_transcript(text: str, scenario: str = "CASUALTY") -> ParseResult:
    """Extract clinical fields from one spoken turn. Deterministic regex rules only."""
    res = ParseResult()
    t = normalise(text)
    work = t

    m = re.search(_BED, work)
    if m:
        res.mentioned_bed = f"{m.group(1).upper()}-{int(m.group(2)):02d}"
        work = _blank(work, m.span())

    m = re.search(_CALF_CM, work)
    if m:
        res.fields["calf_diff_cm"] = float(m.group(1))
        res.evidence["calf_diff_cm"] = m.group(0).strip()
        work = _blank(work, m.span())

    # Blood pressure first so "92 by 60" is not read as two other vitals.
    m = re.search(r"\b(?:bp|blood\s*pressure|b\.p\.)" + _FILL + r"(\d{2,3})\s*(?:/|by|over|upon|on)\s*(\d{2,3})\b", work)
    if not m:
        m = re.search(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b", work)
    if m:
        res.fields["systolic_bp"], res.fields["diastolic_bp"] = int(m.group(1)), int(m.group(2))
        res.evidence["blood_pressure"] = m.group(0).strip()
        work = _blank(work, m.span())
    else:
        m = re.search(r"\bsystolic(?:\s*bp)?" + _FILL + r"(\d{2,3})\b", work)
        if m:
            res.fields["systolic_bp"] = int(m.group(1))
            work = _blank(work, m.span())

    for name, pat in _NUMERIC_PATTERNS:
        m = re.search(pat, work)
        if not m:
            continue
        res.fields[name] = int(round(float(m.group(1))))
        res.evidence[name] = m.group(0).strip()
        work = _blank(work, m.span())

    _parse_temperature(work, res)

    if "spo2_percent" not in res.fields:
        m = re.search(r"\b(\d{2,3})\s*percent\b", work)
        if m:
            res.fields["spo2_percent"] = int(m.group(1))
            res.evidence["spo2_percent"] = m.group(0)

    if re.search(_O2_ON, t):
        res.fields["on_supplemental_o2"] = True
    elif re.search(_O2_OFF, t):
        res.fields["on_supplemental_o2"] = False

    for code, pat in _ACVPU:
        m = re.search(pat, t)
        if m and not _negated(t, m.start()):
            res.fields["consciousness_acvpu"] = code
            break
        if m and code == "C":  # "not confused" -> alert
            res.fields["consciousness_acvpu"] = "A"
            break
    if "consciousness_acvpu" not in res.fields and "gcs_score" in res.fields:
        g = res.fields["gcs_score"]
        res.fields["consciousness_acvpu"] = "A" if g == 15 else "C" if g >= 13 else "V" if g >= 9 else "P"

    for code, pat in _SKIN:
        m = re.search(pat, t)
        if m and not _negated(t, m.start()):
            res.fields["skin_status"] = code
            break
    for code, pat in _HYDRATION:
        m = re.search(pat, t)
        if m and not _negated(t, m.start()):
            res.fields["hydration_status"] = code
            break

    flags = []
    for flag, pat in _ABDOMEN:
        m = re.search(pat, t)
        if m:
            (res.negated_abdomen if _negated(t, m.start()) else flags).append(flag)
    if flags:
        res.fields["abdomen_flags"] = flags

    m = re.search(_DVT, t)
    if m:
        res.fields["dvt_signs"] = not _negated(t, m.start())
    for name, pat in _WELLS_PATTERNS:
        m = re.search(pat, t)
        if m:
            res.fields[name] = not _negated(t, m.start())
    if any(res.fields.get(k) for k in _LEG_SIGNS) or (res.fields.get("calf_diff_cm") or 0) >= 3:
        res.fields["dvt_signs"] = True
    return res


# ---------------------------------------------------------------------------
# 2. Scores
# ---------------------------------------------------------------------------

NEWS2_INPUTS = ["respiration_rate", "spo2_percent", "on_supplemental_o2", "systolic_bp",
                "pulse_rate", "consciousness_acvpu", "temperature_c"]


def news2_rr(x: int) -> int:
    return 3 if x <= 8 else 1 if x <= 11 else 0 if x <= 20 else 2 if x <= 24 else 3


def news2_spo2(x: int) -> int:
    return 3 if x <= 91 else 2 if x <= 93 else 1 if x <= 95 else 0


def news2_sbp(x: int) -> int:
    return 3 if x <= 90 else 2 if x <= 100 else 1 if x <= 110 else 0 if x <= 219 else 3


def news2_pulse(x: int) -> int:
    return 3 if x <= 40 else 1 if x <= 50 else 0 if x <= 90 else 1 if x <= 110 else 2 if x <= 130 else 3


def news2_temp(x: float) -> int:
    return 3 if x <= 35.0 else 1 if x <= 36.0 else 0 if x <= 38.0 else 1 if x <= 39.0 else 2


def compute_news2(f: Dict) -> Optional[Tuple[int, Dict[str, int]]]:
    """Royal College of Physicians NEWS2, SpO2 scale 1. None if any input is missing."""
    if any(f.get(k) is None for k in NEWS2_INPUTS):
        return None
    b = {
        "respiration_rate": news2_rr(f["respiration_rate"]),
        "spo2_percent": news2_spo2(f["spo2_percent"]),
        "on_supplemental_o2": 2 if f["on_supplemental_o2"] else 0,
        "systolic_bp": news2_sbp(f["systolic_bp"]),
        "pulse_rate": news2_pulse(f["pulse_rate"]),
        "consciousness_acvpu": 0 if f["consciousness_acvpu"] == "A" else 3,
        "temperature_c": news2_temp(f["temperature_c"]),
    }
    return sum(b.values()), b


def compute_qsofa(f: Dict) -> Optional[int]:
    if f.get("respiration_rate") is None or f.get("systolic_bp") is None:
        return None
    altered = (f.get("consciousness_acvpu") not in (None, "A")) or (f.get("gcs_score") is not None and f["gcs_score"] < 15)
    return int(f["respiration_rate"] >= 22) + int(f["systolic_bp"] <= 100) + int(altered)


WELLS_CRITERIA = [  # (field, points, label) — Wells DVT score, Wells et al. NEJM 2003
    ("wells_active_cancer", 1, "Active cancer"),
    ("wells_paralysis_or_cast", 1, "Paralysis or leg plaster"),
    ("wells_bedridden", 1, "Surgery < 12 wk / bedridden ≥ 3 d"),
    ("wells_deep_vein_tenderness", 1, "Deep-vein tenderness"),
    ("wells_entire_leg_swollen", 1, "Entire leg swollen"),
    ("calf_diff_cm", 1, "Calf ≥ 3 cm bigger"),
    ("wells_pitting_oedema", 1, "Pitting oedema"),
    ("wells_collateral_veins", 1, "Collateral superficial veins"),
    ("wells_previous_dvt", 1, "Previous DVT"),
    ("wells_alternative_dx", -2, "Alternative diagnosis as likely"),
]
CALF_DIFF_CM = 3.0
# Wells history items that live on the patient record, so nobody has to repeat them every round.
VTE_RECORD_ITEMS = {
    "wells_active_cancer": "Active cancer",
    "wells_previous_dvt": "Previous DVT",
    "wells_paralysis_or_cast": "Paralysis or leg plaster",
    "wells_bedridden": "Bedridden ≥ 3 days",
}


def record_vte(bed: Dict) -> List[str]:
    items = bed.get("vte_history") or []
    if isinstance(items, str):
        import json
        items = json.loads(items)
    return [k for k in items if k in VTE_RECORD_ITEMS]


def wells_breakdown(f: Dict, recent_surgery: bool, record: List[str] = ()) -> Optional[Dict[str, int]]:
    """Wells DVT items that score, label -> points. Major surgery within 12 weeks is automatic on the
    post-op ward. History items on the patient record count unless this round says otherwise
    ("no previous DVT"). None when there is nothing to score (a casualty bed with no leg findings or history)."""
    pts: Dict[str, int] = {}
    for key, p, label in WELLS_CRITERIA:
        from_record = key in record and f.get(key) is None
        if key == "wells_bedridden":
            on = recent_surgery or bool(f.get(key)) or from_record
        elif key == "calf_diff_cm":
            on = (f.get(key) or 0) >= CALF_DIFF_CM
        else:
            on = bool(f.get(key)) or from_record
        if on:
            only_record = from_record and not (key == "wells_bedridden" and (recent_surgery or f.get(key)))
            pts[label + (" (record)" if only_record else "")] = p
    if not pts and not recent_surgery and not f.get("dvt_signs"):
        return None
    return pts


def compute_wells(f: Dict, recent_surgery: bool, record: List[str] = ()) -> Optional[str]:
    """Wells DVT three-level risk: ≤ 0 LOW, 1–2 MODERATE, ≥ 3 HIGH."""
    b = wells_breakdown(f, recent_surgery, record)
    if b is None:
        return None
    pts = sum(b.values())
    return "HIGH" if pts >= 3 else "MODERATE" if pts >= 1 else "LOW"


AKI_URINE_6H_ML = 200


def compute_aki(f: Dict) -> bool:
    """AKI development flag: under 200 ml of urine in the last 6 hours (about 0.5 ml/kg/h at 70 kg).
    Drain output is NOT part of this."""
    return f.get("urine_output_6h_ml") is not None and f["urine_output_6h_ml"] < AKI_URINE_6H_ML


# ---------------------------------------------------------------------------
# 3. Assessment and risk decision tree
# ---------------------------------------------------------------------------

REQUIRED = {
    "CASUALTY": NEWS2_INPUTS,
    "POST_OP": NEWS2_INPUTS + ["urine_output_6h_ml"],
}

SPOKEN_NAMES = {
    "respiration_rate": "respiratory rate", "spo2_percent": "SpO2", "on_supplemental_o2": "room air or oxygen",
    "systolic_bp": "blood pressure", "pulse_rate": "pulse", "consciousness_acvpu": "consciousness level",
    "temperature_c": "temperature", "urine_output_6h_ml": "6-hour urine output",
}


@dataclass
class Assessment:
    news2: Optional[int]
    news2_breakdown: Dict[str, int]
    any_single_3: bool
    qsofa: Optional[int]
    sepsis_alert: bool
    gcs: Optional[int]
    wells_dvt_risk: Optional[str]
    aki_flag: bool
    acute_abdomen: bool
    postop_flags: List[str]
    risk: str
    reasons: List[str]
    teaching_pearl: str
    pending_labs: List[str]
    wells_score: Optional[int] = None
    wells_breakdown: Dict[str, int] = field(default_factory=dict)
    wells_note: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


def missing_fields(scenario: str, f: Dict) -> List[str]:
    return [k for k in REQUIRED[scenario] if f.get(k) in (None, "")]


def assess(f: Dict, scenario: str, bed: Dict) -> Assessment:
    recent_surgery = bed.get("ward_type") == "POST_OP"
    n = compute_news2(f)
    news2, breakdown = (n if n else (None, {}))
    any3 = any(v == 3 for v in breakdown.values())
    q = compute_qsofa(f)
    record = record_vte(bed)
    wb = wells_breakdown(f, recent_surgery, record)
    wells = compute_wells(f, recent_surgery, record)
    aki = compute_aki(f)
    abd = bool(set(f.get("abdomen_flags") or []) & {"guarding", "rigidity", "rebound_tenderness"})
    clammy = f.get("skin_status") == "COLD_CLAMMY"

    postop: List[str] = []
    if wells == "HIGH":
        postop.append(f"Wells DVT HIGH ({sum(wb.values())})")
    if aki:
        postop.append(f"AKI risk: urine {f['urine_output_6h_ml']} ml in 6 h (< {AKI_URINE_6H_ML})")
    if (f.get("drain_output_ml") or 0) >= 200:
        postop.append(f"High drain output {f['drain_output_ml']} ml (bleeding?)")
    if (f.get("ng_output_ml") or 0) >= 400:
        postop.append(f"High NG output {f['ng_output_ml']} ml")
    if f.get("hydration_status") in ("DEHYDRATED", "OVERHYDRATED"):
        postop.append(f"Fluid balance: {f['hydration_status'].lower()}")

    reasons: List[str] = []
    risk = "GREEN"
    if news2 is not None and news2 >= 7:
        risk = "RED"; reasons.append(f"NEWS2 {news2} (≥ 7)")
    elif news2 is not None and news2 >= 5 and (abd or clammy or aki):
        risk = "RED"; reasons.append(f"NEWS2 {news2} with " + ", ".join(
            x for x, on in (("acute abdomen", abd), ("cold clammy skin", clammy), ("oliguria", aki)) if on))
    elif len(postop) >= 2:
        risk = "RED"; reasons.append(f"{len(postop)} post-op red flags")
    elif news2 is not None and news2 >= 5:
        risk = "AMBER"; reasons.append(f"NEWS2 {news2} (5–6)")
    elif any3:
        risk = "AMBER"; reasons.append("Single NEWS2 parameter scoring 3")
    elif postop:
        risk = "AMBER"; reasons.append("Post-op red flag")

    sepsis = q is not None and q >= 2
    if sepsis:
        reasons.append(f"qSOFA {q} (sepsis alert)")
        if risk == "GREEN":
            risk = "AMBER"
    if abd:
        reasons.append("Acute abdomen (" + ", ".join(sorted(set(f["abdomen_flags"]) & {"guarding", "rigidity", "rebound_tenderness"})).replace("_", " ") + ")")
    if clammy:
        reasons.append("Cold clammy skin (shock)")
    reasons.extend(p for p in postop if p not in reasons)
    if not reasons:
        reasons.append(f"NEWS2 {news2}: low risk" if news2 is not None else "Incomplete data")

    a = Assessment(news2, breakdown, any3, q, sepsis, f.get("gcs_score"), wells, aki, abd,
                   postop, risk, reasons, "", [])
    if wb is not None:
        a.wells_score, a.wells_breakdown = sum(wb.values()), wb
        if f.get("dvt_signs") and f.get("calf_diff_cm") is None:
            a.wells_note = "Calf swelling not measured: compare both calves 10 cm below the tibial tuberosity (≥ 3 cm difference adds 1)."
    a.teaching_pearl = teaching_pearl(a, f, scenario, bed)
    a.pending_labs = pending_labs(a, f)
    return a


# ---------------------------------------------------------------------------
# 4. Talkback, ISBAR, pearls
# ---------------------------------------------------------------------------

def _join(items: List[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def missing_question(bed_id: str, missing: List[str]) -> str:
    names = []
    for k in missing:
        if k == "on_supplemental_o2" and "spo2_percent" in missing:
            continue
        if k == "spo2_percent" and "on_supplemental_o2" in missing:
            names.append("SpO2 with oxygen status")
        else:
            names.append(SPOKEN_NAMES[k])
    return f"Bed {bed_id}: I still need {_join(names)}."


def fmt_vitals(f: Dict) -> str:
    parts = []
    if f.get("systolic_bp") is not None:
        parts.append(f"BP {f['systolic_bp']}" + (f" by {f['diastolic_bp']}" if f.get("diastolic_bp") is not None else ""))
    if f.get("pulse_rate") is not None:
        parts.append(f"pulse {f['pulse_rate']}")
    if f.get("temperature_c") is not None:
        c = f["temperature_c"]
        parts.append(f"temp {round(c, 1):g} C" if f.get("temperature_unit") == "C" else f"temp {to_fahrenheit(c):g} F")
    if f.get("respiration_rate") is not None:
        parts.append(f"RR {f['respiration_rate']}")
    if f.get("spo2_percent") is not None:
        o2 = f.get("on_supplemental_o2")
        parts.append(f"SpO2 {f['spo2_percent']}" + (" on oxygen" if o2 else " on room air" if o2 is False else ""))
    acvpu = {"A": "alert", "C": "new confusion", "V": "responds to voice", "P": "responds to pain", "U": "unresponsive"}
    if f.get("consciousness_acvpu"):
        parts.append(acvpu[f["consciousness_acvpu"]])
    if f.get("gcs_score") is not None:
        parts.append(f"GCS {f['gcs_score']}")
    return ", ".join(parts)


def fmt_findings(f: Dict) -> str:
    parts = []
    skin = {"COLD_CLAMMY": "cold clammy skin", "PALE": "pale skin", "FEBRILE": "febrile skin", "WARM_DRY": "warm dry skin"}
    if f.get("skin_status"):
        parts.append(skin[f["skin_status"]])
    if f.get("abdomen_flags"):
        parts.append(_join([x.replace("_", " ") for x in f["abdomen_flags"]]))
    leg = []
    if f.get("calf_diff_cm") is not None:
        leg.append(f"calf {f['calf_diff_cm']:g} cm bigger")
    for key, word in (("wells_deep_vein_tenderness", "deep-vein tenderness"), ("wells_entire_leg_swollen", "whole leg swollen"),
                      ("wells_pitting_oedema", "pitting oedema"), ("wells_collateral_veins", "collateral veins")):
        if f.get(key):
            leg.append(word)
    if not leg and f.get("dvt_signs"):
        leg.append("calf swelling")
    parts.extend(leg)
    for key, word in (("wells_active_cancer", "active cancer"), ("wells_paralysis_or_cast", "paralysis or plaster"),
                      ("wells_bedridden", "bedridden"), ("wells_previous_dvt", "previous DVT"),
                      ("wells_alternative_dx", "alternative diagnosis likely")):
        if f.get(key):
            parts.append(word)
    if f.get("urine_output_6h_ml") is not None:
        parts.append(f"urine {f['urine_output_6h_ml']} ml in 6 hours")
    if f.get("drain_output_ml") is not None:
        parts.append(f"drain {f['drain_output_ml']} ml")
    if f.get("ng_output_ml") is not None:
        parts.append(f"NG {f['ng_output_ml']} ml")
    if f.get("hydration_status"):
        parts.append(f["hydration_status"].lower())
    return ", ".join(parts)


def readback(bed_id: str, f: Dict, a: Assessment, scenario: str) -> str:
    body = ", ".join(x for x in (fmt_vitals(f), fmt_findings(f)) if x)
    scores = f"NEWS2 is {a.news2}"
    if a.qsofa is not None and (a.qsofa >= 1 or scenario == "CASUALTY"):
        scores += f", qSOFA {a.qsofa}"
    if a.wells_dvt_risk == "HIGH":
        scores += ", Wells DVT high"
    if a.aki_flag:
        scores += ", AKI flag on"
    if a.wells_note and scenario == "POST_OP":
        scores += ". Calf circumference not measured"
    action = "escalate and log to HIS" if a.risk in ("AMBER", "RED") else "log to HIS"
    return f"Confirming Bed {bed_id}: {body}. {scores}. Risk {a.risk}. Say confirm to {action}."


def confirm_message(bed_id: str, a: Assessment, scenario: str) -> str:
    if a.risk in ("AMBER", "RED"):
        return f"Logged to HIS. {a.risk} escalation sent to the senior resident for Bed {bed_id}."
    return f"Logged to HIS for Bed {bed_id}. No escalation needed."


def build_isbar(bed: Dict, f: Dict, a: Assessment) -> Dict[str, str]:
    ward = "Casualty" if bed["ward_type"] == "CASUALTY" else "Post-op ward"
    rec = {
        "RED": "Senior review now (within 30 min). ",
        "AMBER": "Urgent review within 1 hour; hourly observations. ",
    }.get(a.risk, "")
    if a.sepsis_alert:
        rec += "Start sepsis bundle within 1 hour. "
    if a.acute_abdomen:
        rec += "Keep nil by mouth; urgent surgical consult. "
    if a.wells_dvt_risk == "HIGH":
        rec += "Venous Doppler of the affected leg. "
    if a.aki_flag:
        rec += "Fluid challenge if dry; strict input/output chart. "
    return {
        "I": f"Intern, {ward}: Bed {bed['bed_id']}, {bed['patient_name']}, {bed['age']}{bed['sex']}",
        "S": "; ".join(a.reasons),
        "B": f"Admitted with {bed['admitting_diagnosis'].lower()}. Allergy: {bed['allergies']}"
             + ("".join(f". {VTE_RECORD_ITEMS[k]}" for k in record_vte(bed))),
        "A": f"{fmt_vitals(f)}. {fmt_findings(f)}. NEWS2 {a.news2}, qSOFA {a.qsofa}".replace(". .", "."),
        "R": rec.strip() or "Routine review.",
    }


def pending_labs(a: Assessment, f: Dict) -> List[str]:
    labs: List[str] = []
    if a.sepsis_alert or f.get("skin_status") == "COLD_CLAMMY":
        labs += ["Serum lactate", "Blood cultures x2", "CBC", "CRP"]
    if a.acute_abdomen:
        labs += ["Serum amylase / lipase", "Erect chest X-ray", "USG abdomen"]
    if a.aki_flag:
        labs += ["Creatinine / urea", "Serum K+"]
    if a.wells_dvt_risk == "HIGH":
        labs += ["Venous Doppler (lower limb)", "D-dimer"]
    if (f.get("drain_output_ml") or 0) >= 200:
        labs += ["Hb (repeat)", "Coagulation profile"]
    if (f.get("ng_output_ml") or 0) >= 400:
        labs += ["Serum electrolytes"]
    if not labs and a.risk != "GREEN":
        labs = ["CBC", "Renal function tests"]
    return list(dict.fromkeys(labs))


def teaching_pearl(a: Assessment, f: Dict, scenario: str, bed: Dict) -> str:
    drain_high = (f.get("drain_output_ml") or 0) >= 200
    if a.sepsis_alert and a.acute_abdomen:
        p = "qSOFA ≥ 2 with a rigid abdomen: think perforation. Start the sepsis bundle within 1 h and get an early surgical review."
    elif a.sepsis_alert:
        p = "qSOFA ≥ 2: run the Sepsis Six within the hour: oxygen, cultures, IV antibiotics, fluids, lactate, urine output."
    elif a.aki_flag and drain_high:
        p = "Post-op oliguria with high drain output: rule out bleeding or hypovolaemia before blaming the kidneys. Repeat Hb."
    elif a.wells_dvt_risk == "HIGH":
        p = "Wells ≥ 3 after surgery means DVT is likely: get a venous Doppler, and check that prophylaxis was actually given."
    elif a.aki_flag:
        p = "Under 200 ml of urine in 6 hours (about 0.5 ml/kg/h): AKI is developing. Flush or replace the catheter first, then assess volume status and send creatinine."
    elif (f.get("ng_output_ml") or 0) >= 400:
        p = "High NG output suggests ileus or obstruction. Replace losses ml for ml and watch potassium."
    elif f.get("skin_status") == "COLD_CLAMMY":
        p = "Cold clammy peripheries with tachycardia are early shock, even before the BP falls."
    elif a.news2 is not None and a.news2 >= 5:
        p = "NEWS2 5–6 is the urgent-response trigger: a clinician reviews within 1 hour and observations go hourly. Find the cause, don't just treat the number."
    elif a.any_single_3:
        p = "One parameter scoring 3 needs an urgent bedside review even when the total NEWS2 is low."
    elif a.news2 is not None and a.news2 >= 1:
        p = "NEWS2 1–4: minimum 4–6 hourly observations, and the ward nurse decides if a review is needed."
    else:
        p = "NEWS2 0: continue 12-hourly observations. Trends matter more than a single reading."
    allergy = (bed.get("allergies") or "None").strip()
    if allergy.lower() != "none":
        if "penicillin" in allergy.lower() and (a.sepsis_alert or a.acute_abdomen):
            p += " ⚠ Penicillin allergy: avoid piperacillin-tazobactam and other beta-lactams without senior advice."
        elif "sulfa" in allergy.lower():
            p += " ⚠ Sulfa allergy: avoid co-trimoxazole; double-check before any sulfonamide."
        else:
            p += f" ⚠ Allergy: {allergy}."
    return p


# ---------------------------------------------------------------------------
# Demo scripts (Simulate Turn buttons)
# ---------------------------------------------------------------------------

DEMO_SCRIPTS = {
    "C-14": {"scenario": "CASUALTY", "turns": [
        "Bed C-14, BP 92 by 60, pulse 118, temp 102, pet mein guarding aur rigidity hai, skin thandi aur clammy",
        "Resp rate 22, sats 96 on room air, patient is alert",
        "Confirm"]},
    "P-22": {"scenario": "POST_OP", "turns": [
        "Bed P-22, left calf 4 cm bigger than the right, tender along the deep veins, pitting oedema, urine output 90 ml in 6 hours, drain output 250 ml",
        "BP 108 by 70, pulse 104, resp rate 20, sats 95 on room air, temp 100, alert",
        "Confirm"]},
    "C-08": {"scenario": "CASUALTY", "turns": [
        "Bed C-08, resp rate 22, sats 94 on 2 litres oxygen, pulse 96",
        "BP 118 by 74, temp 100.2, patient is alert",
        "Confirm"]},
    "P-15": {"scenario": "POST_OP", "turns": [
        "Bed P-15, BP 130 by 80, pulse 82, resp rate 16, sats 97 on room air",
        "Temp 98.4, patient is alert, urine output 400 ml in 6 hours, no calf swelling, drain output 40 ml",
        "Confirm"]},
}


# ---------------------------------------------------------------- spoken briefing ("history of bed P-22")
# Read out before the readings so the doctor knows who is in the bed. Spoken in English and never
# machine-translated: free-text history, procedure and drug names are too easy for a translator to mangle.

# Built-in "watch for" teaching notes, keyed by the history's procedure_key (post-op) or condition_key (casualty).
# "note" is read aloud, so it carries no citations; "sources" are shown on screen only. These seed the
# teaching-notes library in the database as clinician-reviewed notes (see database.teaching_note_lookup).
BRIEFING_NOTES = {
    "pancreatectomy": dict(note=(
        "After a pancreatectomy, send drain fluid amylase from day 3: more than 3 times the upper limit of normal "
        "serum amylase means a pancreatic fistula. Blood in the drain or NG tube can be a sentinel bleed "
        "before a major haemorrhage, so tell the senior at once. Check blood glucose, and think of delayed gastric "
        "emptying if NG output stays high."),
        sources=["ISGPS 2016 definition of postoperative pancreatic fistula (Bassi et al., Surgery 2017)"]),
    "laparotomy_resection": dict(note=(
        "After a bowel resection, an anastomotic leak most often shows between day 3 and day 7: fever, a rising pulse, "
        "worsening abdominal pain, or bilious or faeculent drain fluid. Ileus usually settles by day 3 to 5, so chart "
        "NG output and ask about flatus."), sources=[]),
    "appendicectomy": dict(note=(
        "After an appendicectomy, fever after day 3, new pelvic pain or diarrhoea suggests a pelvic or "
        "intra-abdominal collection. Check the port sites for infection."), sources=[]),
    "hip_replacement": dict(note=(
        "After a hip replacement, keep hip precautions to prevent dislocation, check Hb for blood loss, continue VTE "
        "prophylaxis, and check sensation and movement of the foot for sciatic nerve injury."), sources=[]),
    "fever_abdominal_pain": dict(note=(
        "Fever with right upper abdominal pain: think cholangitis or a liver abscess. Screen for sepsis with qSOFA and "
        "lactate, and take blood cultures before the first antibiotic dose."),
        sources=["Tokyo Guidelines 2018 for acute cholangitis", "Surviving Sepsis Campaign 2021"]),
    "pneumonia": dict(note=(
        "Score pneumonia severity with CURB-65: confusion, urea above 7, respiratory rate 30 or more, systolic BP below "
        "90 or diastolic 60 or less, and age 65 or more. New wheeze: look for bronchospasm and ask about COPD."),
        sources=["CURB-65 (Lim et al., Thorax 2003)"]),
    "dengue": dict(note=(
        "Dengue: the critical phase starts around the time the fever settles, usually day 3 to 7. Warning signs are "
        "abdominal pain, persistent vomiting, bleeding gums, lethargy, a large liver, and a rising haematocrit with a "
        "falling platelet count."), sources=["WHO dengue guidelines 2009"]),
}

# Names a doctor might say for an operation or condition -> the library's standard topic name.
# Claude adds to this (in the database) when it meets a new name, so the lookup is free next time.
TOPIC_ALIASES = {
    "whipple": "pancreatectomy", "whipples": "pancreatectomy", "whipple's": "pancreatectomy",
    "whipple procedure": "pancreatectomy", "pancreaticoduodenectomy": "pancreatectomy",
    "whipple's pancreaticoduodenectomy": "pancreatectomy", "pancreatectomy": "pancreatectomy",
    "distal pancreatectomy": "pancreatectomy",
    "laparotomy": "laparotomy_resection", "bowel resection": "laparotomy_resection",
    "small bowel resection": "laparotomy_resection", "small-bowel resection": "laparotomy_resection",
    "emergency laparotomy": "laparotomy_resection", "laparotomy_resection": "laparotomy_resection",
    "appendicectomy": "appendicectomy", "appendectomy": "appendicectomy",
    "laparoscopic appendicectomy": "appendicectomy", "lap appendicectomy": "appendicectomy",
    "hip replacement": "hip_replacement", "total hip replacement": "hip_replacement", "thr": "hip_replacement",
    "hip_replacement": "hip_replacement",
    "pneumonia": "pneumonia", "community acquired pneumonia": "pneumonia", "cap": "pneumonia",
    "dengue": "dengue", "dengue fever": "dengue",
    "fever with abdominal pain": "fever_abdominal_pain", "fever_abdominal_pain": "fever_abdominal_pain",
}


def normalise_topic(text: str) -> str:
    t = re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower().replace("_", " "))
    return re.sub(r"\s+", " ", t).strip()


def stage_for(post_op_day: Optional[int]) -> str:
    """Post-op days grouped where the risks change, so day 4 and day 6 share a note."""
    if post_op_day is None:
        return "any"
    return "day 0-1" if post_op_day <= 1 else "day 2-3" if post_op_day <= 3 else "day 4-7" if post_op_day <= 7 else "day 8+"


_BRIEF_WORDS = (r"\b(?:history|histories|brief|briefing|background|details?|summary|summari[sz]e|tell me about|"
                r"who is|who's|case|patient info|itihaas|itihas|batao|bataiye|bataao)\b")
_ANY_BED = r"\b(?:bed\s*(?:number\s*|no\.?\s*)?)?([cp])\s*[-.]?\s*(\d{1,3})\b"
_FILLER = r"\b(?:bed|number|no|please|the|of|for|in|on|give|me|patient|okay|ok|hey|now|next|go|to|wardy)\b"


def briefing_target(text: str, current_bed: str) -> Optional[str]:
    """Bed to brief on, or None. Asked for ("history of bed C-14", "brief me on P 8") or just a bed named on its
    own ("Bed P-22"). Only call this when the turn carried no clinical values."""
    t = text.lower()
    m = re.search(_ANY_BED, t)
    bed = f"{m.group(1).upper()}-{int(m.group(2)):02d}" if m else None
    if re.search(_BRIEF_WORDS, t):
        return bed or current_bed
    if bed:
        rest = re.sub(_FILLER, " ", re.sub(_ANY_BED, " ", t))
        if not re.sub(r"[^a-z0-9]", "", rest):
            return bed
    return None


def _days_since(iso: Optional[str]) -> Optional[int]:
    import datetime as dt
    try:
        return (dt.date.today() - dt.date.fromisoformat(str(iso)[:10])).days
    except (TypeError, ValueError):
        return None


def _ago(days: Optional[int]) -> str:
    return "today" if days == 0 else "yesterday" if days == 1 else f"{days} days ago" if days else ""


def _join(items: List[str]) -> str:
    items = [i for i in items if i]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""


def _cap(t: str) -> str:
    return t[:1].upper() + t[1:]


def briefing(bed: Dict, latest: Optional[Dict] = None) -> Dict:
    """Spoken history for a bed, plus on-screen sections and a 'watch for' teaching note."""
    h = bed.get("history") or {}
    if isinstance(h, str):
        import json
        h = json.loads(h)
    who = {"M": "man", "F": "woman"}.get(bed.get("sex"), "patient")
    post_op = bed.get("ward_type") == "POST_OP"
    admitted = _days_since(bed.get("admission_date"))
    sections: List[Tuple[str, str]] = []
    spoken = [f"Bed {bed['bed_id']}, {bed['patient_name']}, {bed['age']} year old {who}."]

    if post_op and h.get("procedure"):
        pod = _days_since(h.get("surgery_date"))
        op = f"{h['procedure']}" + (f" for {h['indication']}" if h.get("indication") else "")
        lead = f"Operated today: {op}" if pod == 0 else f"Day {pod} after {op}" if pod else _cap(op)
        spoken.append(lead + (f", under {h['anaesthesia']}." if h.get("anaesthesia") else "."))
        sections.append(("Operation", _cap(op) + (f" · {h['anaesthesia']}" if h.get("anaesthesia") else "")))
        sections.append(("Post-op day", f"Day {pod}" + (f" · in hospital {admitted} day{'s' if admitted != 1 else ''}" if admitted else ""))
                        if pod is not None else ("Post-op day", "not recorded"))
        if admitted is not None:
            spoken.append(f"Admitted {_ago(admitted)}.")
        if h.get("intraop"):
            spoken.append(h["intraop"])
            sections.append(("In theatre", h["intraop"]))
        tubes = list(h.get("drains") or []) + list(h.get("lines") or [])
        if tubes:
            spoken.append(f"{_join(tubes)} in place.")
            spoken[-1] = _cap(spoken[-1])
            sections.append(("Drains and lines", _cap(", ".join(tubes))))
    else:
        diagnosis = bed["admitting_diagnosis"].replace("&", "and")
        came = h.get("complaint") or diagnosis[:1].lower() + diagnosis[1:]
        spoken.append(f"Admitted {_ago(admitted) or 'recently'} with {came}.")
        if h.get("complaint"):
            spoken.append(f"Working diagnosis: {diagnosis[:1].lower() + diagnosis[1:]}.")
            sections.append(("Presenting complaint", _cap(h["complaint"])))
        sections.append(("Working diagnosis", diagnosis))
        if h.get("story"):
            spoken.append(h["story"])
            sections.append(("History", h["story"]))

    if h.get("comorbidities"):
        spoken.append(f"Background: {_join(h['comorbidities'])}.")
        sections.append(("Background", _cap(", ".join(h["comorbidities"]))))
    allergy = bed.get("allergies") or "None"
    spoken.append("No known allergies." if allergy == "None" else f"Allergy: {allergy}.")
    sections.append(("Allergies", allergy if allergy != "None" else "No known allergies"))
    rec = [VTE_RECORD_ITEMS[k] for k in record_vte(bed)]
    if rec:
        sections.append(("DVT history on record", ", ".join(rec)))
    if h.get("plan"):
        sections.append(("Plan", h["plan"]))
    if latest and latest.get("news2_score") is not None:
        flags = [f"Wells DVT {latest['wells_dvt_risk'].lower()}" if latest.get("wells_dvt_risk") == "HIGH" else "",
                 "AKI flag" if latest.get("aki_flag") else ""]
        last = f"NEWS2 {latest['news2_score']}, risk {bed.get('risk_level', '')}" + "".join(f", {x}" for x in flags if x)
        spoken.append(f"Last recorded: {last}.")
        sections.append(("Last recorded", last))
    spoken.append("Ready for today's readings." if post_op else "Go ahead with the readings.")

    topic = h.get("procedure_key") or h.get("condition_key") or ""
    builtin = BRIEFING_NOTES.get(topic)
    pod = _days_since(h.get("surgery_date")) if post_op else None
    return {"bed_id": bed["bed_id"], "spoken": " ".join(spoken),
            "teaching_note": builtin["note"] if builtin else None,
            "teaching_sources": builtin["sources"] if builtin else [],
            # what the teaching-notes library is asked for: the topic, or the operation as written
            "note_topic": topic or None, "note_asked_about": h.get("procedure") or bed.get("admitting_diagnosis"),
            "note_ward": bed.get("ward_type"), "note_stage": stage_for(pod) if post_op else "any",
            "sections": [{"label": l, "text": t} for l, t in sections]}

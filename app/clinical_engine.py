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

from . import district_profile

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
        if j == i:  # nothing consumed: never loop on the same token
            out.append(toks[i])
            i += 1
            continue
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
    return bool(re.search(r"\b(?:no|not|nil|without|denies|absent|koi|non)[\s-]+(?:\w+\s+){0,2}$", before))


def _blank(text: str, span: Tuple[int, int]) -> str:
    return text[:span[0]] + " " * (span[1] - span[0]) + text[span[1]:]


_NUMERIC_PATTERNS = [
    ("spo2_percent", r"\b(?:spo2|sp\s*o2|sats?|saturations?|saturating|oxygen\s*saturation|o2\s*sat(?:uration)?s?|pulse\s*ox(?:imetry)?)\b" + _FILL + _NUM),
    ("ng_output_ml", r"\b(?:ng(?:\s*tube)?(?:\s*output)?|nasogastric(?:\s*(?:tube|output|aspirate))?|ryles?(?:\s*tube)?(?:\s*output)?)\b" + _FILL + _NUM4),
    ("drain_output_ml", r"\bdrains?(?:\s*output)?\b" + _FILL + _NUM4),
    ("urine_output_6h_ml", r"\b(?:urine(?:\s*output)?|u\.?o\.?p?|urine\s*was)\b" + _FILL + _NUM4),
    ("glucose_mg_dl", r"\b(?:grbs|cbg|rbs|fbs|gbs|blood\s*sugar|sugar(?:\s*level)?|glucose|finger[\s-]*prick(?:\s*sugar)?|glucometer(?:\s*reading)?)\b" + _FILL + r"(\d{2,3})\b"),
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

_DVT = r"\b(?:(?:calf|calves)\s*(?:(?:is|are)\s*)?(?:swelling|swollen|tender(?:ness)?|pain)|swollen\s*(?:calf|calves)|leg\s*swelling|swollen\s*leg|pindli\s*(?:mein\s*)?(?:sujan|dard))\b"

# Wells DVT criteria (Wells et al. 2003). Each is a boolean field so a later turn can add or negate it.
# Calf circumference is a number (cm bigger than the other calf, measured 10 cm below the tibial tuberosity).
_CALF_CM = r"\bcalf\b[^.;\d]{0,40}?(\d{1,2}(?:\.\d)?)\s*(?:cm|cms|centimet(?:er|re)s?)\b"
_WELLS_PATTERNS = [
    ("wells_deep_vein_tenderness", r"\b(?:deep[\s-]*veins?\s*tender(?:ness)?|tender(?:ness)?\s*(?:along|over|on)\s*(?:the\s*)?(?:deep\s*veins?|(?:deep\s*)?venous\s*(?:system|line)|veins?|calf|thigh)|calf\s*(?:is\s*)?(?:tender(?:ness)?|pain(?:ful)?)|tender\s*calf|(?:swelling|swollen)\s*(?:and|with)\s*tender(?:ness)?|pindli\s*(?:mein\s*)?dard)\b"),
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
# A normal calf examination, so a post-op round can record "calves checked, nothing found"
_CALF_NORMAL = (r"\b(?:calf|calves|legs?|pindli(?:yan|yaan)?)\s*(?:are\s*|is\s*|both\s*|look\s*)?(?:soft|normal|fine|ok(?:ay)?|"
                r"non[\s-]*tender|not\s*tender|nontender|supple|clear|unremarkable|no\s*(?:swelling|tenderness|signs?|dvt)|theek)\b|"
                r"\b(?:no|nil)\s*(?:calf|leg)\s*(?:signs?|tenderness|pain|swelling|oedema|edema)\b|"
                r"\bno\s*(?:signs?\s*of\s*)?(?:dvt|deep\s*vein\s*thrombosis)(?:\s*signs?)?\b|"
                r"\b(?:soft|non[\s-]*tender|normal)\s*(?:calf|calves)\b")

# Calves the same size: the Wells calf circumference difference is 0
_CALF_EQUAL = (r"\b(?:no|nil|zero)\s*(?:calf\s*)?(?:circumference\s*)?difference\b|\bdifference\s*(?:is\s*)?(?:nil|zero|none)\b|"
               r"\b(?:calf|calves)\s*(?:are\s*|is\s*)?(?:equal|the\s*same\s*size|same\s*size|symmetrical)\b|\bsame\s*circumference\b")
# "Calves equal": both calves examined and the same size, so a normal calf check. ("No calf difference" alone is
# only the Wells measurement: it can be the answer to the follow-up after a swollen calf.)
_CALVES_SAME = r"\b(?:calf|calves)\s*(?:are\s*|is\s*)?(?:equal|the\s*same\s*size|same\s*size|symmetrical)\b"
# A calf examined and found not tender: no deep-vein tenderness
_NOT_TENDER = r"\b(?:calf|calves|veins?)\s*(?:is\s*|are\s*)?(?:not|non)[\s-]*tender\b|\bno\s*tenderness\s*(?:along|over)\b"
# No DVT risk factors in the history: previous DVT, active cancer, paralysis or plaster, bedridden all answered no
_NO_VTE_RISK = (r"\b(?:no|nil|none)\s*(?:(?:dvt|vte|clot|thrombosis)\s*)?(?:risk\s*factors?|relevant\s*history)\b|"
                r"\bno\s*(?:dvt|vte)\s*history\b|\bnone\s*of\s*(?:those|these|them)\b")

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
    # Spoken fillers ("pulse is uh 110") would break "<vital> <number>"; drop them before parsing.
    t = re.sub(r"(?<![\w-])(?:u+m+|u+h+m*|e+r+m*|h+m+|a+h+)(?![\w-])[,.]?", " ", t)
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

    m = re.search(r"\b(?:hb|haemoglobin|hemoglobin|hgb)\b" + _FILL + r"(\d{1,2}(?:\.\d)?)\b", work)
    if m:
        res.fields["hb_g_dl"] = float(m.group(1))
        res.evidence["hb_g_dl"] = m.group(0).strip()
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

    m = re.search(_NO_VTE_RISK, t)
    if m:
        for k in VTE_RECORD_ITEMS:
            res.fields[k] = False
        t = _blank(t, m.span())  # "no DVT risk factors" is history, not a calf examination
    m = re.search(_DVT, t)
    if m:
        res.fields["dvt_signs"] = not _negated(t, m.start())
    for name, pat in _WELLS_PATTERNS:
        m = re.search(pat, t)
        if m:
            res.fields[name] = not _negated(t, m.start())
    if "calf_diff_cm" not in res.fields and re.search(_CALF_EQUAL, t):
        res.fields["calf_diff_cm"] = 0.0
    if "wells_deep_vein_tenderness" not in res.fields and re.search(_NOT_TENDER, t):
        res.fields["wells_deep_vein_tenderness"] = False
    if any(res.fields.get(k) for k in _LEG_SIGNS) or (res.fields.get("calf_diff_cm") or 0) >= 3:
        res.fields["dvt_signs"] = True
    if res.fields.get("dvt_signs") is None and (re.search(_CALF_NORMAL, t) or re.search(_CALVES_SAME, t)):
        res.fields["dvt_signs"] = False  # calves examined, nothing found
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


# Round-to-round trends. A single reading says where the patient is; the direction over the last rounds says
# where the patient is going. Each row: field, spoken name, unit, smallest change that counts, and which
# direction is a WORSE sign ("up" or "down"). BP is worse only when it falls.
TREND_PARAMS = [
    ("pulse_rate", "pulse", "", 10, "up"),
    ("temperature_c", "temperature", "F", 0.5, "up"),
    ("respiration_rate", "resp rate", "", 3, "up"),
    ("spo2_percent", "sats", "%", 2, "down"),
    ("systolic_bp", "BP", "", 15, "down"),
    ("urine_output_6h_ml", "urine", "ml", 50, "down"),
    ("drain_output_ml", "drain output", "ml", 30, "up"),
    ("ng_output_ml", "NG output", "ml", 50, "up"),
]
# What a better or worse trend means for the drains and tubes, said once on screen.
TREND_MEANING = {
    ("ng_output_ml", "better"): "gut function returning",
    ("ng_output_ml", "worse"): "ileus or obstruction?",
    ("drain_output_ml", "better"): "settling",
    ("drain_output_ml", "worse"): "bleeding or leak?",
    ("urine_output_6h_ml", "worse"): "falling perfusion?",
}
ANASTOMOSIS_TOPICS = {"laparotomy_resection", "pancreatectomy"}


def _trend_value(key: str, v):
    return None if v is None else to_fahrenheit(v) if key == "temperature_c" else v


def trends(history: List[Dict], current: Optional[Dict] = None) -> List[Dict]:
    """Direction of each reading over the last three rounds (oldest first; `current` is the round being
    recorded, if any). A change only counts when it is at least the minimum for that reading, and runs the same
    way across the rounds; otherwise just the last two rounds are compared."""
    rounds = [r for r in (list(history or []) + ([current] if current else []))][-3:]
    out: List[Dict] = []
    for key, name, unit, step, worse_dir in TREND_PARAMS:
        vals = [r.get(key) for r in rounds]
        while vals and vals[0] is None:
            vals.pop(0)
        if len(vals) < 2 or None in vals:
            continue
        if key == "temperature_c":
            step = round(step * 9 / 5, 1)
        vals = [_trend_value(key, v) for v in vals]
        steps = [b - a for a, b in zip(vals, vals[1:])]
        if len(vals) == 3 and not (all(s >= 0 for s in steps) or all(s <= 0 for s in steps)):
            vals = vals[-2:]  # zig-zag: only the latest change means anything
        delta = vals[-1] - vals[0]
        direction = "steady" if abs(delta) < step else "up" if delta > 0 else "down"
        if direction == "steady":
            verdict = "steady"
        elif direction == worse_dir:
            verdict = "worse"
        elif key == "systolic_bp" and vals[0] >= 110:
            verdict = "steady"  # a BP rising from a normal value is not a sign of anything
        else:
            verdict = "better"
        out.append({"key": key, "name": name, "unit": unit, "values": [round(v, 1) if isinstance(v, float) else v for v in vals],
                    "direction": direction, "verdict": verdict, "meaning": TREND_MEANING.get((key, verdict), "")})
    return out


def trend_alert(tr: List[Dict], bed: Dict) -> Optional[str]:
    """Post-op red flag from the trend alone: pulse climbing with a rising temperature or drain output.
    After an anastomosis this is the classic early picture of a leak, often before any single number is abnormal."""
    v = {t["key"]: t for t in tr if t["verdict"] == "worse" and len(t["values"]) >= 3}
    if "pulse_rate" not in v or not ({"temperature_c", "drain_output_ml"} & set(v)):
        return None
    what = _join(["pulse"] + [v[k]["name"] for k in ("temperature_c", "drain_output_ml") if k in v])
    h = bed.get("history") or {}
    if isinstance(h, str):
        import json
        h = json.loads(h)
    cause = "anastomotic leak?" if h.get("procedure_key") in ANASTOMOSIS_TOPICS else "bleeding or sepsis?"
    return f"Rising {what} over 3 rounds ({cause})"


def _fmt_trend_value(t: Dict, v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def trend_sentence(tr: List[Dict], since_last: bool = False) -> str:
    """'Getting worse: pulse up from 90 to 96 to 104. Getting better: NG output down from 600 to 150 ml.'
    since_last: the read-back, which only compares with the previous round."""
    parts = []
    for verdict, label in (("worse", "Getting worse"), ("better", "Getting better")):
        items = []
        for t in tr:
            if t["verdict"] != verdict:
                continue
            vals = t["values"][-2:] if since_last else t["values"]
            if since_last:  # the trend runs over 3 rounds; say nothing if this round did not move that way
                d = vals[-1] - vals[0]
                if d == 0 or (t["direction"] == "up") != (d > 0):
                    continue
            unit = f" {t['unit']}" if t["unit"] in ("ml", "F") else ""
            seq = " to ".join(_fmt_trend_value(t, x) for x in vals)
            items.append(f"{t['name']} {t['direction']} from {seq}{unit}")
        if items:
            parts.append(f"{label}: {_join(items)}.")
    if not parts:
        return "" if since_last or not tr else "Readings steady."
    steady = [t["name"] for t in tr if t["verdict"] == "steady" and t["key"] in ("ng_output_ml", "drain_output_ml")]
    if steady and not since_last:
        parts.append(f"Steady: {_join(steady)}.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# 3. Assessment and risk decision tree
# ---------------------------------------------------------------------------

REQUIRED = {
    "CASUALTY": NEWS2_INPUTS,
    # post-op: every round also checks the calves for DVT (surgery is itself a Wells point)
    "POST_OP": NEWS2_INPUTS + ["urine_output_6h_ml", "dvt_signs"],
}

# A swollen or tender calf: the Wells leg findings are needed before the round can be confirmed.
DVT_DETAILS = ["calf_diff_cm", "wells_pitting_oedema", "wells_deep_vein_tenderness"]

SPOKEN_NAMES = {
    "respiration_rate": "respiratory rate", "spo2_percent": "SpO2", "on_supplemental_o2": "room air or oxygen",
    "systolic_bp": "blood pressure", "pulse_rate": "pulse", "consciousness_acvpu": "consciousness level",
    "temperature_c": "temperature", "urine_output_6h_ml": "6-hour urine output",
    "dvt_signs": "a calf check",
    "calf_diff_cm": "calf circumference difference", "wells_pitting_oedema": "pitting oedema",
    "wells_deep_vein_tenderness": "deep-vein tenderness",
    "glucose_mg_dl": "bedside blood sugar", "hb_g_dl": "haemoglobin",
    "vte_history": "DVT history: previous DVT, active cancer, paralysis or plaster, or bedridden",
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
    trends: List[Dict] = field(default_factory=list)
    sepsis_screen: bool = False  # possible sepsis on the bedside screen, below the qSOFA alert
    district_flags: List[str] = field(default_factory=list)  # district-profile checks this round broke (district_profile)

    def to_dict(self) -> Dict:
        return asdict(self)


def needs_vte_history(scenario: str, f: Dict, vte_reviewed: bool) -> bool:
    """Ask once per patient for the Wells history (previous DVT, active cancer, paralysis or plaster, bedridden):
    on the first post-op round, or the first round with leg signs, until a round answers any of them."""
    if vte_reviewed or not (scenario == "POST_OP" or f.get("dvt_signs")):
        return False
    return all(f.get(k) is None for k in VTE_RECORD_ITEMS)


def missing_fields(scenario: str, f: Dict, vte_reviewed: bool = True) -> List[str]:
    miss = [k for k in REQUIRED[scenario] if f.get(k) in (None, "")]
    miss += [k for k in district_profile.required_fields(scenario) if f.get(k) is None]  # set by the hospital's district
    if f.get("dvt_signs"):
        miss += [k for k in DVT_DETAILS if f.get(k) is None]
    if needs_vte_history(scenario, f, vte_reviewed):
        miss.append("vte_history")
    return miss


def vte_record_update(record: List[str], f: Dict) -> Tuple[List[str], List[str], List[str]]:
    """History items said in a round go onto the patient record: yes adds, an explicit no removes.
    Returns (new record, added, removed)."""
    have = set(record)
    added = [k for k in VTE_RECORD_ITEMS if f.get(k) is True and k not in have]
    removed = [k for k in VTE_RECORD_ITEMS if f.get(k) is False and k in have]
    return sorted((have | set(added)) - set(removed)), added, removed


SEPSIS_FEVER_C, SEPSIS_HYPOTHERMIA_C = 38.3, 36.0


def possible_sepsis(f: Dict) -> Optional[str]:
    """Sepsis screen from the bedside readings alone (SIRS vital signs, as used by NICE NG51 and the Surviving
    Sepsis Campaign for screening): a temperature of 38.3 °C or more (or under 36 °C) with a pulse over 90 or a
    breathing rate over 20. It fires hours before qSOFA, which waits for low BP, fast breathing AND confusion.
    Returns the reason in words, or None."""
    t, hr, rr = f.get("temperature_c"), f.get("pulse_rate"), f.get("respiration_rate")
    if t is None or not (t >= SEPSIS_FEVER_C or t < SEPSIS_HYPOTHERMIA_C):
        return None
    signs = [x for x, on in ((f"pulse {hr}", hr is not None and hr > 90), (f"resp rate {rr}", rr is not None and rr > 20)) if on]
    if not signs:
        return None
    temp = f"fever {to_fahrenheit(t):g} F" if t >= SEPSIS_FEVER_C else f"temperature {to_fahrenheit(t):g} F"
    return f"Possible sepsis: {temp} with {_join(signs)}"


def assess(f: Dict, scenario: str, bed: Dict, history: Optional[List[Dict]] = None) -> Assessment:
    """history: the saved rounds before this one, oldest first. Used only for trends, never for the scores."""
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
    tr = trends(history or [], f)
    alert = trend_alert(tr, bed) if recent_surgery else None
    if alert:
        postop.append(alert)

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

    # District-profile checks (NFHS-5): high sugar or severe BP alerts the senior resident; very high or low is RED.
    dflags = district_profile.evaluate(f, scenario)
    for sev, why in dflags:
        if sev == "RED" and risk != "RED":
            risk = "RED"
        elif risk == "GREEN":
            risk = "AMBER"

    sepsis = q is not None and q >= 2
    screen = possible_sepsis(f)
    if sepsis:
        reasons.append(f"qSOFA {q} (sepsis alert)")
        if risk == "GREEN":
            risk = "AMBER"
    elif screen:
        reasons.append(screen)
        if risk == "GREEN":
            risk = "AMBER"
    if abd:
        reasons.append("Acute abdomen (" + ", ".join(sorted(set(f["abdomen_flags"]) & {"guarding", "rigidity", "rebound_tenderness"})).replace("_", " ") + ")")
    if clammy:
        reasons.append("Cold clammy skin (shock)")
    reasons.extend(p for p in postop if p not in reasons)
    reasons.extend(why for _, why in dflags if why not in reasons)
    if not reasons:
        reasons.append(f"NEWS2 {news2}: low risk" if news2 is not None else "Incomplete data")

    a = Assessment(news2, breakdown, any3, q, sepsis, f.get("gcs_score"), wells, aki, abd,
                   postop, risk, reasons, "", [], trends=tr, sepsis_screen=bool(screen) and not sepsis,
                   district_flags=[why for _, why in dflags])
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
    if all(k in DVT_DETAILS for k in missing):
        return f"Bed {bed_id}: for Wells DVT, I still need {_join(names)}."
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
    if f.get("glucose_mg_dl") is not None:
        parts.append(f"sugar {f['glucose_mg_dl']}")
    if f.get("hb_g_dl") is not None:
        parts.append(f"Hb {f['hb_g_dl']:g}")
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
    if a.sepsis_screen:
        scores += ", possible sepsis"
    if a.wells_dvt_risk == "HIGH":
        scores += ", Wells DVT high"
    if a.aki_flag:
        scores += ", AKI flag on"
    for flag in a.district_flags:  # district-profile checks, e.g. "high blood sugar 236 mg/dl (target 140–180)"
        scores += ", " + flag[:1].lower() + flag[1:]
    action = "escalate and log to HIS" if a.risk in ("AMBER", "RED") else "log to HIS"
    change = trend_sentence(a.trends, since_last=True)
    change = f" Since the last round, {change[:1].lower() + change[1:]}" if change else ""
    return f"Confirming Bed {bed_id}: {body}.{change} {scores}. Risk {a.risk}. Say confirm to {action}."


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
    elif a.sepsis_screen:
        rec += ("Possible sepsis: blood cultures and lactate, then the first antibiotic within 1 hour. Don't hold it "
                "for a joint aspiration or renal function unless a senior judges the patient stable. ")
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
    if a.sepsis_alert or a.sepsis_screen or f.get("skin_status") == "COLD_CLAMMY":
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
    labs += district_profile.labs_for(a.district_flags)
    if not labs and a.risk != "GREEN":
        labs = ["CBC", "Renal function tests"]
    return list(dict.fromkeys(labs))


def teaching_pearl(a: Assessment, f: Dict, scenario: str, bed: Dict) -> str:
    drain_high = (f.get("drain_output_ml") or 0) >= 200
    leak = any("anastomotic leak" in x for x in a.postop_flags)
    if leak:
        p = ("A pulse that climbs round after round, with a rising temperature or drain output, is the earliest sign of an "
             "anastomotic leak, often days before the abdomen gives it away. Tell the registrar now, send CRP and lactate, "
             "and check the drain fluid; don't wait for the BP to fall.")
    elif a.sepsis_alert and a.acute_abdomen:
        p = "qSOFA ≥ 2 with a rigid abdomen: think perforation. Start the sepsis bundle within 1 h and get an early surgical review."
    elif a.sepsis_alert:
        p = "qSOFA ≥ 2: run the Sepsis Six within the hour: oxygen, cultures, IV antibiotics, fluids, lactate, urine output."
    elif a.sepsis_screen:
        p = ("Fever with a fast pulse is sepsis until proven otherwise: find the source, send cultures and lactate, and give "
             "the first antibiotic within the hour. 'Aspirate before antibiotics' is for stable patients only. "
             "Paracetamol hides the fever, not the infection: watch the pulse and breathing rate on the next rounds.")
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
        "Bed P-22, left calf 4 cm bigger than the right, tender along the deep veins, pitting oedema, urine output 90 ml in 6 hours, drain output 250 ml, NG output 450 ml",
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
    # District profile demo (set the district to East Godavari first): the extra finger-prick sugar is asked for,
    # and 236 mg/dl, above the 140-180 target, turns a GREEN round AMBER and alerts the senior resident.
    "P-19": {"scenario": "POST_OP", "turns": [
        "Bed P-19, BP 136 by 84, pulse 86, resp rate 16, sats 97 on room air, temp 99, alert",
        "Urine output 380 ml in 6 hours, no calf swelling, no DVT risk factors",
        "Sugar 236, Hb 11.2",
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


# Ways a doctor asks for a patient's history: English, Hinglish / Telugu in Latin letters, and Hindi, Telugu,
# Kannada and Tamil script (typed, or Wispr Flow). Indic words are matched without \b: their vowel signs are
# not word characters to Python's regex, so a word boundary can fall inside a word.
_BRIEF_WORDS = (r"\b(?:history|histories|hx|brief|briefing|background|details?|summary|summari[sz]e|overview|rundown|"
                r"recap|handover|hand over|story|tell me about|what about|update on|what happened|what'?s going on|"
                r"what is going on|who is|who's|case|patient info|watch (?:out )?for|"
                r"itihaas|itihas|batao|bataiye|bataao|bata do|bataye|kahani|jankari|jaankari|kya hua|"
                r"charitra|cheppu|cheppandi|gurinchi|vivaralu)\b"
                r"|हिस्ट्री|इतिहास|बताओ|बताइए|बताइये|बताएं|जानकारी|कहानी|के बारे में"
                r"|హిస్టరీ|చరిత్ర|చెప్పు|చెప్పండి|గురించి|వివరాలు"
                r"|ಹಿಸ್ಟರಿ|ಇತಿಹಾಸ|ಹೇಳಿ|ஹிஸ்டரி|வரலாறு|சொல்லு|சொல்லுங்க")
_ANY_BED = r"\b(?:bed\s*(?:number\s*|no\.?\s*)?)?([cp])\s*[-.]?\s*(\d{1,3})\b"
_FILLER = r"\b(?:bed|number|no|please|the|of|for|in|on|give|me|patient|okay|ok|hey|now|next|go|to|wardy)\b"

# "C" and "P" as they come out of speech recognition or Indic typing: "see 18", "सी 18", "సి 18", "पी-22".
_BED_LETTER = [(r"(?:सी|సి|సీ|ಸಿ|ಸೀ|சி|சீ)", "c"), (r"(?:पी|పి|పీ|ಪಿ|ಪೀ|பி|பீ)", "p"), (r"\bbed\s+(?:see|sea)\b", "bed c")]
# "see" / "sea" alone is read as C only when the doctor is asking for a history ("history of see 18"),
# so "I'll see 2 more" is never taken for a bed.
_SEE = (r"\b(?:see|sea)\b", "c")
_INDIC_DIGITS = str.maketrans("०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯೦೧೨೩೪೫೬೭೮೯", "0123456789" * 3)
_BED_UNITS = {"zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9}
_BED_TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19}
_BED_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUM_WORDS = "|".join(list(_BED_UNITS) + list(_BED_TEENS) + list(_BED_TENS))


def _words_to_bed_number(words: str) -> Optional[str]:
    """'eighteen' -> '18', 'twenty two' -> '22', 'zero eight' / 'oh eight' -> '8'. None if it isn't a bed number."""
    w = words.split()
    if len(w) == 1:
        n = _BED_UNITS.get(w[0], _BED_TEENS.get(w[0], _BED_TENS.get(w[0])))
        return None if n is None or w[0] in ("zero", "oh") else str(n)
    if len(w) == 2 and w[0] in _BED_TENS and w[1] in _BED_UNITS and w[1] not in ("zero", "oh"):
        return str(_BED_TENS[w[0]] + _BED_UNITS[w[1]])
    if len(w) == 2 and w[0] in ("zero", "oh") and w[1] in _BED_UNITS:
        return str(_BED_UNITS[w[1]])
    return None


def _normalise_bed_words(t: str, asking: bool = False) -> str:
    """Spoken or Indic-script bed names in the form the bed regex reads: 'see eighteen' -> 'c 18'."""
    t = t.translate(_INDIC_DIGITS)
    for pat, letter in _BED_LETTER + ([_SEE] if asking else []):
        t = re.sub(pat + r"(?=\s*[-.]?\s*(?:\d|(?:" + _NUM_WORDS + r")\b))", f" {letter} ", t)

    def num(m):
        n = _words_to_bed_number(m.group(2))
        return f"{m.group(1)} {n}" if n else m.group(0)
    return re.sub(rf"\b([cp])\s*[-.]?\s*((?:{_NUM_WORDS})(?:\s+(?:{_NUM_WORDS}))?)\b", num, t)


def briefing_target(text: str, current_bed: str) -> Optional[str]:
    """Bed to brief on, or None. Asked for ("history of bed C-14", "brief me on P 8", "C-18 ka history batao",
    "सी 18 की हिस्ट्री बताओ") or just a bed named on its own ("Bed P-22"). Only call this when the turn carried
    no clinical values."""
    asking = bool(re.search(_BRIEF_WORDS, text.lower()))
    t = _normalise_bed_words(text.lower(), asking)
    m = re.search(_ANY_BED, t)
    bed = f"{m.group(1).upper()}-{int(m.group(2)):02d}" if m else None
    if asking:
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


# Clinical words in the histories and "watch for" notes that a translator could garble; a briefing in Telugu or
# Hindi keeps them in English, as a doctor would say them. Only those present in the text are used.
BRIEFING_KEEP_TERMS = [
    "anastomotic leak", "anastomosis", "ileus", "flatus", "bilious", "faeculent", "pancreatic fistula", "fistula",
    "drain fluid amylase", "serum amylase", "amylase", "sentinel bleed", "haemorrhage", "delayed gastric emptying",
    "blood glucose", "sliding-scale insulin", "insulin", "metformin", "hip precautions", "dislocation",
    "VTE prophylaxis", "sciatic nerve", "physiotherapy", "cholangitis", "liver abscess", "lactate",
    "blood cultures", "antibiotics", "ultrasound", "LFTs", "lipase", "CURB-65", "urea", "bronchospasm", "COPD",
    "wheeze", "wheezing", "consolidation", "chest X-ray", "haematocrit", "platelet count", "platelets",
    "NS1", "NSAIDs", "dengue", "collection", "port sites", "clamp trial", "epidural", "spinal anaesthesia",
    "general anaesthesia", "nil by mouth", "IV fluids", "IV antibiotics", "creatinine", "Doppler", "triage",
]


def briefing_keep_terms(bed: Dict, text: str) -> List[str]:
    """Phrases in this briefing to keep in English when it is translated: the patient's name, operation,
    diagnosis, drains, background and allergy, and the clinical words above that appear in the text."""
    h = bed.get("history") or {}
    if isinstance(h, str):
        import json
        h = json.loads(h)
    own = [bed.get("patient_name"), bed.get("admitting_diagnosis"), h.get("procedure"), h.get("indication"),
           h.get("anaesthesia"), *(h.get("comorbidities") or []), *(h.get("drains") or []), *(h.get("lines") or [])]
    if (bed.get("allergies") or "None") != "None":
        own.append(bed["allergies"])
    low = text.lower()
    return [t for t in dict.fromkeys(x for x in own + BRIEFING_KEEP_TERMS if x) if t.lower() in low]


def briefing(bed: Dict, latest: Optional[Dict] = None, history: Optional[List[Dict]] = None) -> Dict:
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
    tr = trends(history or [])
    said = trend_sentence(tr)
    if said:
        n = min(3, len(history))
        spoken.append(f"Over the last {n} rounds, {said[:1].lower() + said[1:]}" if n > 2 else
                      f"Since the previous round, {said[:1].lower() + said[1:]}")
        sections.append(("Trend over the last rounds", said))
        alert = trend_alert(tr, bed) if post_op else None
        if alert:
            spoken.append(f"Warning: {alert[:1].lower() + alert[1:]}")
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
            "sections": [{"label": l, "text": t} for l, t in sections], "trends": tr}


# ---------------------------------------------------------------------------
# Ward questions: "who's sickest", "any alerts", "what's pending", "acknowledge P-22", "help".
# Asked only of a turn that carries no clinical values, and checked before the history request,
# because "who is" and "summary" also ask for one patient's history.
# ---------------------------------------------------------------------------

_WARD_INTENTS = [
    ("handover", r"\b(?:hand ?over|hand-over|handoff|hand off|shift (?:summary|report|handover)|sign ?out|"
                 r"night (?:summary|report)|end of (?:shift|duty) (?:summary|report))\b"),
    ("drug", None),  # a drug named with an order or a question: see find_drugs()
    ("allergy", r"\b(?:allerg(?:y|ies|ic)|drug reaction)\b"),
    ("whatsapp", r"\b(?:whats ?app|watsapp|whatsup|what's app)\b|\bsend (?:the |this )?(?:alert|escalation|isbar)\b"),
    ("ack", r"\b(?:acknowledge[sd]?|acknowledging|ack|accept(?:ed)? (?:the )?(?:alert|escalation)|alert (?:seen|noted)|"
            r"i(?:'ll| will) (?:see|review) (?:him|her|them|the patient|bed)|on my way|coming to see)\b"),
    ("alerts", r"\b(?:alerts|(?:any|open|the|pending|new) alert|escalations?|alarms?|any(?:one| one|body)? (?:red|critical|crashing|deteriorating)|"
               r"who(?:'s| is)? (?:red|critical|crashing|deteriorating)|red beds?|amber beds?)\b"),
    ("pending", r"\b(?:pending|outstanding|left to (?:do|see|round)|still to (?:do|see|round)|who(?:'s| is) left|"
                r"what(?:'s| is) left|remaining|not (?:yet )?(?:seen|rounded)|to ?do list|unfinished)\b"),
    ("sickest", r"\b(?:sickest|most (?:unwell|sick|ill|critical|serious)|worst|who (?:should|do) i see first|see first|"
                r"priorit(?:y|ies|i[sz]e)|triage the ward|ward (?:summary|overview|status|round ?up|list)|"
                r"(?:how is|how's) the ward|run (?:the|through the) (?:list|ward|beds)|list (?:the|all) (?:beds|patients)|"
                r"all (?:beds|patients)|whole ward|sabse (?:bimar|serious|kharab|sick)|kaun sabse|"
                r"evaru (?:ekkuva|serious))\b"),
    ("help", r"^\s*(?:help|hello|hi|hey|hey wardy|ok wardy|wardy|what can (?:i|you) (?:say|do)|commands?|"
             r"how (?:do|does) (?:i|this|it) work|what do i say)\W*$|\bwhat can (?:i|you) (?:say|do)\b|\bhelp me\b"),
]


def ward_intent(text: str) -> Optional[str]:
    t = (text or "").lower().strip()
    for name, pat in _WARD_INTENTS:
        if name == "drug":
            if find_drugs(t):
                return name
        elif re.search(pat, t):
            return name
    return None


_RISK_ORDER = {"RED": 0, "AMBER": 1, "GREEN": 2}


def sickest_first(beds: List[Dict]) -> List[Dict]:
    """RED before AMBER before GREEN; within a colour, open alerts first, then the higher NEWS2."""
    return sorted(beds, key=lambda b: (_RISK_ORDER.get(b.get("risk_level"), 3), -(b.get("open_escalations") or 0),
                                       -(b.get("latest_news2") or 0), b["bed_id"]))


HELP_TEXT = ("You can say: a bed's vitals, for example pulse 110, BP 100 by 70, sats 94 on room air. "
             "Or: history of bed P-22. Why is C-08 red. Who is sickest. Any alerts. What is pending. "
             "Acknowledge P-22. Can I give amoxicillin to C-14. Handover. Confirm, or cancel.")


# ---------------------------------------------------------------------------
# Drug safety: a drug the doctor is about to give, checked against the bed's recorded allergy and today's kidneys.
# WardGuard never records or suggests an order; it only says whether something on record argues against it.
# ---------------------------------------------------------------------------

DRUG_CLASSES: Dict[str, List[str]] = {
    "penicillin": ["penicillin", "amoxicillin", "amoxycillin", "amoxyclav", "amoxiclav", "co-amoxiclav", "augmentin",
                   "ampicillin", "cloxacillin", "flucloxacillin", "piperacillin", "pip taz", "piptaz", "pip-taz", "tazobactam",
                   "benzathine", "benzylpenicillin"],
    "cephalosporin": ["ceftriaxone", "cefotaxime", "cefuroxime", "cefazolin", "cephalexin", "cefalexin", "cefixime",
                      "cefoperazone", "ceftazidime", "cefepime", "cefpodoxime", "cefadroxil"],
    "carbapenem": ["meropenem", "imipenem", "ertapenem"],
    "sulfonamide": ["cotrimoxazole", "co-trimoxazole", "septran", "bactrim", "sulfamethoxazole", "sulfasalazine",
                    "sulfadiazine", "trimethoprim-sulfamethoxazole"],
    "nsaid": ["ibuprofen", "diclofenac", "ketorolac", "aspirin", "naproxen", "aceclofenac", "mefenamic acid",
              "indomethacin", "etoricoxib", "piroxicam", "nimesulide", "combiflam", "voveran"],
    "fluoroquinolone": ["ciprofloxacin", "levofloxacin", "ofloxacin", "moxifloxacin", "norfloxacin"],
    "aminoglycoside": ["gentamicin", "amikacin", "tobramycin"],
    "other": ["paracetamol", "acetaminophen", "dolo", "metronidazole", "vancomycin", "ondansetron", "pantoprazole",
              "heparin", "enoxaparin", "insulin", "furosemide", "frusemide", "morphine", "tramadol", "azithromycin",
              "clindamycin", "doxycycline", "linezolid", "metoclopramide", "tranexamic acid", "potassium chloride"],
}
_DRUG_TO_CLASS = {d: c for c, ds in DRUG_CLASSES.items() for d in ds}
_DRUG_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(d) for d in _DRUG_TO_CLASS), key=len, reverse=True)) + r")\b")
# which recorded allergy words rule out (STOP) or call for care with (CAUTION) each drug class
_ALLERGY_RULES = [
    (r"penicillin|amoxi|ampicillin|augmentin|beta.?lactam", {"penicillin": "STOP", "cephalosporin": "CAUTION", "carbapenem": "CAUTION"}),
    (r"cephalosporin|ceftriaxone|cef", {"cephalosporin": "STOP", "penicillin": "CAUTION"}),
    (r"sulfa|sulpha|sulphonamide|sulfonamide|septran|cotrimoxazole|bactrim", {"sulfonamide": "STOP"}),
    (r"nsaid|aspirin|ibuprofen|diclofenac", {"nsaid": "STOP"}),
    (r"quinolone|ciprofloxacin|levofloxacin", {"fluoroquinolone": "STOP"}),
    (r"carbapenem|meropenem", {"carbapenem": "STOP"}),
]
_CLASS_NAME = {"penicillin": "a penicillin", "cephalosporin": "a cephalosporin", "carbapenem": "a carbapenem",
               "sulfonamide": "a sulfonamide (sulfa drug)", "nsaid": "an NSAID", "fluoroquinolone": "a fluoroquinolone",
               "aminoglycoside": "an aminoglycoside", "other": ""}


def find_drugs(text: str) -> List[str]:
    """Drug names in what was said, in order, each once: 'start amoxicillin 1 g IV' -> ['amoxicillin']."""
    out: List[str] = []
    for m in _DRUG_RE.finditer((text or "").lower()):
        if m.group(1) not in out:
            out.append(m.group(1))
    return out


def drug_check(drugs: List[str], allergies: str, aki: bool = False) -> List[Dict]:
    """One verdict per drug: STOP (the recorded allergy rules it out), CAUTION, or OK, with the reason in words."""
    alg = (allergies or "").strip()
    alg_l = alg.lower()
    none = alg_l in ("", "none", "nkda", "no known allergies", "nil")
    out = []
    for d in drugs:
        cls = _DRUG_TO_CLASS.get(d, "other")
        level, reasons = "OK", []
        if not none:
            if re.search(r"\b" + re.escape(d) + r"\b", alg_l):
                level = "STOP"; reasons.append(f"allergic to {d} itself")
            for pat, rule in _ALLERGY_RULES:
                if re.search(pat, alg_l) and cls in rule:
                    lv = rule[cls]
                    if lv == "STOP":
                        level = "STOP"; reasons.append(f"allergic to {alg.lower()}, and {d} is {_CLASS_NAME[cls]}")
                    elif level != "STOP":
                        level = "CAUTION"
                        reasons.append(f"allergic to {alg.lower()}; {d} is {_CLASS_NAME[cls]}, and a few people with that "
                                       "allergy react to it too. Check what the reaction was before giving it")
        if cls == "nsaid" and aki:
            if level == "OK":
                level = "CAUTION"
            reasons.append("the AKI flag is on for this bed: NSAIDs can make the kidneys worse")
        if cls == "aminoglycoside" and aki:
            if level == "OK":
                level = "CAUTION"
            reasons.append("the AKI flag is on: aminoglycosides are kidney-toxic, so dose by level and check creatinine")
        out.append({"drug": d, "class": cls, "level": level, "reasons": reasons})
    return out


def drug_sentence(bed_id: str, name: str, allergies: str, checks: List[Dict]) -> str:
    alg = allergies if (allergies or "").strip().lower() not in ("", "none") else "none recorded"
    parts = []
    for c in checks:
        if c["level"] == "STOP":
            parts.append(f"Stop. Do not give {c['drug']}: Bed {bed_id}, {name}, is " + "; ".join(c["reasons"]) +
                         ". Ask the senior for an alternative.")
        elif c["level"] == "CAUTION":
            parts.append(f"Caution with {c['drug']}: " + "; ".join(c["reasons"]) + ".")
        else:
            parts.append(f"No conflict on record for {c['drug']} in Bed {bed_id} (allergies: {alg}).")
    return " ".join(parts) + " WardGuard does not record orders: write it on the drug chart."

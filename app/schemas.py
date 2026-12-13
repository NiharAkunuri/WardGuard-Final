"""Pydantic v2 models. Layer 1 of WardGuard's two-layer data sanctity.

Every physiological range here mirrors a SQLite CHECK constraint in database.py.
If speech recognition mishears a vital (SpO2 "9", BP "920"), the request is
rejected here, before anything reaches the database.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# field -> (label spoken back to the doctor, min, max). Shared with the talkback builder.
RANGES = {
    "respiration_rate": ("respiratory rate", 4, 60),
    "spo2_percent": ("SpO2", 50, 100),
    "systolic_bp": ("systolic BP", 40, 260),
    "diastolic_bp": ("diastolic BP", 20, 180),
    "pulse_rate": ("pulse", 25, 240),
    "temperature_c": ("temperature", 30.0, 44.0),
    "gcs_score": ("GCS", 3, 15),
    "urine_output_6h_ml": ("urine output", 0, 5000),
    "drain_output_ml": ("drain output", 0, 5000),
    "ng_output_ml": ("NG output", 0, 5000),
    "calf_diff_cm": ("calf circumference difference", 0, 15),
    "glucose_mg_dl": ("blood sugar", 20, 600),
    "hb_g_dl": ("haemoglobin", 2.0, 25.0),
}

ABDOMEN_FLAGS = {"guarding", "rigidity", "distension", "free_fluid", "rebound_tenderness"}

ScenarioMode = Literal["CASUALTY", "POST_OP"]


class ClinicalFields(BaseModel):
    """All values a bedside round can capture. Everything is optional because a
    note is assembled over several voice turns; completeness is checked separately."""

    model_config = ConfigDict(extra="forbid")

    respiration_rate: Optional[int] = Field(None, ge=4, le=60)
    spo2_percent: Optional[int] = Field(None, ge=50, le=100)
    on_supplemental_o2: Optional[bool] = None
    systolic_bp: Optional[int] = Field(None, ge=40, le=260)
    diastolic_bp: Optional[int] = Field(None, ge=20, le=180)
    pulse_rate: Optional[int] = Field(None, ge=25, le=240)
    temperature_c: Optional[float] = Field(None, ge=30.0, le=44.0)
    temperature_unit: Optional[Literal["F", "C"]] = None  # unit the doctor spoke; value is stored in Celsius
    consciousness_acvpu: Optional[Literal["A", "C", "V", "P", "U"]] = None
    gcs_score: Optional[int] = Field(None, ge=3, le=15)
    urine_output_6h_ml: Optional[int] = Field(None, ge=0, le=5000)
    skin_status: Optional[Literal["WARM_DRY", "COLD_CLAMMY", "FEBRILE", "PALE"]] = None
    hydration_status: Optional[Literal["EUVOLEMIC", "DEHYDRATED", "OVERHYDRATED"]] = None
    abdomen_flags: List[str] = Field(default_factory=list)
    drain_output_ml: Optional[int] = Field(None, ge=0, le=5000)
    ng_output_ml: Optional[int] = Field(None, ge=0, le=5000)
    dvt_signs: Optional[bool] = None
    # District-profile checks (app/district_profile.py)
    glucose_mg_dl: Optional[int] = Field(None, ge=20, le=600)  # bedside finger-prick sugar
    hb_g_dl: Optional[float] = Field(None, ge=2.0, le=25.0)
    # Wells DVT criteria (see clinical_engine.WELLS_CRITERIA)
    calf_diff_cm: Optional[float] = Field(None, ge=0, le=15)  # cm bigger than the other calf
    wells_deep_vein_tenderness: Optional[bool] = None
    wells_entire_leg_swollen: Optional[bool] = None
    wells_pitting_oedema: Optional[bool] = None
    wells_collateral_veins: Optional[bool] = None
    wells_active_cancer: Optional[bool] = None
    wells_paralysis_or_cast: Optional[bool] = None
    wells_bedridden: Optional[bool] = None
    wells_previous_dvt: Optional[bool] = None
    wells_alternative_dx: Optional[bool] = None

    @field_validator("abdomen_flags")
    @classmethod
    def _known_flags(cls, v: List[str]) -> List[str]:
        bad = [f for f in v if f not in ABDOMEN_FLAGS]
        if bad:
            raise ValueError(f"unknown abdomen flags: {bad}")
        return sorted(set(v))

    @model_validator(mode="after")
    def _bp_order(self) -> "ClinicalFields":
        if self.systolic_bp is not None and self.diastolic_bp is not None:
            if self.systolic_bp <= self.diastolic_bp:
                raise ValueError("systolic_bp must be greater than diastolic_bp")
        return self


class TurnRequest(BaseModel):
    bed_id: str = Field(..., pattern=r"^[A-Z]-\d{1,3}$")
    scenario_mode: ScenarioMode
    transcript: str = Field(..., min_length=1, max_length=2000)
    language: str = Field("en-IN", max_length=10)


class ConfirmRequest(BaseModel):
    bed_id: str = Field(..., pattern=r"^[A-Z]-\d{1,3}$")
    voice_confirmed: bool = False


class BedRequest(BaseModel):
    bed_id: str = Field(..., pattern=r"^[A-Z]-\d{1,3}$")


class VteHistoryRequest(BaseModel):
    items: List[Literal["wells_active_cancer", "wells_previous_dvt", "wells_paralysis_or_cast", "wells_bedridden"]] = []


class KeyRequest(BaseModel):
    api_key: str = Field(..., min_length=8, max_length=300)


class WhatsAppConfig(BaseModel):
    senior: Optional[str] = Field(None, max_length=30)
    consultant: Optional[str] = Field(None, max_length=30)
    twilio_sid: Optional[str] = Field(None, max_length=64)
    twilio_token: Optional[str] = Field(None, max_length=128)
    twilio_from: Optional[str] = Field(None, max_length=30)
    meta_token: Optional[str] = Field(None, max_length=600)
    meta_phone_id: Optional[str] = Field(None, max_length=30)
    meta_template: Optional[str] = Field(None, max_length=100)


class DistrictProfileRequest(BaseModel):
    district: str = Field(..., min_length=2, max_length=80)
    state: Optional[str] = Field(None, max_length=80)
    use_claude: bool = True  # let Claude pick the checks from the district's figures; falls back to the fixed rule


class ModelRequest(BaseModel):
    model: str = Field(..., max_length=60)


class NoteReviewRequest(BaseModel):
    status: Literal["reviewed", "rejected", "draft"]
    reviewer: str = Field(..., min_length=2, max_length=80)


class NoteLookupRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=120, description="Operation or condition, e.g. 'thyroidectomy'")
    ward: Optional[Literal["POST_OP", "CASUALTY"]] = None
    stage: Literal["any", "day 0-1", "day 2-3", "day 4-7", "day 8+"] = "any"


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    language: str = Field("en-IN", max_length=10)
    translate: bool = False
    # phrases to keep in English when translating (a patient's operation, drugs, name): see voice.protect_terms
    keep_terms: List[str] = Field(default_factory=list, max_length=60)

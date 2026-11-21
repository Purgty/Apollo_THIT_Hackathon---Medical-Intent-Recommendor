"""Request, extraction and patient-profile models."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Gender = Literal["male", "female", "other"]


class UserContext(BaseModel):
    """Optional structured context from the user's profile. Takes precedence over the chat."""
    age: int | None = Field(None, ge=0, le=120)
    gender: Gender | None = None
    known_conditions: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list, description="Known allergies from the user's profile.")

    @field_validator("gender", mode="before")
    @classmethod
    def _norm_gender(cls, v):
        if v is None:
            return None
        v = str(v).strip().lower()
        return {"m": "male", "f": "female", "man": "male", "woman": "female"}.get(v, v)


_SPEAKER_RE = re.compile(r"(?im)(?:^|(?<=[.?!\s]))\b(doctor|dr|physician|assistant|pharmacist|patient|user|"
                         r"mother|father|parent|caregiver)\s*:\s*")
_DOCTOR_SPEAKERS = {"doctor", "dr", "physician", "assistant", "pharmacist"}


def split_transcript(text: str) -> tuple[str, str] | None:
    """'Doctor: ... Patient: ... Doctor: ...' -> (patient lines, doctor lines); None if no speaker labels."""
    parts = _SPEAKER_RE.split(text)
    if len(parts) < 3:
        return None
    user, doctor = [], []
    for speaker, line in zip(parts[1::2], parts[2::2]):
        (doctor if speaker.lower() in _DOCTOR_SPEAKERS else user).append(line.strip())
    if not user or not doctor:
        return None
    return " ".join(user), " ".join(doctor)


class RecommendRequest(BaseModel):
    user_query: str = Field(..., min_length=1,
                            description="What the user asked / described. A full 'Doctor: … Patient: …' transcript "
                                        "is also accepted and split automatically.")
    doctor_response: str = Field("", description="The doctor's / assistant's advice.")
    context: UserContext = Field(default_factory=UserContext)
    top_k: int = Field(8, ge=5, le=10)
    split_from_transcript: bool = Field(False, description="Set when user_query was a transcript and got split.")

    @model_validator(mode="after")
    def _split_transcript(self):
        if not self.doctor_response.strip():
            split = split_transcript(self.user_query)
            if split:
                self.user_query, self.doctor_response = split
                self.split_from_transcript = True
        return self


class MedicineMention(BaseModel):
    name: str = Field(..., description="Medicine as written: generic salt or brand name.")
    strength: str | None = Field(None, description="e.g. '40 mg', '500mg', '0.05%'.")
    form: str | None = Field(None, description="e.g. tablet, syrup, cream, inhaler.")


class ExtractedIntent(BaseModel):
    """What the extractor (LLM or rules) reads from the two texts. Every field optional."""
    age: int | None = None
    age_inferred: bool = Field(False, description="Age not stated; inferred from words like 'baby'.")
    gender: Gender | None = None
    pregnant: bool | None = None
    breastfeeding: bool | None = None
    symptoms: list[str] = Field(default_factory=list, description="e.g. 'dry cough', 'dandruff'.")
    conditions: list[str] = Field(default_factory=list,
                                  description="Diagnosed or chronic conditions, e.g. 'diabetes', 'asthma'.")
    advised_medicines: list[MedicineMention] = Field(default_factory=list,
                                                     description="Specific salts/brands the doctor suggested.")
    advised_classes: list[str] = Field(default_factory=list,
                                       description="Drug classes the doctor suggested, e.g. 'antihistamine'.")
    class_forms: dict[str, str] = Field(default_factory=dict,
                                        description="Form given with a class, e.g. {'corticosteroid': 'lotion'}.")
    avoid: list[str] = Field(default_factory=list,
                             description="Drugs/classes/ingredients the doctor said to avoid.")
    allergies: list[str] = Field(default_factory=list, description="Allergies to drugs or ingredients.")
    current_medications: list[str] = Field(default_factory=list)
    preferred_forms: list[str] = Field(default_factory=list, description="e.g. 'syrup', 'gel', 'tablet'.")
    product_needs: list[str] = Field(default_factory=list,
                                     description="Non-drug needs, e.g. 'anti-dandruff shampoo', 'sunscreen'.")
    medicine_systems: list[str] = Field(default_factory=list,
                                        description="Preferred system: 'ayurvedic' (incl. herbal/natural), 'homeopathic'.")
    dietary: list[str] = Field(default_factory=list,
                               description="Dietary constraints: vegetarian, vegan, gluten-free, sugar-free.")

    @field_validator("age", mode="before")
    @classmethod
    def _int_age(cls, v):
        if v in (None, ""):
            return None
        try:
            return int(float(str(v).split()[0]))
        except (ValueError, IndexError):
            return None


class PatientProfile(BaseModel):
    """Context + extraction merged into one view of the patient (see intent/merge.py)."""
    age: int | None = None
    gender: Gender | None = None
    conditions: list[str] = Field(default_factory=list, description="Canonical condition keys.")
    unrecognised_conditions: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    current_medications: list[str] = Field(default_factory=list)
    condition_sources: dict[str, str] = Field(default_factory=dict, description="condition -> context|conversation")
    notes: list[str] = Field(default_factory=list, description="Conflicts and assumptions, shown in output.")

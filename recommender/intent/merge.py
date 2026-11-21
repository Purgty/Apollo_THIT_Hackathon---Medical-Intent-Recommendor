"""
Merge structured user context with what was extracted from the conversation.

Rules:
  1. Conditions/allergies/avoid lists are UNIONED — a safety constraint from either source applies.
  2. For single facts (age, gender) structured context wins; a disagreement is recorded in notes.
  3. Pregnancy / breastfeeding / dietary flags become conditions so the same rule engine handles them.
  4. Current medications in certain classes imply risk states (e.g. blood thinner -> bleeding risk).
"""

from __future__ import annotations

from recommender.catalog.normalize import IngredientNormalizer
from recommender.intent.schema import ExtractedIntent, PatientProfile, UserContext
from recommender.knowledge.conditions import MEDICATION_IMPLIES, resolve_condition
from recommender.knowledge.drug_classes import DRUG_CLASSES, atc_in, resolve_class

_DIETARY_TO_CONDITION = {"vegetarian": "vegetarian", "vegan": "vegan", "gluten free": "celiac disease",
                         "gluten-free": "celiac disease", "sugar free": "diabetes", "sugar-free": "diabetes"}


def _add(profile: PatientProfile, key: str, source: str) -> None:
    if key not in profile.conditions:
        profile.conditions.append(key)
        profile.condition_sources[key] = source


def merge(context: UserContext, extracted: ExtractedIntent, norm: IngredientNormalizer) -> PatientProfile:
    p = PatientProfile()

    # --- single facts: context wins -----------------------------------------------
    p.age = context.age if context.age is not None else extracted.age
    if context.age is None and extracted.age_inferred:
        p.notes.append("Age not stated; the conversation mentions a baby/infant, so child safety rules "
                       "were applied. Provide the age for precise filtering.")
    if context.age is not None and extracted.age is not None and abs(context.age - extracted.age) > 1:
        p.notes.append(f"Age differs: profile says {context.age}, conversation says {extracted.age}; "
                       f"using {context.age}.")
    p.gender = context.gender or extracted.gender
    if context.gender and extracted.gender and context.gender != extracted.gender:
        p.notes.append(f"Gender differs: profile says {context.gender}, conversation says "
                       f"{extracted.gender}; using {context.gender}.")

    # --- conditions: union -----------------------------------------------------------
    for source, items in (("context", context.known_conditions), ("conversation", extracted.conditions)):
        for c in items:
            key = resolve_condition(c)
            if key:
                _add(p, key, source)
            elif c.strip() and c.strip().lower() not in p.unrecognised_conditions:
                p.unrecognised_conditions.append(c.strip().lower())
    if extracted.pregnant:
        _add(p, "pregnancy", "conversation")
    if extracted.breastfeeding:
        _add(p, "breastfeeding", "conversation")
    for d in extracted.dietary:
        key = _DIETARY_TO_CONDITION.get(d.strip().lower())
        if key:
            _add(p, key, "conversation")
    if "pregnancy" in p.conditions and p.gender == "male":
        p.notes.append("Pregnancy mentioned for a male profile; pregnancy rules applied anyway (safer).")

    # --- allergies / avoid: union, de-duplicated --------------------------------------
    p.allergies = sorted({a.strip().lower() for a in [*context.allergies, *extracted.allergies] if a.strip()})
    p.avoid = sorted({a.strip().lower() for a in extracted.avoid if a.strip()})

    # --- current meds -> implied risk states --------------------------------------------
    p.current_medications = sorted({m.strip().lower() for m in extracted.current_medications if m.strip()})
    for med in p.current_medications:
        cls = resolve_class(med)
        codes = DRUG_CLASSES[cls][0] if cls else norm.resolve(med).atc_codes
        for implied_cls, cond in MEDICATION_IMPLIES.items():
            if (cls == implied_cls) or atc_in(codes, DRUG_CLASSES[implied_cls][0]):
                _add(p, cond, "conversation")
                p.notes.append(f"Takes {med} ({implied_cls}): applying '{cond}' cautions.")
    return p

"""
Scoring and final selection.

score = 0.55 * relevance tier          (how directly it follows the advice: exact salt > class > symptom)
      + 0.15 * form fit                (preferred dosage form / route)
      + 0.15 * patient fit             (age-appropriate form, sugar-free for diabetics, ... from safety 'prefer')
      + 0.15 * advice/OTC fit          (doctor-named -> full; self-care suggestions prefer OTC)
      - 0.05 * number of warnings

Selection (greedy, round-robin over intents so every piece of advice gets represented):
  * near-duplicates collapsed: same brand + same ingredients + same strength + same form
  * at most 2 per brand, at most 3 per identical ingredient-set+strength
  * within an intent, alternate price bands (mid / budget / premium) among near-equal scores
Weights are a starting point; tune them against the eval set (recommender/eval).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from recommender.intent.schema import ExtractedIntent, PatientProfile

W_TIER, W_FORM, W_PATIENT, W_ADVICE, W_WARN = 0.55, 0.15, 0.15, 0.15, 0.05
CHILD_FORMS = {"syrup", "suspension", "drops", "chewable", "powder"}
TOPICAL_GROUPS = {"gel", "cream", "ointment", "lotion", "spray", "patch"}
FORM_ALIASES = {"tablet": {"tablet"}, "capsule": {"capsule"}, "syrup": {"syrup", "suspension"},
                "suspension": {"suspension", "syrup"}, "drops": {"drops"}, "gel": {"gel"},
                "cream": {"cream", "ointment"}, "ointment": {"ointment", "cream"}, "lotion": {"lotion"},
                "spray": {"spray"}, "inhaler": {"inhaler"}, "powder": {"powder"}, "shampoo": {"shampoo"},
                "wash": {"wash"}, "chewable": {"chewable"}, "lozenge": {"lozenge"}, "patch": {"patch"}, "cosmetic": {"cosmetic", "lotion", "cream"}}


def _form_fit(row, wanted: set[str]) -> float:
    if row["route"] == "parenteral" and "injection" not in wanted:
        return 0.0   # self-purchase recommendations: injections only when explicitly advised
    if not wanted:
        return 0.6
    ok = set().union(*(FORM_ALIASES.get(w, {w}) for w in wanted))
    if row["form_group"] in ok:
        return 1.0
    if wanted <= TOPICAL_GROUPS and row["route"] == "oral":
        return 0.0
    return 0.2


def _patient_fit(row, profile: PatientProfile) -> float:
    fit = 0.5 + 0.25 * min(len(row["fit_reasons"]), 2)
    age = profile.age
    if age is not None and age < 12 and row["route"] == "oral":
        fit = max(fit, 1.0) if (row["tag_paediatric"] or row["form_group"] in CHILD_FORMS) else (0.1 if age < 6 else 0.4)
    if age is not None and age >= 12 and row["tag_paediatric"]:
        fit = 0.1
    return min(fit, 1.0)


def score(cands: pd.DataFrame, it: ExtractedIntent, profile: PatientProfile) -> pd.DataFrame:
    # Form preference belongs to the item it was said with: "ambroxol tablets and a saline SPRAY"
    # must not penalise ambroxol tablets for not being a spray.
    global_forms = set(it.preferred_forms)
    med_forms = {f"med:{m.name}": m.form for m in it.advised_medicines if m.form}
    class_forms = {f"class:{k}": v for k, v in it.class_forms.items()}
    loose = global_forms if not it.product_needs else set()   # forms likely refer to the needs

    def wanted_for(intent: str) -> set[str]:
        if intent in med_forms:
            return {med_forms[intent]}
        if intent in class_forms:
            return {class_forms[intent]}
        if intent.startswith(("med:", "class:")):
            return loose
        return global_forms

    c = cands.copy()
    c["form_fit"] = [_form_fit(r, wanted_for(r["intent"])) for _, r in c.iterrows()]
    c["patient_fit"] = [_patient_fit(r, profile) for _, r in c.iterrows()]
    # doctor-named -> 1.0; accessories -> 0.2 (supportive, shown after medicines); self-care
    # suggestions prefer OTC (Apollo's Rx flag also covers cetirizine etc., so only a mild penalty)
    c["advice_fit"] = np.where(c["priority"] <= 1, 1.0,
                               np.where(c["accessory"], 0.2, np.where(c["is_rx"], 0.5, 1.0)))
    c["score"] = (W_TIER * c["tier"] + W_FORM * c["form_fit"] + W_PATIENT * c["patient_fit"]
                  + W_ADVICE * c["advice_fit"] - W_WARN * c["warnings"].map(len)
                  # can't verify an allergy: rank clearly below products we could check
                  - 0.15 * c["warnings"].map(lambda ws: any("check the label" in w for w in ws))
                  # prices under Rs 2 are catalog errors (e.g. "Pacimol 100's Rs 0.97"): rank down
                  - 0.1 * (c["price"] < 2)
                  # same salt, different purpose: zinc-oxide SUNSCREEN for a nappy rash
                  - 0.25 * ((c["name"] + " " + c["product_type"]).str.contains(SUNSCREEN_RE)
                            & (not _wants_sun(it)))).round(4)
    return c


SUNSCREEN_RE = r"(?i)\bsun\s*screen|\bsunblock|\bspf\b|\bsun\s*(?:stop|protect)"


def _wants_sun(it: ExtractedIntent) -> bool:
    text = " ".join([*it.symptoms, *it.conditions, *it.product_needs, *it.advised_classes]).lower()
    return bool(re.search(r"sun|spf|tan\b|uv\b", text))


def _price_band(price: float, q1: float, q2: float) -> str:
    return "budget" if price <= q1 else "premium" if price > q2 else "mid-range"


def select(c: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Pick top_k with intent coverage, brand/strength diversity and a price-band spread."""
    if c.empty:
        return c
    c = c.sort_values("score", ascending=False)
    c["strength_sig"] = c["molecules_raw"].fillna("")
    c["dup_key"] = c["brand"] + "|" + c["ingredients"].map("|".join) + "|" + c["strength_sig"] + "|" + c["form_group"]
    c = c.drop_duplicates("dup_key")

    queues: dict[str, pd.DataFrame] = {}
    intent_prio: dict[str, int] = {}
    for intent, grp in c.groupby("intent", sort=False):
        q1, q2 = grp["price"].quantile([1 / 3, 2 / 3]).tolist()
        grp = grp.assign(price_band=[_price_band(p, q1, q2) for p in grp["price"]])
        # tie-breakers among equal scores: OTC before Rx, then cheaper
        queues[intent] = grp.sort_values(["score", "is_rx", "price"], ascending=[False, True, True])
        intent_prio[intent] = int(grp["priority"].min())
        if grp["accessory"].all():
            intent_prio[intent] = 9   # accessories (thermometer, steam inhaler) only fill leftover slots
    order = sorted(queues, key=lambda k: (intent_prio[k], -queues[k]["score"].iloc[0]))

    picked, picked_ids = [], set()
    brand_n, combo_n = Counter(), Counter()
    bands_by_intent: dict[str, Counter] = defaultdict(Counter)
    pointer = {k: 0 for k in order}

    def take(relaxed: bool) -> bool:
        progressed = False
        for intent in order:
            if len(picked) >= top_k:
                return progressed
            q = queues[intent]
            best_score = None
            choice = None
            for i in range(pointer[intent], len(q)):
                r = q.iloc[i]
                if r["product_id"] in picked_ids:
                    continue
                if not relaxed and (brand_n[r["brand"]] >= 2 or combo_n[r["strength_sig"]] >= 3):
                    continue
                if best_score is None:
                    best_score, choice = r["score"], i
                # among near-equal scores prefer the least-represented price band for this intent
                if r["score"] < best_score - 0.06:
                    break
                if bands_by_intent[intent][r["price_band"]] < bands_by_intent[intent][q.iloc[choice]["price_band"]]:
                    choice = i
            if choice is None:
                continue
            r = q.iloc[choice]
            picked.append(r)
            picked_ids.add(r["product_id"])
            brand_n[r["brand"]] += 1
            combo_n[r["strength_sig"]] += 1
            bands_by_intent[intent][r["price_band"]] += 1
            progressed = True
        return progressed

    # Doctor-named / explicitly requested intents (priority <= 2) fill first; symptom-derived
    # suggestions (priority 3-4) only take the slots that are left.
    # Accessories (priority 9) come last of all, after even the relaxed-diversity pass.
    all_intents = order
    advice = [k for k in all_intents if intent_prio[k] <= 2]
    self_care = [k for k in all_intents if 2 < intent_prio[k] < 9]
    accessories = [k for k in all_intents if intent_prio[k] == 9]
    for group, relaxed in ((advice, False), (self_care, False), (advice + self_care, True),
                           (accessories, False), (accessories, True)):
        order = group
        while len(picked) < top_k and take(relaxed=relaxed):
            pass
    out = pd.DataFrame(picked)
    return out.sort_values("score", ascending=False).reset_index(drop=True) if not out.empty else out

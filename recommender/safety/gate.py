"""
Safety gate: applies patient rules to candidate products BEFORE ranking.

Fail-closed principles:
  * an allergy/avoid term that can't be resolved to a class or ingredient is still matched as
    text against each product's ingredients, composition, key ingredient and name;
  * if the patient has drug allergies, Rx products whose composition is unknown are excluded;
  * blank catalog fields (age/gender/veg) are "unknown", never grounds for inclusion OR exclusion.

Output columns added to the candidate frame:
  excluded (bool), exclude_reasons (list[str]), warnings (list[str]), fit_reasons (list[str])
"""

from __future__ import annotations

import re

import pandas as pd

from recommender.catalog.normalize import IngredientNormalizer
from recommender.intent.schema import PatientProfile
from recommender.knowledge.conditions import AGE_RULES, CONDITIONS, MIN_AGE_YEARS, Rule
from recommender.knowledge.drug_classes import DRUG_CLASSES, atc_in, resolve_class

# Known cross-reactive families: allergy to the key class -> warn on these classes.
CROSS_REACTIVITY = {"penicillin": ("cephalosporin", "Possible cross-allergy with penicillins")}
# Allergy to aspirin implies sensitivity to other NSAIDs (aspirin-exacerbated disease).
ALLERGY_CLASS_EXPANSION = {"acetylsalicylic acid": "salicylate"}   # + all NSAIDs via the rule below
# Herbal/FMCG rubs rarely list molecules, only plant names. Wintergreen/gaultheria/gandhapura oil
# IS methyl salicylate, so an aspirin/NSAID allergy must also be matched against this text.
SALICYLATE_TEXT_RE = re.compile(r"wintergreen|gaultheria|gandhapura|salicyl", re.IGNORECASE)
# Pain rubs/sprays/balms with no listed composition usually contain salicylates or NSAIDs.
PAIN_RUB_RE = re.compile(r"\bpain\b|\bache|sprain|muscle|joint|arthrit|inflamm", re.IGNORECASE)
TOPICAL_FORMS = {"gel", "cream", "ointment", "spray", "lotion", "oil", "balm", "patch", "liquid"}


def _product_tag(row, tag: str) -> bool:
    if tag == "vegetarian":
        name = str(row.get("name", "")).lower()
        return bool(row.get("is_vegetarian", False)) or bool(re.search(r"\bveg(?:etarian|gie)?\b|vegicap|plant[\s-]?based|hpmc", name))
    return bool(row.get(f"tag_{tag}", False))


def _rule_matches(rule: Rule, row) -> bool:
    if rule.atc and atc_in(row["atc_codes"], rule.atc):
        return True
    if rule.ingredients and set(rule.ingredients) & set(row["ingredients"]):
        return True
    if rule.forms and row["route"] == "oral" and row["form_group"] in rule.forms:
        return not any(_product_tag(row, t) for t in rule.unless_tags)
    if rule.tags and any(_product_tag(row, t) for t in rule.tags):
        return True
    return False


class _Term:
    """An allergy/avoid term resolved to the most specific thing we can match on."""

    def __init__(self, raw: str, norm: IngredientNormalizer, kind: str):
        self.raw, self.kind = raw, kind
        self.cls = resolve_class(raw)
        r = norm.resolve(raw)
        self.ingredient = r.canonical if r.method != "unmapped" else None
        self.prefixes: tuple[str, ...] = DRUG_CLASSES[self.cls][0] if self.cls else ()
        if self.ingredient and not self.cls:
            # same ATC level-4 group as the allergen (amoxicillin -> J01CA penicillins)
            self.prefixes = tuple(sorted({c[:5] for c in r.atc_codes})) if kind == "allergy" else tuple(r.atc_codes)
            expand = ALLERGY_CLASS_EXPANSION.get(self.ingredient)
            if expand and kind == "allergy":
                self.prefixes += DRUG_CLASSES[expand][0]
            # allergy to ANY NSAID -> avoid all NSAIDs (cross-reactivity is common), incl. topical
            if kind == "allergy" and atc_in(r.atc_codes, DRUG_CLASSES["nsaid"][0]):
                self.prefixes += DRUG_CLASSES["nsaid"][0]
        # aspirin / salicylate / any-NSAID allergy -> also read plant-name text for salicylates
        self.salicylate_family = kind == "allergy" and (
            self.cls in ("nsaid", "salicylate") or atc_in(list(self.prefixes), DRUG_CLASSES["nsaid"][0]))
        self.text_re = re.compile(rf"\b{re.escape(raw.lower())}", re.IGNORECASE)
        head = raw.lower().split()[0] if raw.split() else ""
        # also match the distinctive first word: "aloe vera" -> "aloe" (catches "Aloe Barbadensis")
        self.head_re = (re.compile(rf"\b{re.escape(head)}\b", re.IGNORECASE)
                        if len(raw.split()) > 1 and len(head) >= 4 else None)

    def matches(self, row) -> bool:
        if self.prefixes and atc_in(row["atc_codes"], self.prefixes):
            return True
        if self.ingredient and self.ingredient in row["ingredients"]:
            return True
        if self.salicylate_family:
            hay = " ".join([row["composition"], row["key_ingredient"], row["name"], row["description"],
                            row["benefits"]])
            if SALICYLATE_TEXT_RE.search(hay):
                return True
        if self.cls or self.ingredient:
            # resolved terms match structurally only: text-matching "sulfa" would hit "zinc sulfate"
            return False
        # non-drug allergen (aloe vera, lanolin, fragrance...): search everything the catalog says
        hay = " ".join([" ".join(row["ingredients"]), row["composition"], row["key_ingredient"], row["name"],
                        row["description"], row["benefits"]])
        return bool(self.text_re.search(hay) or (self.head_re and self.head_re.search(hay)))

    @property
    def resolved(self) -> bool:
        return bool(self.cls or self.ingredient)

    @property
    def label(self) -> str:
        return self.cls or self.ingredient or self.raw


_NAME_STOP = {"power", "relief", "pain", "gel", "cream", "tablet", "tablets", "syrup", "spray", "oil", "plus", "forte",
              "extra", "strength", "fast", "new", "advanced", "ultra", "max", "active", "rapid", "kids", "baby", "care"}


_BRANDS: dict[str, list[str]] | None = None


def _brand_ingredients() -> dict[str, list[str]]:
    """Catalog brand token -> its usual ingredients (from sibling products that DO list molecules)."""
    global _BRANDS
    if _BRANDS is None:
        from recommender.config import BRANDS_PARQUET
        b = pd.read_parquet(BRANDS_PARQUET)
        _BRANDS = {t: list(i) for t, i, n in zip(b["brand_token"], b["ingredients"], b["n"]) if len(t) >= 4 and n >= 2}
    return _BRANDS


def _ingredients_from_name(name: str, norm: IngredientNormalizer) -> set[str]:
    found = set()
    toks = re.findall(r"[a-z]{4,}", name.lower())
    for tok in toks:
        if tok in _NAME_STOP:
            continue
        r = norm.resolve(tok)
        if r.method in ("synonym", "exact") and r.atc_codes:
            found.add(r.canonical)
    if not found and toks and toks[0] in _brand_ingredients():
        found.update(_brand_ingredients()[toks[0]])   # "Rexonac Gel" -> other Rexonac products' molecules
    return found


def apply_safety(cands: pd.DataFrame, profile: PatientProfile, norm: IngredientNormalizer) -> pd.DataFrame:
    rules: list[Rule] = []
    for key in profile.conditions:
        rules.extend(CONDITIONS[key].rules)
    if profile.age is not None:
        rules.extend(r for lo, hi, r in AGE_RULES if lo <= profile.age < hi)

    allergy_terms = [_Term(a, norm, "allergy") for a in profile.allergies]
    avoid_terms = [_Term(a, norm, "avoid") for a in profile.avoid]
    cross = [(CROSS_REACTIVITY[t.cls]) for t in allergy_terms if t.cls in CROSS_REACTIVITY]
    has_drug_allergy = any(t.cls or t.ingredient for t in allergy_terms)

    excluded, ex_reasons, warns, fits = [], [], [], []
    for _, row in cands.iterrows():
        ex, w, f = [], [], []
        if not row["ingredients"]:
            # catalog lists no ingredients: infer them from brand/drug names in the product name
            # ("Brufen Power Pain Relief Gel" -> ibuprofen), so allergy/avoid rules still apply
            inferred = _ingredients_from_name(row["name"], norm)
            if inferred:
                row = row.copy()
                row["ingredients"] = sorted(inferred)
                row["atc_codes"] = sorted({c for i in inferred for c in norm.resolve(i).atc_codes})
        if row.get("data_conflict"):
            ex.append("Catalog data conflict (drug ingredient listed on a food/home product)")
        for t in allergy_terms:
            if t.matches(row):
                ex.append(f"Allergy: {t.raw} ({t.label})" if t.label != t.raw else f"Allergy: {t.raw}")
        for t in avoid_terms:
            if t.matches(row):
                ex.append(f"Advised to avoid: {t.raw}")
        for cls, msg in cross:
            if atc_in(row["atc_codes"], DRUG_CLASSES[cls][0]):
                w.append(msg)
        if (not ex and not row["atc_codes"] and any(t.salicylate_family for t in allergy_terms)
                and row["form_group"] in TOPICAL_FORMS
                and PAIN_RUB_RE.search(f"{row['name']} {row['description']} {row['benefits']}")):
            ex.append("Pain-relief rub with unlisted composition (these usually contain salicylates/NSAIDs)")
        if has_drug_allergy and row["is_rx"] and not row["is_drug"]:
            ex.append("Composition unknown; cannot verify against allergies")
        no_info = not (row["ingredients"] or row["key_ingredient"] or row["composition"] or row["description"])
        for t in allergy_terms:
            if no_info and not ex and not row["is_drug"]:
                what = f"{t.raw} (and related ingredients)" if t.resolved else t.raw
                w.append(f"Ingredients not listed in catalog; check the label for {what} before use")
        if profile.gender == "male" and row["tag_women"] and not row["tag_men"]:
            ex.append("Women's product")
        if profile.gender == "female" and row["tag_men"] and not row["tag_women"]:
            ex.append("Men's product")
        if profile.age is not None and profile.age >= 12 and row["age_group"] in ("infant", "child"):
            ex.append("Paediatric product; patient is not a child")
        if profile.age is not None and profile.age < 12 and row["age_group"] in ("adult", "elderly"):
            ex.append("Adult product; patient is a child")
        elif (profile.age is not None and profile.age < 12 and row["route"] == "oral"
              and row["form_group"] in ("tablet", "capsule", "lozenge", "other") and not row["tag_paediatric"]
              and row["age_group"] not in ("child", "infant")):
            ex.append("Adult-dose or unknown oral form; a paediatric formulation is needed for a child")
        if profile.age is not None and profile.age < 6 and row["form_group"] == "lozenge":
            ex.append("Lozenges are a choking risk under 6")
        if profile.age is not None and profile.age < 16:
            for ing in row["ingredients"]:
                min_age = MIN_AGE_YEARS.get(ing)
                if min_age is not None and profile.age < min_age:
                    shown = f"{min_age:g} years" if min_age >= 1 else f"{min_age * 12:g} months"
                    ex.append(f"{ing.capitalize()} is not advised under {shown}")
        for r in rules:
            if _rule_matches(r, row):
                {"exclude": ex, "warn": w, "prefer": f}[r.action].append(r.reason)
        excluded.append(bool(ex))
        ex_reasons.append(ex)
        warns.append(list(dict.fromkeys(w)))
        fits.append(list(dict.fromkeys(f)))

    out = cands.copy()
    out["excluded"] = excluded
    out["exclude_reasons"] = ex_reasons
    out["warnings"] = warns
    out["fit_reasons"] = fits
    return out

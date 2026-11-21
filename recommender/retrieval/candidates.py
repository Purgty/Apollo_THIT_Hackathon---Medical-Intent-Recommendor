"""
Candidate generation: extracted intent -> candidate products, each tagged with WHY it's a candidate.

Every candidate carries: row, intent (which piece of advice/need it serves), tier (relevance
strength 0..1), match (reason text), substitute flag. Higher tiers = more direct evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from recommender.catalog.normalize import IngredientNormalizer
from recommender.intent.schema import ExtractedIntent
from recommender.knowledge.drug_classes import DRUG_CLASSES, atc_in
from recommender.knowledge.symptoms import SYMPTOMS
from recommender.ranking.rank import FORM_ALIASES
from recommender.retrieval.index import CatalogIndex, base_unit, parse_strength, same_strength

MAX_PER_INTENT = 600
# Needs too generic to search on their own; combined with the symptom instead.
GENERIC_NEEDS = {"supplements", "supplement", "products", "something", "medicine", "vitamins"}
# The product must actually BE the thing asked for: one of these must appear in its name/type/category.
HEAD_SYNONYMS = {
    "sunscreen": ("sunscreen", "sun screen", "spf", "sunblock", "sun block"),
    "moisturiser": ("moistur",), "moisturizer": ("moistur",),
    "shampoo": ("shampoo",), "serum": ("serum",), "spray": ("spray",), "lotion": ("lotion",),
    "wash": ("wash", "cleanser"), "lozenges": ("lozenge", "cough drop"), "ors": ("ors", "electrolyte", "rehydration"),
    "rub": ("vapour rub", "vapor rub", "vaporub", "cold rub", "chest rub", "balm"),   # not "hand rub"
    "inhaler": ("inhaler", "vaporizer", "vaporiser", "steamer"),
}
# Symptom-derived needs that are accessories (rank below medicines); other needs (moisturiser for
# dry skin, anti-dandruff shampoo) ARE the main recommendation and rank like explicit needs.
ACCESSORY_NEEDS = {"thermometer", "steam inhaler", "vapour rub", "hot cold pack", "heat patch", "knee support",
                   "back support belt", "lice comb", "sanitary pads", "pain relief spray", "saline nasal spray",
                   "cough lozenges", "throat lozenges", "gargle", "clove oil", "sensitivity toothpaste"}
# Self-care suggestions from symptoms: never injections; eye/ear products only for eye/ear symptoms;
# skin/hair symptoms only topical medicines (supplements come through the needs channel).
DEFAULT_SELF_CARE_ROUTES = {"oral", "topical", "nasal", "inhalation", "sublingual", "buccal", "dental", ""}
TOPICAL = {"topical"}
SYMPTOM_ROUTES = {
    "dry eyes": {"ophthalmic", "eye/ear"},
    "allergy": DEFAULT_SELF_CARE_ROUTES | {"ophthalmic", "eye/ear"},
    "cold": {"oral", "nasal", "inhalation", "topical"},
    "dandruff": TOPICAL, "dry skin": TOPICAL, "acne": TOPICAL, "hair fall": TOPICAL, "eczema": TOPICAL,
    "fungal infection": TOPICAL, "pigmentation": TOPICAL, "sun protection": TOPICAL, "lice": TOPICAL,
    "scabies": TOPICAL,
}
# Internal symptoms: medicines must be taken by mouth (a face wash wrongly listing rabeprazole
# was suggested for acidity before this).
ORAL_ROUTES = {"oral", "sublingual", "buccal"}
SYSTEMIC_SYMPTOMS = {"acidity", "gas", "constipation", "diarrhoea", "dehydration", "nausea", "stomach cramps",
                     "fever", "headache", "body ache", "toothache", "period pain", "cough", "dry cough", "wet cough",
                     "allergy", "fatigue", "vitamin d deficiency", "anaemia", "bone health", "low immunity",
                     "insomnia", "worms"}
# Product types that fit many body areas: results must mention the symptom (joint/knee/arthritis...)
AMBIGUOUS_NEEDS = {"pain relief gel", "pain relief spray", "antacid gel", "gargle", "hot cold pack", "heat patch",
                   "digestive", "clove oil"}
# "take vitamin B complex / iron / calcium" means something you swallow, not a cream
SUPPLEMENT_CLASSES = {"multivitamin", "vitamin d", "vitamin b complex", "vitamin c", "calcium supplement",
                      "iron supplement", "folic acid", "zinc supplement", "omega 3", "probiotic", "ors"}
for _s in SYSTEMIC_SYMPTOMS:
    SYMPTOM_ROUTES.setdefault(_s, ORAL_ROUTES | ({"dental"} if _s == "toothache" else set()))


@dataclass
class Candidate:
    row: int
    intent: str          # e.g. "med:pantoprazole", "class:antihistamine", "symptom:dry cough", "need:sunscreen"
    priority: int        # 0 = doctor-named salt ... 4 = symptom-derived need (used for slot allocation)
    tier: float
    match: str
    substitute: bool = False
    accessory: bool = False   # supportive item (thermometer, steam inhaler): ranked after medicines


def _strength_tier(want: tuple[float, str], value: float | None, unit: str | None) -> float:
    """Tier for 'same salt, other strength': 0.8 for the closest strengths, down to 0.55."""
    import math
    if value is None or not unit:
        return 0.6
    base = base_unit(unit)
    if base != want[1] or value <= 0:
        return 0.55
    ratio = abs(math.log(value / want[0]))     # 20 or 40 vs 30 -> ~0.29-0.41 ; 80 vs 30 -> 0.98
    return round(max(0.55, 0.8 - 0.15 * ratio), 3)


def _fmt_strength(v, u) -> str:
    return f"{v:g} {(u or '').lower()}".strip() if v is not None else ""


# Vegetarian alternatives for animal-sourced supplements: fish-oil omega-3 -> flaxseed / ALA / algal omega-3.
# (the safety gate still checks each one, e.g. softgels not labelled vegetarian are dropped)
FISH_OMEGA = "omega-3-triglycerides incl. other esters and acids"
PLANT_OMEGA_INGREDIENTS = ("flaxseed oil", "flax seed oil", "linseed oil", "virgin linseed oil",
                           "alpha linolenic acid", "alpha linolenic", "linolenic acid")
PLANT_OMEGA_NAME_RE = re.compile(r"flax|linseed|vegan omega|veg(?:etarian)? omega|algal|omega 3[- ]6[- ]9|omega 369",
                                 re.IGNORECASE)


class CandidateGenerator:
    def __init__(self, index: CatalogIndex, norm: IngredientNormalizer) -> None:
        self.ix = index
        self.norm = norm
        self.p = index.products

    # ---- doctor-named salts ---------------------------------------------------------------
    def from_medicines(self, it: ExtractedIntent) -> list[Candidate]:
        out: list[Candidate] = []
        advised = {m.name for m in it.advised_medicines}
        for med in it.advised_medicines:
            name, want = med.name, parse_strength(med.strength)
            rows = self.ix.rows_with_ingredient(name)
            if not self._injection_ok(it, med.form):
                # pharmacy self-purchase: injections/vaccines only when an injection was explicitly advised
                rows = [r for r in rows if not self._is_injection(r)]
                if not rows and self.ix.rows_with_ingredient(name):
                    continue   # only injectable forms exist; don't fall through to "alternatives"
            if not rows:
                out += self._alternatives(med.name)
                continue
            pids = self.p["product_id"].to_numpy()
            # "exact exists" only counts products without extra unrequested actives
            exact_exists = want is not None and any(
                same_strength(want, *self.ix.strength.get((pids[r], name), (None, None))) for r in rows
                if set(self.p.at[r, "ingredients"]) <= advised)
            cands = []
            for r in rows:
                ings = self.p.at[r, "ingredients"]
                extra = [i for i in ings if i not in advised]
                v, u = self.ix.strength.get((pids[r], name), (None, None))
                sval = _fmt_strength(v, u)
                if extra:
                    tier, sub = 0.5, False
                    match = f"Contains advised salt {name}{' ' + sval if sval else ''}; also contains {', '.join(extra[:3])}"
                elif want is None:
                    tier, sub = 0.95, False
                    match = f"Matches advised salt: {name}{' ' + sval if sval else ''}"
                elif same_strength(want, v, u):
                    tier, sub = 1.0, False
                    match = f"Matches advised salt and strength: {name} {sval}"
                else:
                    sub = not exact_exists
                    # nearest strength first: 20/40 mg for an advised 30 mg; different unit or far away
                    # (e.g. "100 mcg" pantoprazole, a catalog error) ranks well below
                    tier = _strength_tier(want, v, u)
                    match = (f"Same salt ({name}) at {sval or 'another strength'}"
                             + (f"; {med.strength} not available in catalog" if sub else f"; advised {med.strength}"))
                cands.append(Candidate(r, f"med:{name}", 0, tier, match, sub))
            cands.sort(key=lambda c: (-c.tier, len(self.p.at[c.row, "ingredients"])))
            out += cands[:MAX_PER_INTENT]
        return out

    def _alternatives(self, name: str) -> list[Candidate]:
        """Named drug not in the catalog: same substance (ATC level 5), else same group (level 4)."""
        r = self.norm.resolve(name)
        if not r.atc_codes:
            return []
        for prefixes, tier, label in ((tuple(r.atc_codes), 0.7, "same active substance"),
                                      (tuple({c[:5] for c in r.atc_codes}), 0.6, "same therapeutic group")):
            rows = self.ix.rows_with_atc_prefix(prefixes)
            if rows:
                # single-ingredient alternatives first; combinations (ranitidine + ondansetron) rank lower
                single = [row for row in rows if self.p.at[row, "n_ingredients"] == 1]
                rows = single or rows
                return [Candidate(row, f"med:{r.canonical}", 0, tier,
                                  f"{r.canonical} is not in the catalog; alternative with {label} "
                                  f"({', '.join(self.p.at[row, 'ingredients'][:2])})", True)
                        for row in rows[:MAX_PER_INTENT]]
        return []

    # ---- classes (doctor-named, or derived from symptoms) ----------------------------------
    def _class_rows(self, cls: str, intent: str, priority: int, base: float, why: str,
                    prefer_otc: bool, allowed_routes: set[str] | None = None,
                    pure_only: bool = False, forms: set[str] | None = None,
                    allow_injection: bool = False) -> list[Candidate]:
        prefixes = DRUG_CLASSES[cls][0]
        rows = self.ix.rows_with_atc_prefix(prefixes)
        if forms:   # "steroid lotion" -> lotions only (fall back to all forms if none exist)
            rows = [r for r in rows if self.p.at[r, "form_group"] in forms] or rows
        cands = []
        for r in rows:
            if allowed_routes is not None and self.p.at[r, "route"] not in allowed_routes:
                continue
            if not allow_injection and self._is_injection(r):
                continue   # class/symptom suggestions never propose injections/vaccines unless asked
            ings = self.p.at[r, "ingredients"]
            in_cls = [i for i in ings if atc_in(self.norm.resolve(i).atc_codes, prefixes)]
            extra = [i for i in ings if i not in in_cls]
            if pure_only and extra:
                continue   # self-care: no combos with unrequested actives (e.g. urea + steroid)
            tier = base if not extra else base - 0.25
            if prefer_otc and self.p.at[r, "is_rx"]:
                tier -= 0.1
            label = ", ".join(in_cls[:2]) or ", ".join(ings[:2])
            match = f"{why}: {cls} ({label})" + (f"; also contains {', '.join(extra[:2])}" if extra else "")
            cands.append(Candidate(r, intent, priority, round(tier, 3), match))
        cands.sort(key=lambda c: (-c.tier, len(self.p.at[c.row, "ingredients"])))
        return cands[:MAX_PER_INTENT]

    def from_classes(self, it: ExtractedIntent) -> list[Candidate]:
        out = []
        wants_injection = "injection" in it.preferred_forms
        for cls in it.advised_classes:
            if cls in DRUG_CLASSES:
                form = it.class_forms.get(cls)
                out += self._class_rows(cls, f"class:{cls}", 1, 0.75, "In advised class", prefer_otc=False,
                                        forms=FORM_ALIASES.get(form, {form}) if form else None,
                                        allow_injection=wants_injection,
                                        allowed_routes=ORAL_ROUTES if cls in SUPPLEMENT_CLASSES and not form else None)
        return out

    def from_symptoms(self, it: ExtractedIntent) -> list[Candidate]:
        out = []
        for s in it.symptoms:
            _, classes, _ = SYMPTOMS.get(s, ((), (), ()))
            routes = SYMPTOM_ROUTES.get(s, DEFAULT_SELF_CARE_ROUTES)
            for cls in classes:   # one intent per class, so each treatment approach gets a slot
                out += self._class_rows(cls, f"symptom:{s}:{cls}", 3, 0.55, f"Commonly used for {s}",
                                        prefer_otc=True, allowed_routes=routes, pure_only=True)
        return out

    # ---- non-drug needs (text search) -------------------------------------------------------
    def from_needs(self, it: ExtractedIntent, include_symptom_needs: bool) -> list[Candidate]:
        queries = []
        for n in it.product_needs:
            if n.lower() in GENERIC_NEEDS and it.symptoms:
                # "suggest supplements" + hair fall -> "hair fall supplements"
                queries += [(f"{s} {n}", 2, f"need:{s} {n}") for s in it.symptoms]
            elif it.symptoms:
                # "sunscreen" + acne -> search "sunscreen acne" (finds oil-free / acne-friendly ones)
                queries.append((f"{n} {' '.join(it.symptoms[:2])}", 2, f"need:{n}"))
            else:
                queries.append((n, 2, f"need:{n}"))
        queries = [(q, prio, intent, None) for q, prio, intent in queries]
        if include_symptom_needs:
            for s in it.symptoms:
                for n in SYMPTOMS.get(s, ((), (), ()))[2]:
                    queries.append((n, 4, f"need:{n}", s))
        out, seen = [], set()
        for q, prio, intent, symptom in queries:
            if intent in seen:
                continue
            seen.add(intent)
            label = intent.split(":", 1)[1]
            oral_only = "supplement" in q.lower()     # supplements = things you take, not shampoos
            head = label.split()[-1].lower()           # core noun of the need: "sunscreen", "shampoo"
            must = HEAD_SYNONYMS.get(head, (head,)) if head not in GENERIC_NEEDS else ()
            for row, score in self.ix.text_search(q, k=120 if oral_only or must else 60):
                if oral_only and self.p.at[row, "route"] != "oral":
                    continue
                if must and not any(m in self._what_it_is(row) for m in must):
                    continue   # an explicit "sunscreen" need must return sunscreens, not acne creams
                if (symptom in SYSTEMIC_SYMPTOMS and label not in ACCESSORY_NEEDS
                        and self.p.at[row, "route"] not in ORAL_ROUTES):
                    continue   # "antacid gel" for acidity = oral suspension, not a topical gel
                if symptom and label in AMBIGUOUS_NEEDS and not self._mentions_symptom(row, symptom):
                    continue   # "pain relief gel" for knee pain must not be a DENTAL pain gel
                # symptom-derived extras (thermometer for fever) rank below symptom-matched medicines
                # accessory only when WE added it for a symptom; if the doctor/user asked for it
                # (e.g. "use a saline nasal spray"), it's a main recommendation
                accessory = label in ACCESSORY_NEEDS and prio > 2
                tier = 0.15 + 0.15 * score if accessory else 0.35 + 0.25 * score
                out.append(Candidate(row, intent, prio, round(tier, 3), f"Matches need: {label}",
                                     accessory=accessory))
        return out

    @staticmethod
    def _injection_ok(it: ExtractedIntent, form: str | None = None) -> bool:
        return form == "injection" or "injection" in it.preferred_forms

    def _is_injection(self, row: int) -> bool:
        return (self.p.at[row, "route"] == "parenteral" or self.p.at[row, "form_group"] == "injection"
                or "vaccine" in self.p.at[row, "name"].lower())

    _GENERIC_WORDS = {"pain", "ache", "the", "and", "with", "from", "for", "high", "low", "feel", "like", "after", "poor",
                      "loss", "skin", "infection", "problem", "relief"}

    def _mentions_symptom(self, row: int, symptom: str) -> bool:
        """Product text mentions the symptom's specific words (joint/knee/arthritis for joint pain)."""
        aliases = (symptom, *SYMPTOMS.get(symptom, ((),))[0])
        words = {w for a in aliases for w in re.findall(r"[a-z]{4,}", a)} - self._GENERIC_WORDS
        if not words:
            return True
        text = (self._what_it_is(row) + " " + self.p.at[row, "benefits"] + " " + self.p.at[row, "description"]).lower()
        return any(w[:5] in text for w in words)   # stem match: "arthritis" ~ "arthritic"

    def _what_it_is(self, row: int) -> str:
        p = self.p
        return " ".join((p.at[row, "name"], p.at[row, "product_type"], p.at[row, "category_l2"],
                         p.at[row, "category_l3"], p.at[row, "form_raw"])).lower()

    def from_medicine_systems(self, it: ExtractedIntent) -> list[Candidate]:
        """User asked for ayurvedic/herbal/homeopathic: semantic search restricted to those products."""
        out = []
        for system in it.medicine_systems:
            tag = "tag_ayurvedic" if system == "ayurvedic" else "tag_homeopathic"
            topics = it.symptoms or it.conditions or it.product_needs or ["general wellness"]
            for topic in topics:
                q = f"{system} medicine for {topic}"
                words = (topic, *SYMPTOMS.get(topic, ((),))[0])
                routes = SYMPTOM_ROUTES.get(topic, DEFAULT_SELF_CARE_ROUTES)
                for row, score in self.ix.text_search(q, k=200):
                    if not self.p.at[row, tag] or self.p.at[row, "route"] not in routes:
                        continue
                    # must actually be FOR this problem (not a mud pack for a cold)
                    text = (self._what_it_is(row) + " " + self.p.at[row, "benefits"] + " "
                            + self.p.at[row, "description"]).lower()
                    if not any(w in text for w in words):
                        continue
                    out.append(Candidate(row, f"system:{system}:{topic}", 2, round(0.55 + 0.25 * score, 3),
                                         f"{system.capitalize()} option for {topic}"))
        return out

    # ---- vegetarian alternatives --------------------------------------------------------------
    def from_plant_alternatives(self, it: ExtractedIntent, vegetarian: bool) -> list[Candidate]:
        wants_omega = (any(m.name == FISH_OMEGA or "omega" in m.name or "fish oil" in m.name
                           for m in it.advised_medicines) or any("omega" in c for c in it.advised_classes))
        if not (vegetarian and wants_omega):
            return []
        rows = {r for ing in PLANT_OMEGA_INGREDIENTS for r in self.ix.rows_with_ingredient(ing)}
        rows |= {r for r, _ in self.ix.text_search("vegan omega 3 flaxseed oil capsules", k=120)}
        out = []
        for r in rows:
            row = self.p.iloc[r]
            if row["route"] not in ORAL_ROUTES or not PLANT_OMEGA_NAME_RE.search(str(row["name"])):
                continue   # linseed oil is also in pain rubs: only oral omega-3 products
            out.append(Candidate(r, "veg-alt:omega 3", 1, 0.7,
                                 "Plant-based omega-3 (flaxseed / ALA / algal): vegetarian alternative to fish oil",
                                 substitute=True))
        return out

    def generate(self, it: ExtractedIntent, vegetarian: bool = False) -> list[Candidate]:
        cands = self.from_medicines(it) + self.from_classes(it)
        cands += self.from_plant_alternatives(it, vegetarian)
        doctor_named = bool(cands)
        cands += self.from_medicine_systems(it)
        cands += self.from_needs(it, include_symptom_needs=not doctor_named)
        if not doctor_named:
            cands += self.from_symptoms(it)
        return cands

    def fill(self, it: ExtractedIntent) -> list[Candidate]:
        """Extra symptom-based candidates when doctor-named ones don't fill top_k after safety."""
        return self.from_symptoms(it) + self.from_needs(it, include_symptom_needs=True)

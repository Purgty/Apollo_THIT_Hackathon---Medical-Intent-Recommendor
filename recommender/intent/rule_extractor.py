"""
Deterministic extractor: no LLM needed.

Matches the two texts against lexicons built from the catalog itself (6k+ ingredients and
their raw spellings, brand names), WHO ATC substance names, drug-class aliases, condition
aliases and the symptom whitelist, and uses simple cue patterns for negation:
"allergic to X", "avoid X", "I'm taking X".

Used (a) when no LLM is configured, (b) as the fallback when the LLM fails, and (c) to
cross-check the LLM: anything it finds that the LLM missed is added (see intent/extract.py).
"""

from __future__ import annotations

import re
from functools import cached_property

import pandas as pd

from recommender.catalog.normalize import IngredientNormalizer, match_key
from recommender.catalog.synonyms import SYNONYMS
from recommender.config import BRANDS_PARQUET, INGREDIENTS_PARQUET
from recommender.intent.schema import ExtractedIntent, MedicineMention
from recommender.knowledge.conditions import ALIAS_TO_CONDITION
from recommender.knowledge.drug_classes import ALIAS_TO_CLASS, DRUG_CLASSES
from recommender.knowledge.symptoms import ALIAS_TO_SYMPTOM

# Ingredient names that are also everyday words; never treat them as a medicine mention.
STOP_INGREDIENTS = {"water", "aqua", "salt", "sugar", "sugar free", "sugarfree", "invert sugar", "oil", "alcohol", "air", "honey", "milk", "protein", "oxygen",
                    "lemon", "ginger", "garlic", "turmeric", "tea", "rice", "wheat", "egg", "fat", "carbohydrates",
                    "glucose", "fibre", "fiber", "energy", "base", "gel", "cream", "vitamin", "vitamins", "minerals",
                    "silver", "gold", "magnesium", "sodium", "potassium", "time", "peace", "life", "care",
                    # product-type words that appear as "molecules" in a few catalog rows
                    "sunscreen", "moisturiser", "moisturizer", "shampoo", "conditioner", "lotion", "soap",
                    "serum", "face wash", "body lotion", "toothpaste", "mouthwash", "supplement", "supplements",
                    "natural extracts", "herbal extract", "anti oxidants", "probiotics", "multivitamin",
                    # found by frequency in 30k real ChatDoctor messages: everyday words, lab-test terms
                    # and catalog junk that matched as "ingredients" (e.g. "food" in 8% of messages)
                    "food", "tablet", "tablets", "general", "light", "natural", "various", "others", "palm",
                    "coconut", "device", "needles", "vaccine", "tetanus", "elements", "antioxidants",
                    "ayurvedic", "proteins", "lipid", "electrolytes", "urea", "albumin", "triglycerides",
                    "amylase", "histamine", "camphene", "folic", "salicylic", "inhaler", "capsule",
                    "cholesterol", "creatinine", "bilirubin", "haemoglobin", "hemoglobin", "calcium",
                    "vitamins and minerals", "water for injection", "air", "fruit", "herbs", "animals",
                    "animal", "powder", "liquid", "drops", "solution", "base", "extract",
                    # excipients / materials, not medicines someone would be advised to buy
                    "lactose", "sucrose", "starch", "talc", "nickel", "moisture", "silver"}
OPPOSITE_SYMPTOMS = {"dry cough": "wet cough", "wet cough": "dry cough", "constipation": "diarrhoea",
                     "diarrhoea": "constipation", "dry skin": "acne"}
BRAND_STOP = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
              "january", "february", "march", "april", "june", "july", "august", "september", "october",
              "november", "december", "mon", "tue", "wed", "thu", "fri", "sat", "sun", "day", "days", "week",
              "weeks", "month", "months", "year", "years", "the", "and", "hi", "hello", "dear", "doctor", "sir",
              "madam", "take", "use", "for", "age", "aged", "about", "around", "since", "after", "before",
              "only", "also", "then", "now", "last", "past", "next", "page", "room", "bed", "level", "grade",
              "stage", "type", "phase", "version", "class", "covid", "vitamin"}
_STRENGTH_ONLY_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:mg|mcg|ml|gm|g|iu|%)$")
FORM_WORDS = {"tablet": "tablet", "tablets": "tablet", "tab": "tablet", "capsule": "capsule", "capsules": "capsule",
              "syrup": "syrup", "suspension": "suspension", "drops": "drops", "drop": "drops", "gel": "gel",
              "cream": "cream", "ointment": "ointment", "lotion": "lotion", "spray": "spray", "inhaler": "inhaler",
              "powder": "powder", "sachet": "powder", "shampoo": "shampoo", "soap": "wash", "face wash": "wash",
              "chewable": "chewable", "gummies": "chewable", "lozenge": "lozenge", "lozenges": "lozenge",
              "nasal spray": "spray", "eye drops": "drops", "injection": "injection", "patch": "patch",
              "respules": "inhaler", "rotacaps": "inhaler", "serum": "cosmetic", "sunscreen": "cosmetic"}
TOPICAL_FORMS = ["gel", "cream", "ointment", "spray", "lotion"]
NEED_WORDS = ("shampoo", "conditioner", "sunscreen", "face wash", "moisturiser", "moisturizer", "serum", "soap",
              "body lotion", "lip balm", "protein powder", "multivitamin", "toothpaste", "mouthwash",
              "hair oil", "knee support", "back support", "thermometer", "ors", "electrolyte", "lozenges",
              "diapers", "sanitary pads", "condoms", "pregnancy test", "glucometer", "test strips",
              "saline nasal spray", "steam inhaler", "vapour rub", "calamine lotion", "isabgol", "supplements")
_END = r"(?=[.;!?]|$|\bbecause\b|\bas\b|\bsince\b|\bbut\b|\bfor\b|\bso\b)"
AVOID_RE = re.compile(r"\b(?:avoid(?:ing)?|don'?t (?:take|use|give)|do not (?:take|use|give)|stay away from|"
                      r"stop(?: taking| using)?|discontinue|quit|should not (?:take|use)|shouldn'?t (?:take|use)|"
                      r"must not (?:have|contain|be)|should not (?:have|contain)|don'?t prescribe|"
                      r"do not prescribe|without any|no more)\s+(.+?)" + _END)
SYSTEMIC_VARIANT = {"nsaid": "systemic nsaid", "corticosteroid": "systemic corticosteroid",
                    "decongestant": "systemic decongestant", "steroid": "systemic corticosteroid"}
ALLERGY_RES = [re.compile(r"\ballergic to\s+(.+?)" + _END), re.compile(r"\ballergy to\s+(.+?)" + _END),
               re.compile(r"\b([a-z][a-z \-]{2,40}?)\s+allergy\b"), re.compile(r"\bintoleran(?:t|ce) to\s+(.+?)" + _END)]
# "No ibuprofen or aspirin." / ", no NSAIDs" at the start of a clause = avoid (drug names only)
NO_RE = re.compile(r"(?:^|[.;!?,\n])\s*(?:and\s+|but\s+)?(?:no|never)\s+(?!more\b|need\b|longer\b)(.+?)" + _END)
# third person / relatives: "he takes warfarin", "my mother is on metformin"
THIRD_CURRENT_RE = re.compile(r"\b(?:takes|is taking|is on|regularly takes|has been on|has been taking)\s+(.+?)" + _END)
CURRENT_RE = re.compile(r"\b(?:i am|i'm|im|currently|already|been)\s+(?:on|taking|using)\s+(.+?)" + _END +
                        r"|\bi (?:take|use)\s+(.+?)" + _END)
USER_CURRENT_RE = re.compile(r"\b(?:taking|on|using|prescribed|started|gave me|given|put me on|been on)\s+"
                             r"([^.;!?]{1,60})")
_NOT_AGE = r"(?!\s*(?:weeks?|months?|days?|kgs?|cm|mg|ml|%|times))"
# Real parents write infant ages in months/weeks, or only say "my baby" (found in ChatDoctor).
_NUM_WORD = r"(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+)?"   # "04(four) months"
INFANT_AGE_RE = re.compile(r"(?<![\d.])\d{1,2}\s*(?:-|\s)?" + _NUM_WORD +
                           r"(?:months?|mon|mnths?|mths?|weeks?|wks?|days?)[\s-]*old\b|"
                           r"\b(?:of|aged?)\s+\d{1,2}\s*" + _NUM_WORD + r"(?:months?|weeks?)\b")
CHILD_AGE_RE = re.compile(r"\b(?:he|she|son|daughter|baby|child|kid|boy|girl)\s*(?:'s|s|is)\s+(?:only\s+|just\s+)?"
                          r"(\d{1,2})\b(?!\s*(?:weeks?|months?|days?|kgs?|cm|mg|ml|%|times|am|pm|feet|foot|ft|"
                          r"inch|inches|kilos?|lbs?|pounds?|stone))")
BABY_HINT_RE = re.compile(r"\b(?:baby|babies|infant|newborn|new born|toddler|nappy|diaper)\b")
# Age needs an age context. A bare "N years" is usually a DURATION ("hair fall for 7 years",
# "since 2 years", "5 years ago") and must not set the age; a wrong age flips child/adult rules.
AGE_RES = [re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*(?:-|\s)?(?:years?|yrs?|yr)[\s-]*old\b"),
           re.compile(r"\b(\d{1,3})\s*(?:yo|y/o|y\.o)\b"),
           re.compile(r"\b(?:i am|i'm|im|aged?|age is|age)\s*:?\s*(\d{1,2})\b" + _NOT_AGE),
           re.compile(r"(?<!for )(?<!since )(?<!past )(?<!last )(?<!over )(?<!about )(?<!from )(?<!of )"
                      r"(?<!in )(?<!almost )(?<!nearly )\b(\d{1,2})\s*(?:years?|yrs?)\b(?!\s*(?:ago|back|now|of))"
                      r"(?=\s*(?:,|\.|male|female|m\b|f\b|and\b|with\b|woman|man|lady|guy))"),
           re.compile(r"\b(\d{1,2})\s*(?:m|f|male|female)\b")]
FEMALE_RE = re.compile(r"\b(?:woman|female|lady|girl|mother|wife|she|her|daughter|pregnant|period|menstrua\w*)\b")
MALE_RE = re.compile(r"\b(?:man|male|boy|father|husband|he|his|son|beard)\b")
PREG_RE = re.compile(r"\b(?:pregnan\w*|expecting a baby|trimester|weeks pregnant)\b")
NOT_PREG_RE = re.compile(r"\bnot pregnant\b|\bplanning (?:a )?pregnancy\b")
BF_RE = re.compile(r"\b(?:breast ?feeding|lactating|nursing (?:my|a) baby)\b")
STRENGTH_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(mg|mcg|gm|g|ml|%|iu)(?![a-z])")
BARE_STRENGTH_RE = re.compile(r"^\s*(\d{2,4})\b(?!\s*(?:days?|hours?|hrs?|times|weeks?|months?|years?|yrs?|"
                              r"mins?|minutes?|tablets?|tabs?|caps?|ml|%|am|pm|x|/))")
SPLIT_LIST_RE =re.compile(r",|\band\b|\bor\b|/")


# Everyday Indian usage: "I have sugar" = diabetes, "BP patient" = hypertension.
COLLOQUIAL_CONDITIONS = [
    (r"\bsugar\s*(?:and|aur|&|,|/)\s*b\.?p\b|\bb\.?p\s*(?:and|aur|&|,|/)\s*sugar\b", "diabetes"),
    (r"\bsugar\s*(?:and|aur|&|,|/)\s*b\.?p\b|\bb\.?p\s*(?:and|aur|&|,|/)\s*sugar\b", "hypertension"),
    (r"\b(?:have|has|having|got|with)\s+(?:high\s+)?sugar\b(?!\s*free)|\bsugar (?:patient|problem|levels? (?:is|are) high)\b",
     "diabetes"),
    # Hinglish: "mummy ko sugar hai", "papa ko BP hai"
    (r"\bko\s+(?:high\s+)?sugar\b(?!\s*free)|\bsugar\s+(?:hai|he|ki bimari)\b", "diabetes"),
    (r"\bko\s+(?:high\s+)?b\.?p\b|\bb\.?p\s+(?:hai|he)\b", "hypertension"),
    (r"\b(?:have|has|having|got|with)\s+(?:high\s+)?b\.?p\b|\bb\.?p (?:patient|problem|tablets?|medicines?)\b|"
     r"\bon b\.?p\b", "hypertension"),
]
NEG_BEFORE_RE = re.compile(r"\b(?:no|not|never|without|denies|don'?t|do not|didn'?t|haven'?t|hasn'?t|"
                           r"no longer|isn'?t|used to)\b[^.,;!?]*$")
# the symptom has cleared up: "sore throat but it went away", "had a cold ... nothing recent"
RESOLVED_AFTER_RE = re.compile(r"^[^.;!?]{0,60}\b(?:went away|gone away|has gone|is gone|resolved|cleared up|"
                               r"no longer|nothing recent|not anymore|better now)\b")


SIDE_EFFECT_RE = re.compile(r"\b(?:tried it|after (?:a few days|taking|starting|using|i took|i started)|"
                            r"side[\s-]?effects?|made me|gave me|irritating|reaction to)\b", re.IGNORECASE)


def _drop_side_effects(text: str) -> str:
    """Remove sentences that describe a reaction to a medicine (used for symptom extraction only)."""
    parts = re.split(r"(?<=[.!?\n])\s+", text)
    return " ".join(p for p in parts if not SIDE_EFFECT_RE.search(p))


def _mentioned(alias: str, low: str) -> bool:
    """Alias appears as a whole phrase, is not negated in its clause ("no fever", "don't feel like I
    have a fever") and isn't described as resolved ("sore throat but it went away")."""
    for m in re.finditer(rf"(?<![\w]){re.escape(alias)}(?![\w])", low):
        before = low[max(0, m.start() - 50):m.start()]
        before = re.split(r"[.,;!?]|\bbut\b|\band\b", before)[-1]   # "no fever but cough" -> cough counts
        if NEG_BEFORE_RE.search(before) or RESOLVED_AFTER_RE.search(low[m.end():]):
            continue
        return True
    return False


def _norm(text: str) -> str:
    t = text.lower().replace("’", "'").replace("-", " ")
    return re.sub(r"[^\w%.,;!?'/ ]+", " ", t)


class RuleExtractor:
    MAX_NGRAM = 5

    def __init__(self, norm: IngredientNormalizer, semantic=None) -> None:
        self.norm = norm
        self.semantic = semantic   # optional SemanticMatcher for colloquial symptom phrasing

    @cached_property
    def drug_lexicon(self) -> dict[str, tuple[str, str]]:
        """phrase -> ('ingredient', canonical) | ('class', class) ; phrases are lowercase."""
        lex: dict[str, tuple[str, str]] = {}
        ing = pd.read_parquet(INGREDIENTS_PARQUET, columns=["ingredient", "raw_names"])
        for canonical, raws in zip(ing["ingredient"], ing["raw_names"]):
            for name in (canonical, *raws):
                k = " ".join(_norm(name).split())
                if len(k) >= 4 and k not in STOP_INGREDIENTS and not _STRENGTH_ONLY_RE.match(k):
                    lex.setdefault(k, ("ingredient", canonical))
        for name in self.norm.atc_names():
            k = " ".join(_norm(name).split())
            if len(k) >= 4 and k not in STOP_INGREDIENTS and not _STRENGTH_ONLY_RE.match(k):
                lex.setdefault(k, ("ingredient", name))
        for syn, target in SYNONYMS.items():
            lex[" ".join(_norm(syn).split())] = ("ingredient", self.norm.resolve(target).canonical)
        code_to_name = {c: name for name, codes in self.norm._by_key.values() for c in codes}
        for alias, cls in ALIAS_TO_CLASS.items():
            if len(alias) < 3:
                continue
            prefixes = DRUG_CLASSES[cls][0]
            single_substance = len(prefixes) == 1 and len(prefixes[0]) == 7
            if single_substance and lex.get(alias, ("",))[0] == "ingredient":
                continue   # "paracetamol" stays an ingredient so its strength can be matched
            if single_substance and prefixes[0] in code_to_name:
                # brand alias of ONE substance ("dolo", "crocin" -> paracetamol): an ingredient, so
                # "Dolo 650" keeps its 650 mg
                lex[alias] = ("ingredient", code_to_name[prefixes[0]])
                continue
            lex[alias] = ("class", cls)   # otherwise classes win ("iron", "zinc", "nsaids")
        return lex

    @cached_property
    def brand_map(self) -> dict[str, list[str]]:
        """brand token -> its most common ingredient set (only distinctive drug brands)."""
        b = pd.read_parquet(BRANDS_PARQUET)
        return {t: list(i) for t, i in zip(b["brand_token"], b["ingredients"])
                if len(t) >= 3 and t not in self.drug_lexicon}

    def _scan(self, text: str) -> list[tuple[int, int, str, str, str]]:
        """Longest-match scan -> [(start_tok, end_tok, phrase, kind, value)]."""
        toks = _norm(text).split()
        clean = [t.strip(".,;!?'") for t in toks]
        out, i = [], 0
        while i < len(clean):
            hit = None
            for n in range(min(self.MAX_NGRAM, len(clean) - i), 0, -1):
                phrase = " ".join(clean[i:i + n])
                if phrase in self.drug_lexicon:
                    hit = (i, i + n, phrase, *self.drug_lexicon[phrase])
                    break
            if hit:
                out.append(hit)
                i = hit[1]
            else:
                i += 1
        return out

    def _brands(self, raw_text: str) -> list[tuple[str, list[str]]]:
        """Capitalised word followed by a number or form word: 'Dolo 650', 'Pan 40', 'Allegra tablet'."""
        found = []
        for m in re.finditer(r"\b([A-Z][a-zA-Z]{2,})[\s-]+(\d+|tablet|syrup|capsule|gel|cream|drops|spray)",
                             raw_text):
            b = m.group(1).lower()
            if b in BRAND_STOP or re.fullmatch(r"(?:19|20)\d\d", m.group(2)):
                continue   # "Feb 2011", "Day 3", "Hi 5" are not brands
            if b in self.brand_map and b not in self.drug_lexicon:
                found.append((m.group(1), self.brand_map[b]))
        return found

    def _resolve_phrase_list(self, phrase: str, keep_unresolved: bool = True) -> list[str]:
        """'penicillin and sulfa drugs' -> ['penicillin', 'sulfa drugs'] (resolved names where possible).
        keep_unresolved=True for allergies (fail-closed text match); False for avoid ("stop the pain"
        must not block every product named "Pain relief ...")."""
        items = []
        for part in SPLIT_LIST_RE.split(phrase):
            part = re.sub(r"\b(?:any|all|the|some|other|medicines?|tablets?|drugs?|products?)\b", " ", part).strip()
            if not part:
                continue
            hits = self._scan(part)
            items.extend([h[4] for h in hits] or ([part] if keep_unresolved else []))
        return items

    def extract(self, user_query: str, doctor_response: str = "") -> ExtractedIntent:
        both = f"{user_query}\n{doctor_response}"
        low = _norm(both)
        it = ExtractedIntent()

        # demographics / states
        for rx in AGE_RES:
            m = rx.search(low)
            if m and 0 < float(m.group(1)) < 110:
                it.age = int(float(m.group(1)))
                break
        if it.age is None and INFANT_AGE_RE.search(low):       # "6mon old", "3 weeks old", "4 months old"
            it.age = 0
        if it.age is None:
            m = CHILD_AGE_RE.search(low)                          # "she's 5", "my son is 7"
            if m and 0 < int(m.group(1)) < 18:
                it.age = int(m.group(1))
        if it.age is None and BABY_HINT_RE.search(low):          # no age, but clearly a baby/toddler
            it.age, it.age_inferred = 1, True
        f, mm = len(FEMALE_RE.findall(low)), len(MALE_RE.findall(low))
        it.gender = "female" if f > mm else "male" if mm > f else None
        it.pregnant = True if PREG_RE.search(low) and not NOT_PREG_RE.search(low) else None
        it.breastfeeding = True if BF_RE.search(low) else None

        # negation cues first: these phrases must not become "advised" medicines
        negated: set[str] = set()
        for rx in ALLERGY_RES:
            for m in rx.finditer(low):
                phrase = m.group(1)
                if any(w in phrase for w in ("rhinitis", "season", "dust", "skin", "food", "symptom")):
                    continue
                for x in self._resolve_phrase_list(phrase):
                    it.allergies.append(x)
                    negated.add(x)
        for m in [*AVOID_RE.finditer(low), *NO_RE.finditer(low)]:
            phrase = m.group(1)
            if re.search(r"\bsugar|sweet", phrase):
                it.dietary.append("sugar-free")
            # qualifier must sit right before the drug: "avoid ORAL nsaids", not "...rinse your mouth"
            oral_only = bool(re.match(r"^(?:\w+\s+){0,2}?(?:oral|systemic|tablets? of)\b", phrase))
            if oral_only:
                it.preferred_forms.extend(TOPICAL_FORMS)
            for x in self._resolve_phrase_list(phrase, keep_unresolved=False):
                if not re.search(r"sugar|sweet|oral|spicy|oily|food|alcohol|smoking|cold drinks", x):
                    # "avoid ORAL NSAIDs" -> only systemic NSAIDs (a topical gel is still allowed)
                    it.avoid.append(SYSTEMIC_VARIANT.get(x, x) if oral_only else x)
                negated.add(x)
        for m in [*CURRENT_RE.finditer(low), *THIRD_CURRENT_RE.finditer(_norm(user_query))]:
            phrase = next(g for g in m.groups() if g)
            for h in self._scan(phrase):
                it.current_medications.append(h[4])
                negated.add(h[4])
        # in the USER's own text, "taking / on / prescribed / gave me X" = a medicine they already have
        for m in USER_CURRENT_RE.finditer(_norm(user_query)):
            for h in self._scan(m.group(1)):
                if h[3] == "ingredient":
                    it.current_medications.append(h[4])
                    negated.add(h[4])

        # medicines & classes mentioned (doctor's text = advice; user's text = request)
        for text in (doctor_response, user_query):
            toks = _norm(text).split()
            for s, e, phrase, kind, value in self._scan(text):
                if value in negated:
                    continue
                if kind == "class":
                    if value not in it.advised_classes:
                        it.advised_classes.append(value)
                    # "steroid lotion", "antiseptic gel": keep the form with the class
                    cform = next((FORM_WORDS[w.strip(".,")] for w in toks[e:e + 2] if w.strip(".,") in FORM_WORDS), None)
                    if cform and value not in it.class_forms:
                        it.class_forms[value] = cform
                    continue
                tail = " ".join(toks[e:e + 3])
                sm = STRENGTH_RE.match(tail) or BARE_STRENGTH_RE.match(tail)
                strength = (f"{sm.group(1)} {sm.group(2) if sm.lastindex and sm.lastindex >= 2 else 'mg'}"
                            if sm else None)   # "Dolo 650", "Pan 40": a bare number means mg
                skip = len(sm.group(0).split()) if sm else 0
                after = toks[e + skip:e + skip + 2]
                form = next((FORM_WORDS[w.strip('.,')] for w in after if w.strip('.,') in FORM_WORDS), None)
                if all(m.name != value for m in it.advised_medicines):
                    it.advised_medicines.append(MedicineMention(name=value, strength=strength, form=form))
            for brand, ings in self._brands(text):
                for ing in ings:
                    if ing not in negated and all(m.name != ing for m in it.advised_medicines):
                        it.advised_medicines.append(MedicineMention(name=ing))

        # symptoms, conditions, forms, needs, diet
        # A reaction to a past/stopped drug is not a symptom to treat: "I tried it, but after a few
        # days my stomach started hurting" (Sharma transcript) must not add antispasmodics.
        sym_query = _drop_side_effects(user_query)
        sym_low = _norm(f"{sym_query}\n{_drop_side_effects(doctor_response)}")
        for alias, key in sorted(ALIAS_TO_SYMPTOM.items(), key=lambda kv: -len(kv[0])):
            if key not in it.symptoms and _mentioned(alias, sym_low):
                it.symptoms.append(key)
        if self.semantic is not None:   # colloquial phrasing, user's own words only
            explicit = set(it.symptoms)
            for key, _score, _chunk in self.semantic.match(sym_query):
                opposite = OPPOSITE_SYMPTOMS.get(key)
                if key not in it.symptoms and not (opposite and opposite in explicit):
                    it.symptoms.append(key)   # "wet cough" stated -> don't add a similar-sounding "dry cough"
        for alias, key in ALIAS_TO_CONDITION.items():
            if len(alias) >= 3 and key not in it.conditions and _mentioned(alias, low):
                if key in ("pregnancy", "breastfeeding", "vegetarian", "vegan"):
                    continue  # handled as flags/dietary
                it.conditions.append(key)
        for pattern, key in COLLOQUIAL_CONDITIONS:
            if key not in it.conditions and re.search(pattern, low):
                it.conditions.append(key)
        # a specific symptom replaces its generic form ("dry cough" -> drop "cough")
        for generic, specifics in (("cough", ("dry cough", "wet cough")),):
            if generic in it.symptoms and any(s in it.symptoms for s in specifics):
                it.symptoms.remove(generic)
        for w, form in FORM_WORDS.items():
            if re.search(rf"\b{re.escape(w)}\b", low) and form not in it.preferred_forms and form != "injection":
                it.preferred_forms.append(form)
        if re.search(r"\btopical\b|\bapply\b|\bnothing oral\b", low):
            it.preferred_forms.extend(f for f in TOPICAL_FORMS if f not in it.preferred_forms)
        it.product_needs = [w for w in NEED_WORDS if re.search(rf"\b{re.escape(w)}\b", low)]
        # preferred medicine system: "ayurvedic remedy", "herbal products", "homeopathic medicine"
        if re.search(r"\bayurved\w*|\bherbal\b|\bnatural (?:remedy|remedies|products?|medicine)\b|\bunani\b", low):
            it.medicine_systems.append("ayurvedic")
        if re.search(r"\bhomo?eopath\w*", low):
            it.medicine_systems.append("homeopathic")
        for d, pat in (("vegetarian", r"\bvegetarian\b|\bveg\b|\bjain\b"), ("vegan", r"\bvegan\b"),
                       ("gluten-free", r"gluten"), ("sugar-free", r"sugar[\s-]?free")):
            if re.search(pat, low) and d not in it.dietary:
                it.dietary.append(d)

        it.allergies = list(dict.fromkeys(it.allergies))
        it.avoid = list(dict.fromkeys(it.avoid))
        it.current_medications = list(dict.fromkeys(it.current_medications))
        it.preferred_forms = list(dict.fromkeys(it.preferred_forms))
        it.dietary = list(dict.fromkeys(it.dietary))
        return it

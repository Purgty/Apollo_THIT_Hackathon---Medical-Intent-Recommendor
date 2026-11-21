"""
Patient conditions / states -> product safety rules.

!! CLINICAL REVIEW NEEDED !!  These are conservative, commonly-cited cautions written for a
prototype. Have a pharmacist/clinician review before any real use.

Each rule matches products by any of:
  atc          ATC prefixes (product ATC codes are route-aware, so topical diclofenac is M02,
               not M01 — "systemic NSAID" rules don't hit gels)
  ingredients  canonical ingredient names
  forms        form groups (oral only), optionally exempted by `unless_tags`
and has an action:
  exclude  remove from results (shown in the audit trail with the reason)
  warn     keep, but attach the reason as a warning
  prefer   ranking boost (positive fit), reason shown as an explanation
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rule:
    action: str                                  # exclude | warn | prefer
    reason: str
    atc: tuple[str, ...] = ()
    ingredients: tuple[str, ...] = ()
    forms: tuple[str, ...] = ()                  # form_group values, oral route only
    tags: tuple[str, ...] = ()                   # product tag_* flags (for prefer rules)
    unless_tags: tuple[str, ...] = ()            # exemption, e.g. sugar_free


@dataclass(frozen=True)
class Condition:
    aliases: tuple[str, ...]
    rules: tuple[Rule, ...] = field(default_factory=tuple)


SYSTEMIC_NSAID = ("M01A", "N02BA")
SUGARY_ORAL_FORMS = ("syrup", "suspension", "chewable", "liquid")

CONDITIONS: dict[str, Condition] = {
    "diabetes": Condition(
        ("diabetes", "diabetic", "type 2 diabetes", "type 1 diabetes", "t2dm", "dm", "high blood sugar",
         "sugar patient", "prediabetes"),
        (
            Rule("exclude", "Contains sugar (not labelled sugar-free); unsuitable for diabetes",
                 forms=SUGARY_ORAL_FORMS, unless_tags=("sugar_free",)),
            Rule("warn", "Oral steroids can raise blood sugar", atc=("H02",)),
            Rule("prefer", "Sugar-free, suitable for diabetes", tags=("sugar_free",)),
        ),
    ),
    "pregnancy": Condition(
        ("pregnant", "pregnancy", "expecting", "trimester"),
        (
            Rule("exclude", "Systemic NSAIDs/aspirin are not advised in pregnancy", atc=SYSTEMIC_NSAID),
            Rule("exclude", "ACE inhibitors/ARBs are contraindicated in pregnancy", atc=("C09",)),
            Rule("exclude", "Statins are contraindicated in pregnancy", atc=("C10AA", "C10B")),
            Rule("exclude", "Retinoids are contraindicated in pregnancy", atc=("D10BA", "D05BB", "D10AD")),
            Rule("exclude", "Tetracyclines are not advised in pregnancy", atc=("J01AA",)),
            Rule("exclude", "Fluoroquinolones are not advised in pregnancy", atc=("J01MA",)),
            Rule("exclude", "Contraindicated in pregnancy",
                 atc=("N03AG01", "B01AA03", "A02BB", "L04AX03", "L01BA01", "G04CB", "L01", "D11AX01")),
            Rule("warn", "Codeine-containing; use in pregnancy only on medical advice", atc=("R05DA04", "N02AJ06")),
            Rule("warn", "High-dose vitamin A should be avoided in pregnancy", atc=("A11CA01",)),
        ),
    ),
    "breastfeeding": Condition(
        ("breastfeeding", "breast feeding", "lactating", "nursing mother", "lactation"),
        (
            Rule("exclude", "Codeine is not advised while breastfeeding", atc=("R05DA04", "N02AJ06")),
            Rule("exclude", "Isotretinoin is contraindicated while breastfeeding", atc=("D10BA",)),
            Rule("warn", "Oral decongestants may reduce milk supply", atc=("R01B",)),
            Rule("warn", "Fluoroquinolones are generally avoided while breastfeeding", atc=("J01MA",)),
        ),
    ),
    "peptic ulcer": Condition(
        ("ulcer", "peptic ulcer", "stomach ulcer", "gastric ulcer", "duodenal ulcer", "gi bleed",
         "gastritis", "stomach bleeding"),
        (
            Rule("exclude", "Systemic NSAIDs/aspirin can worsen ulcers and cause bleeding", atc=SYSTEMIC_NSAID),
            Rule("warn", "Oral steroids may irritate the stomach", atc=("H02",)),
            Rule("warn", "Aspirin (antiplatelet) increases GI bleeding risk", atc=("B01AC06",)),
        ),
    ),
    "acid reflux": Condition(
        ("acid reflux", "gerd", "gord", "heartburn", "acidity"),
        (Rule("warn", "NSAIDs can aggravate acidity; take with food", atc=SYSTEMIC_NSAID),),
    ),
    "hypertension": Condition(
        ("hypertension", "high blood pressure", "high bp", "bp patient", "htn"),
        (
            Rule("exclude", "Oral decongestants (e.g. phenylephrine) can raise blood pressure", atc=("R01B",)),
            Rule("warn", "Decongestant nasal spray: use for at most 3-5 days with high blood pressure",
                 atc=("R01AA", "R01AB")),
            Rule("warn", "NSAIDs can raise blood pressure", atc=SYSTEMIC_NSAID),
        ),
    ),
    "asthma": Condition(
        ("asthma", "asthmatic", "wheezing disorder"),
        (
            Rule("exclude", "Non-selective beta-blockers can trigger bronchospasm", atc=("C07AA",)),
            Rule("warn", "NSAIDs/aspirin can trigger asthma in sensitive patients", atc=SYSTEMIC_NSAID),
        ),
    ),
    "kidney disease": Condition(
        ("kidney disease", "ckd", "chronic kidney disease", "renal failure", "renal impairment",
         "kidney problem", "dialysis"),
        (
            Rule("exclude", "NSAIDs can worsen kidney function", atc=SYSTEMIC_NSAID),
            Rule("warn", "Magnesium/aluminium antacids accumulate in kidney disease", atc=("A02AA", "A02AB", "A02AD")),
        ),
    ),
    "liver disease": Condition(
        ("liver disease", "cirrhosis", "hepatitis", "liver problem", "fatty liver", "hepatic impairment"),
        (Rule("warn", "Paracetamol: use a reduced maximum daily dose in liver disease", atc=("N02BE01",)),),
    ),
    "heart failure": Condition(
        ("heart failure", "chf", "congestive heart failure", "cardiac failure"),
        (
            Rule("exclude", "NSAIDs can worsen heart failure (fluid retention)", atc=SYSTEMIC_NSAID),
            Rule("exclude", "Pioglitazone can worsen heart failure", atc=("A10BG",)),
            Rule("warn", "Oral decongestants raise heart rate and blood pressure", atc=("R01B",)),
        ),
    ),
    "heart disease": Condition(
        ("heart disease", "coronary artery disease", "cad", "angina", "heart attack", "mi", "arrhythmia"),
        (
            Rule("warn", "NSAIDs increase cardiovascular risk", atc=("M01A",)),
            Rule("warn", "Oral decongestants raise heart rate and blood pressure", atc=("R01B",)),
        ),
    ),
    "glaucoma": Condition(
        ("glaucoma", "angle closure glaucoma"),
        (Rule("warn", "Anticholinergic/sedating antihistamine/decongestant effects can raise eye pressure",
              atc=("A03AA", "A03AB", "A03B", "R06AA", "R06AB", "R06AD", "R01B")),),
    ),
    "enlarged prostate": Condition(
        ("bph", "enlarged prostate", "prostate enlargement", "benign prostatic hyperplasia"),
        (Rule("warn", "May cause urinary retention with an enlarged prostate",
              atc=("R06AA", "R06AB", "R06AD", "R01B", "A03AA", "A03AB", "A03B")),),
    ),
    "g6pd deficiency": Condition(
        ("g6pd", "g6pd deficiency"),
        (Rule("exclude", "Can cause haemolysis in G6PD deficiency",
              atc=("P01BA03", "J01XE01", "J01E", "J04BA02")),),
    ),
    "bleeding risk": Condition(
        ("bleeding disorder", "haemophilia", "hemophilia", "on blood thinners", "takes blood thinner",
         "anticoagulated"),
        (
            Rule("warn", "NSAIDs/aspirin increase bleeding risk", atc=SYSTEMIC_NSAID + ("B01AC06",)),
        ),
    ),
    "celiac disease": Condition(
        ("celiac", "coeliac", "gluten intolerance", "gluten allergy"),
        (Rule("prefer", "Labelled gluten-free", tags=("gluten_free",)),),
    ),
    "vegetarian": Condition(
        ("vegetarian", "veg", "no meat", "jain"),
        (
            Rule("exclude", "Contains animal-derived ingredient",
                 ingredients=("omega-3-triglycerides incl. other esters and acids", "cod liver oil", "collagen",
                              "collagen peptide", "chitosan", "gelatin", "fish oil", "shark cartilage",
                              "glucosamine", "chondroitin")),
            # capsule shells and softgels are usually gelatin (not in the catalog's ingredient data)
            Rule("exclude", "Capsule shell may contain gelatin (not labelled vegetarian)",
                 forms=("capsule",), unless_tags=("vegetarian",)),
            Rule("prefer", "Marked 100% vegetarian", tags=("vegetarian",)),
        ),
    ),
    "vegan": Condition(
        ("vegan", "plant based diet"),
        (Rule("prefer", "Labelled vegan", tags=("vegan",)),),
    ),
}

# Current medications that imply a condition-like risk state (cheap interaction safety
# without a full DDI database): class name -> condition key.
MEDICATION_IMPLIES: dict[str, str] = {
    "anticoagulant": "bleeding risk",
    "antiplatelet": "bleeding risk",
}

# Age-band rules (applied from patient age).
AGE_RULES: list[tuple[int, int, Rule]] = [   # (min_age_inclusive, max_age_exclusive, rule)
    (0, 16, Rule("exclude", "Aspirin/salicylates are not advised under 16 (Reye's syndrome risk)",
                 atc=("N02BA01", "B01AC06", "A01AD11", "N02BA03"),
                 ingredients=("choline salicylate", "acetylsalicylic acid"))),
    (0, 12, Rule("exclude", "Codeine is contraindicated under 12", atc=("R05DA04", "N02AJ06", "N02AA59"))),
    (0, 8, Rule("exclude", "Tetracyclines are not advised under 8 (tooth staining)", atc=("J01AA",))),
    (0, 18, Rule("warn", "Fluoroquinolones are generally avoided in children", atc=("J01MA",))),
    (0, 6, Rule("warn", "OTC cough & cold medicines are not advised under 6 without a doctor",
                atc=("R05X", "R05DA", "R01B", "R06AA", "R06AB"))),
    (0, 12, Rule("prefer", "Paediatric formulation", tags=("paediatric",))),
    # infants (< 2 years): found via real ChatDoctor cases (6-month-olds, newborns)
    (0, 2, Rule("exclude", "Tablets/capsules/chewables are not suitable for an infant",
                forms=("tablet", "capsule", "chewable", "lozenge"))),
    (0, 2, Rule("exclude", "Psychotropic/opioid medicines for an infant need a specialist prescription",
                atc=("N05", "N06", "N02A", "R05DA"))),
    (65, 200, Rule("warn", "Sedating antihistamines may cause confusion/falls in older adults (Beers)",
                   atc=("R06AA", "R06AB", "R06AD"))),
    (65, 200, Rule("warn", "Benzodiazepines increase fall risk in older adults (Beers)", atc=("N05BA", "N05CD"))),
    (65, 200, Rule("warn", "Glibenclamide causes prolonged hypoglycaemia in older adults", atc=("A10BB01",))),
    (65, 200, Rule("prefer", "Formulated for seniors", tags=("senior",))),
]

# Minimum age (years) below which an ingredient is not advised / not licensed for self-care.
# Conservative values for common paediatric OTC medicines. !! CLINICAL REVIEW NEEDED !!
MIN_AGE_YEARS: dict[str, float] = {
    "bilastine": 6, "levocetirizine": 2, "cetirizine": 2, "loratadine": 2, "desloratadine": 1,
    "fexofenadine": 2, "ebastine": 6, "rupatadine": 2, "chlorphenamine": 2, "diphenhydramine": 6, "promethazine": 2,
    "dextromethorphan": 4, "guaifenesin": 4, "ambroxol": 2, "bromhexine": 2, "levodropropizine": 2,
    "phenylephrine": 6, "pseudoephedrine": 6, "xylometazoline": 2, "oxymetazoline": 1,
    "ibuprofen": 0.25, "mefenamic acid": 0.5, "domperidone": 1, "ondansetron": 0.5,
    "loperamide": 4, "bisacodyl": 4, "montelukast": 0.5, "acetylsalicylic acid": 16,
    "benzocaine": 2, "lidocaine": 2, "choline salicylate": 16, "codeine": 12, "tramadol": 12,
}

ALIAS_TO_CONDITION: dict[str, str] = {
    alias: key for key, cond in CONDITIONS.items() for alias in (key, *cond.aliases)
}


def resolve_condition(text: str) -> str | None:
    t = " ".join(text.lower().replace("-", " ").split())
    return ALIAS_TO_CONDITION.get(t)

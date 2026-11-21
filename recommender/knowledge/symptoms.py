"""
Common symptoms / self-care needs -> drug classes and non-drug product needs.

This is the CURATED whitelist that symptom-only queries map through, so neither the rules
nor the LLM can invent a treatment: a symptom can only lead to the classes listed here.
!! CLINICAL REVIEW NEEDED !!

symptom key -> (aliases, drug classes [see drug_classes.py], non-drug product needs [text search])
"""

from __future__ import annotations

SYMPTOMS: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "fever": (("high temperature", "temperature", "feverish", "pyrexia"), ("paracetamol", "antipyretic"), ("thermometer",)),
    "headache": (("head ache", "migraine", "head pain"), ("paracetamol", "analgesic"), ()),
    "body ache": (("body pain", "myalgia", "aches and pains"), ("paracetamol", "analgesic"), ()),
    "joint pain": (("knee pain", "arthritis pain", "joint ache", "stiff joints"), ("topical nsaid", "paracetamol"),
                   ("pain relief gel", "knee support", "glucosamine")),
    "back pain": (("lower back pain", "backache", "back ache"), ("topical nsaid", "paracetamol"), ("pain relief spray", "back support belt")),
    "muscle pain": (("muscle ache", "sprain", "muscle strain", "sports injury"), ("topical nsaid",), ("pain relief spray", "hot cold pack")),
    "toothache": (("tooth pain", "dental pain"), ("paracetamol", "analgesic"), ("clove oil", "sensitivity toothpaste")),
    "dry cough": (("tickly cough", "irritating cough", "non productive cough"), ("antitussive",), ("cough lozenges",)),
    "wet cough": (("productive cough", "chesty cough", "cough with phlegm", "cough with mucus", "cough with sputum"),
                  ("cough expectorant",), ()),
    "cough": (("coughing",), ("cough expectorant", "antitussive"), ("cough lozenges",)),
    "cold": (("common cold", "runny nose", "sneezing", "blocked nose", "nasal congestion", "stuffy nose", "running nose"),
             ("non sedating antihistamine", "nasal decongestant"), ("steam inhaler", "vapour rub", "saline nasal spray")),
    "sore throat": (("throat pain", "throat irritation", "scratchy throat"), ("throat lozenge",), ("throat lozenges", "gargle")),
    "allergy": (("allergic rhinitis", "hay fever", "hives", "urticaria", "itchy eyes", "seasonal allergy"), ("non sedating antihistamine",), ()),
    "acidity": (("heartburn", "acid reflux", "indigestion", "sour burps", "burning in chest", "gastric"), ("antacid", "ppi"),
                ("antacid gel",)),
    "gas": (("bloating", "flatulence", "burping", "gas trouble"), ("carminative", "antacid"), ("digestive",)),
    "constipation": (("hard stools", "irregular bowel"), ("laxative",), ("isabgol", "fibre supplement")),
    "diarrhoea": (("diarrhea", "loose motion", "loose motions", "loose stools", "upset stomach"), ("ors", "probiotic"),
                  ("ors", "electrolyte drink")),
    "dehydration": (("electrolyte loss", "heat exhaustion"), ("ors",), ("ors", "electrolyte drink")),
    "nausea": (("vomiting", "motion sickness", "queasy", "feel like vomiting"), ("antiemetic",), ()),
    "stomach cramps": (("abdominal pain", "stomach pain", "colic", "abdominal cramps"), ("antispasmodic",), ()),
    "period pain": (("menstrual cramps", "dysmenorrhea", "dysmenorrhoea", "period cramps"), ("antispasmodic", "analgesic"),
                    ("heat patch", "sanitary pads")),
    "acne": (("pimples", "breakouts", "zits", "acne prone skin", "blackheads", "whiteheads"), ("anti acne",),
             ("acne face wash", "oil free moisturiser", "salicylic acid face wash")),
    "dandruff": (("flaky scalp", "itchy scalp", "seborrheic dermatitis"), ("anti dandruff",), ("anti dandruff shampoo",)),
    "hair fall": (("hair loss", "thinning hair", "hairfall", "balding"), ("hair loss treatment",),
                  ("biotin supplement", "hair growth serum", "hair fall control shampoo")),
    "dry skin": (("xerosis", "rough skin", "flaky skin", "skin dryness"), ("emollient",), ("moisturiser", "body lotion")),
    "eczema": (("atopic dermatitis",), ("emollient", "topical corticosteroid"), ("emollient cream",)),
    "fungal infection": (("ringworm", "athlete's foot", "jock itch", "tinea", "fungal rash", "fungal skin infection"),
                         ("antifungal",), ("antifungal dusting powder", "antifungal soap")),
    "itching": (("pruritus", "skin itch", "itchy skin", "rash", "skin rash"), ("non sedating antihistamine",), ("calamine lotion",)),
    "pigmentation": (("dark spots", "tanning", "uneven skin tone", "melasma"), (), ("sunscreen", "vitamin c serum")),
    "sun protection": (("sunburn", "sun damage"), (), ("sunscreen",)),
    "insomnia": (("can't sleep", "cannot sleep", "sleeplessness", "poor sleep"), (), ("melatonin", "sleep aid")),
    "fatigue": (("weakness", "tiredness", "low energy", "tired all the time"), ("multivitamin", "vitamin b complex"),
                ("multivitamin",)),
    "vitamin d deficiency": (("low vitamin d",), ("vitamin d",), ()),
    "anaemia": (("anemia", "low haemoglobin", "low hemoglobin", "iron deficiency"), ("iron supplement", "folic acid"), ()),
    "bone health": (("osteoporosis", "weak bones", "calcium deficiency", "bone weakness"), ("calcium supplement", "vitamin d"), ()),
    "low immunity": (("immunity", "frequent infections", "immune support"), ("vitamin c", "zinc supplement", "multivitamin"),
                     ("immunity booster",)),
    "dry eyes": (("eye dryness", "eye strain", "burning eyes", "gritty eyes"), ("eye lubricant",), ()),
    "mouth ulcer": (("canker sore", "mouth sores", "ulcer in mouth"), (), ("mouth ulcer gel",)),
    "worms": (("intestinal worms", "worm infestation", "deworming"), ("anthelmintic",), ()),
    "lice": (("head lice", "nits"), ("scabicide",), ("lice comb",)),
    "scabies": ((), ("scabicide",), ()),
}

ALIAS_TO_SYMPTOM: dict[str, str] = {
    alias: key for key, (aliases, _, _) in SYMPTOMS.items() for alias in (key, *aliases)
}


def resolve_symptom(text: str) -> str | None:
    t = " ".join(text.lower().replace("-", " ").split())
    return ALIAS_TO_SYMPTOM.get(t)

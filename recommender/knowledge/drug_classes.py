"""
Everyday drug-class names -> WHO ATC prefixes.

Used to resolve what people and doctors say ("an antihistamine", "avoid NSAIDs",
"allergic to penicillin", "sulfa allergy") into catalog products via product.atc_codes.

A product belongs to a class if ANY of its (route-aware) ATC codes starts with ANY prefix.
Prefixes marked systemic-only intentionally exclude topical/eye forms of the same drug.
"""

from __future__ import annotations

import re

# canonical class -> (ATC prefixes, aliases)
DRUG_CLASSES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # pain / inflammation
    # all routes: oral/systemic, topical gels (M02AA) and eye drops (S01BC)
    "nsaid": (("M01A", "M02AA", "N02BA", "S01BC"), ("nsaids", "nsaid", "non steroidal anti inflammatory", "anti inflammatory painkiller")),
    "systemic nsaid": (("M01A", "N02BA"), ("oral nsaid", "oral painkiller nsaid")),
    "topical nsaid": (("M02AA",), ("pain relief gel", "topical painkiller")),
    "salicylate": (("N02BA", "B01AC06", "M02AC"), ("salicylates", "aspirin like")),
    "paracetamol": (("N02BE01",), ("acetaminophen", "crocin", "dolo", "calpol")),
    # generic "painkiller" = non-opioid only; opioids (N02A) and gabapentinoids (N02BF) only when named
    # (N02BG left out too: it holds flupirtine, withdrawn in the EU for liver toxicity)
    "analgesic": (("N02BA", "N02BB", "N02BE", "M01A"),
                  ("painkiller", "pain killer", "pain reliever", "analgesics")),
    "antipyretic": (("N02BE", "N02BA", "M01AE01"), ("fever reducer", "fever medicine")),
    "opioid": (("N02A", "R05DA"), ("opioids", "opiate", "narcotic painkiller")),
    "muscle relaxant": (("M03",), ("muscle relaxants",)),
    "anti inflammatory enzyme": (("M09AB",), ("serratiopeptidase",)),
    # respiratory / allergy
    "antihistamine": (("R06A", "S01GX", "R01AC"), ("antihistamines", "anti allergic", "anti allergy", "allergy tablet")),
    "non sedating antihistamine": (("R06AE07", "R06AE09", "R06AX13", "R06AX26", "R06AX27", "R06AX29", "R06AX22"),
                                   ("non drowsy antihistamine", "second generation antihistamine")),
    "decongestant": (("R01AA", "R01AB", "R01B"), ("decongestants", "blocked nose medicine")),
    "systemic decongestant": (("R01B",), ("oral decongestant", "phenylephrine", "pseudoephedrine")),
    "nasal decongestant": (("R01AA", "R01AB"), ("nasal spray decongestant", "nose drops")),
    "expectorant": (("R05CA",), ("expectorants",)),
    "mucolytic": (("R05CB",), ("mucolytics", "mucus thinner")),
    "cough expectorant": (("R05C",), ("wet cough syrup", "productive cough medicine", "chesty cough syrup")),
    "antitussive": (("R05D",), ("cough suppressant", "cough suppressants", "dry cough syrup")),
    "cold remedy": (("R05X", "R05", "R01B"), ("cold medicine", "cough and cold", "cold and flu")),
    "bronchodilator": (("R03A", "R03C", "R03D"), ("bronchodilators", "inhaler for asthma", "reliever inhaler")),
    "inhaled corticosteroid": (("R03BA", "R03AK", "R03AL"), ("preventer inhaler", "steroid inhaler")),
    "leukotriene antagonist": (("R03DC",), ("montelukast like",)),
    "throat lozenge": (("R02A",), ("lozenges", "sore throat lozenge")),
    # GI
    "antacid": (("A02A",), ("antacids",)),
    "ppi": (("A02BC",), ("proton pump inhibitor", "proton pump inhibitors", "ppis")),
    "h2 blocker": (("A02BA",), ("h2 blockers", "h2 antagonist")),
    "acid reducer": (("A02A", "A02B"), ("acidity medicine", "acid reflux medicine", "gastric")),
    "antiemetic": (("A04A", "A03FA"), ("antiemetics", "anti nausea", "anti vomiting")),
    "prokinetic": (("A03FA",), ("prokinetics",)),
    "antispasmodic": (("A03A", "A03B", "A03D"), ("antispasmodics", "stomach cramp medicine")),
    "laxative": (("A06A",), ("laxatives", "constipation medicine", "stool softener")),
    "antidiarrheal": (("A07D", "A07B", "A07FA", "A07CA"), ("antidiarrheals", "loose motion medicine")),
    "ors": (("A07CA",), ("oral rehydration salts", "electrolyte", "electral")),
    "probiotic": (("A07FA",), ("probiotics",)),
    "digestive enzyme": (("A09A",), ("digestive enzymes",)),
    "carminative": (("A03AX", "A09"), ("gas relief", "anti flatulent", "simethicone")),
    # infections
    "antibiotic": (("J01", "D06A", "S01A", "A07AA"), ("antibiotics", "antibacterial")),
    "penicillin": (("J01C",), ("penicillins", "amoxicillin", "beta lactam")),
    "cephalosporin": (("J01DB", "J01DC", "J01DD", "J01DE", "J01DI"), ("cephalosporins",)),
    "macrolide": (("J01FA",), ("macrolides",)),
    "fluoroquinolone": (("J01MA",), ("fluoroquinolones", "quinolone", "quinolones")),
    "tetracycline": (("J01AA",), ("tetracyclines",)),
    "sulfonamide": (("J01E", "A07EC01", "D06BA", "S01AB"), ("sulfa", "sulfa drugs", "sulpha", "sulphonamide", "sulfonamides")),
    "antifungal": (("D01", "J02", "G01AF", "A07AC", "D01AC"), ("antifungals", "anti fungal")),
    "antiviral": (("J05", "D06BB", "S01AD"), ("antivirals",)),
    "antimalarial": (("P01B",), ("antimalarials",)),
    "anthelmintic": (("P02",), ("deworming", "dewormer", "anthelmintics")),
    "antiseptic": (("D08",), ("antiseptics", "disinfectant")),
    "scabicide": (("P03A",), ("scabies treatment", "lice treatment")),
    # skin / hair
    "topical corticosteroid": (("D07",), ("steroid cream", "topical steroid")),
    "emollient": (("D02A",), ("emollients", "moisturiser", "moisturizer")),   # D02B = sunscreens
    "anti acne": (("D10",), ("acne treatment", "acne cream")),
    "hair loss treatment": (("D11AX01",), ("minoxidil", "hair regrowth")),
    # ketoconazole, pyrithione zinc, selenium sulfide, ciclopirox (D11AC is too broad: it holds
    # cetrimide and povidone-iodine, which pulled in antiseptic gargles)
    "anti dandruff": (("D01AC08", "D11AX12", "D01AE13", "D01AE14"), ("dandruff treatment", "anti-dandruff")),
    # systemic steroids / hormones
    "corticosteroid": (("H02", "D07", "R03BA", "R01AD", "S01BA"), ("steroid", "steroids", "corticosteroids")),
    "systemic corticosteroid": (("H02",), ("oral steroid", "oral steroids")),
    # cardio-metabolic
    "beta blocker": (("C07",), ("beta blockers", "beta-blocker")),
    "non selective beta blocker": (("C07AA",), ()),
    "ace inhibitor": (("C09A", "C09B"), ("ace inhibitors",)),
    "arb": (("C09C", "C09D"), ("angiotensin receptor blocker", "sartan", "sartans")),
    "antihypertensive": (("C02", "C03", "C07", "C08", "C09"), ("bp medicine", "blood pressure medicine")),
    "statin": (("C10AA", "C10B"), ("statins",)),
    "anticoagulant": (("B01AA", "B01AE", "B01AF", "B01AB"), ("blood thinner", "anticoagulants")),
    "antiplatelet": (("B01AC",), ("antiplatelets",)),
    "antidiabetic": (("A10",), ("diabetes medicine", "antidiabetics")),
    "sulfonylurea": (("A10BB",), ("sulfonylureas",)),
    "insulin": (("A10A",), ()),
    "thiazolidinedione": (("A10BG",), ("glitazone", "pioglitazone")),
    # CNS
    "benzodiazepine": (("N05BA", "N05CD"), ("benzodiazepines", "sleeping pill")),
    "sedating antihistamine": (("R06AA", "R06AB", "R06AD", "R06AE05"), ("first generation antihistamine", "drowsy antihistamine")),
    "anticholinergic": (("A03AA", "A03AB", "A03B", "N04A", "G04BD"), ("anticholinergics",)),
    "antidepressant": (("N06A",), ("antidepressants",)),
    "antiepileptic": (("N03",), ("anticonvulsant", "antiepileptics")),
    # supplements
    "multivitamin": (("A11A", "A11B"), ("multivitamins", "multi vitamin")),
    "vitamin d": (("A11CC",), ("vitamin d3", "cholecalciferol")),
    # B vitamins only (A11H also holds vitamin E, which pulled in skin creams)
    "vitamin b complex": (("A11E", "A11D", "A11HA01", "A11HA02", "A11HA04", "A11HA05", "B03BA"),
                          ("b complex", "vitamin b", "b12")),
    "vitamin c": (("A11G",), ("ascorbic acid",)),
    "calcium supplement": (("A12AA", "A12AX"), ("calcium",)),
    "iron supplement": (("B03A",), ("iron", "haematinic", "hematinic")),
    "folic acid": (("B03BB",), ("folate",)),
    "zinc supplement": (("A12CB",), ("zinc",)),
    "omega 3": (("C10AX06",), ("fish oil", "omega-3")),
    # ophthalmic
    "eye lubricant": (("S01XA20", "S01KA", "S01XA"), ("artificial tears", "lubricating eye drops")),
    # misc risk classes used by rules
    "retinoid": (("D10BA", "D05BB", "D10AD"), ("retinoids", "isotretinoin")),
    "ace inhibitor or arb": (("C09",), ()),
    "misoprostol": (("A02BB",), ()),
    "valproate": (("N03AG01",), ()),
    "warfarin": (("B01AA03",), ()),
    "methotrexate": (("L04AX03", "L01BA01"), ()),
    "5 alpha reductase inhibitor": (("G04CB",), ("finasteride", "dutasteride")),
    "codeine": (("R05DA04", "N02AJ06", "N02AA59"), ()),
    "antineoplastic": (("L01",), ("chemotherapy",)),
}


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


ALIAS_TO_CLASS: dict[str, str] = {}
for _cls, (_prefixes, _aliases) in DRUG_CLASSES.items():
    ALIAS_TO_CLASS[_key(_cls)] = _cls
    for _a in _aliases:
        ALIAS_TO_CLASS.setdefault(_key(_a), _cls)


def resolve_class(text: str) -> str | None:
    """'NSAIDs' -> 'nsaid', 'blood thinner' -> 'anticoagulant', unknown -> None."""
    k = _key(text)
    if k in ALIAS_TO_CLASS:
        return ALIAS_TO_CLASS[k]
    if k.endswith("s") and k[:-1] in ALIAS_TO_CLASS:
        return ALIAS_TO_CLASS[k[:-1]]
    return None


def class_prefixes(cls: str) -> tuple[str, ...]:
    return DRUG_CLASSES[cls][0]


def atc_in(codes, prefixes: tuple[str, ...]) -> bool:
    """True if any ATC code starts with any prefix."""
    return any(c.startswith(prefixes) for c in codes)

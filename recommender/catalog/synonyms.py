"""
Curated name tables. Keys are matched spelling-insensitively (see normalize.match_key),
so only genuinely different names need an entry — not "amoxycillin" vs "amoxicillin".

SYNONYMS:      catalog / colloquial name -> WHO ATC (INN) name
ATC_OVERRIDES: ingredients WHO ATC doesn't list (common in India) -> closest ATC class
               codes, so class-level rules ("avoid NSAIDs") still apply to them.
"""

SYNONYMS: dict[str, str] = {
    # British / Indian names -> INN
    "chlorpheniramine": "chlorphenamine",
    "dicyclomine": "dicycloverine",
    "cholecalciferol": "colecalciferol",
    "vitamin d3": "colecalciferol",
    "methylcobalamin": "mecobalamin",
    "aspirin": "acetylsalicylic acid",
    "frusemide": "furosemide",
    "lignocaine": "lidocaine",
    "adrenaline": "epinephrine",
    "noradrenaline": "norepinephrine",
    "beclomethasone": "beclometasone",
    "sodium valproate": "valproic acid",
    "divalproex": "valproic acid",
    "simethicone": "silicones",
    "dimethicone": "silicones",
    "activated dimethicone": "silicones",
    "bromelain": "bromelains",
    "niacinamide": "nicotinamide",
    "vitamin c": "ascorbic acid",
    "vitamin b12": "cyanocobalamin",
    "vitamin e": "tocopherol",
    "thyroxine": "levothyroxine sodium",
    "levothyroxine": "levothyroxine sodium",
    "lactic acid bacillus": "lactic acid producing organisms",
    "lacticacidbacillus": "lactic acid producing organisms",
    "ors": "oral rehydration salt formulations",
    "oral rehydration salts": "oral rehydration salt formulations",
    "glyceryl trinitrate": "glyceryl trinitrate",
    "salmeterol xinafoate": "salmeterol",
    "nitroglycerin": "glyceryl trinitrate",
    "colistimethate": "colistin",
    "halobetasol": "ulobetasol",
    "mycophenolate": "mycophenolic acid",
    "pancreatin": "multienzymes (lipase, protease etc.)",
    "fungal diastase": "multienzymes (lipase, protease etc.)",
    "polyethylene glycol": "macrogol",
    "milk of magnesia": "magnesium hydroxide",
    "hyaluronate": "hyaluronic acid",
    "sodium hyaluronate": "hyaluronic acid",
    "hydroxypropylmethylcellulose": "hypromellose",
    "d panthenol": "dexpanthenol",
    "panthenol": "dexpanthenol",
    "glycerin": "glycerol",
    "dextrose": "glucose",
    "zinc pyrithione": "pyrithione zinc",
    "iron sucrose": "saccharated iron oxide",
    "human insulin": "insulin (human)",
    "insulin isophane": "insulin (human)",
    "lithium carbonate": "lithium",
    # vitamins / supplements that do have an ATC entry
    "vitamin a": "retinol",
    "vitamin b1": "thiamine",
    "vitamin b2": "riboflavin",
    "riboflavine": "riboflavin",
    "vitamin b6": "pyridoxine",
    "vitamin b6-pyridoxine": "pyridoxine",
    "pyridoxal 5 phosphate": "pyridoxal phosphate",
    "alpha lipoic acid": "thioctic acid",
    "coenzyme q10": "ubidecarenone",
    "co enzyme q10": "ubidecarenone",
    "l carnitine": "levocarnitine",
    "carnitine": "levocarnitine",
    "myo inositol": "inositol",
    "d chiro inositol": "inositol",
    "omega 3 fatty acid": "omega-3-triglycerides incl. other esters and acids",
    "omega 3 triglycerides": "omega-3-triglycerides incl. other esters and acids",
    "docosahexaenoic acid": "omega-3-triglycerides incl. other esters and acids",
    "dha": "omega-3-triglycerides incl. other esters and acids",
    "eicosapentaenoic acid": "omega-3-triglycerides incl. other esters and acids",
    "fish oil": "omega-3-triglycerides incl. other esters and acids",
    # US names and well-known global brands (users write these; found in ChatDoctor messages)
    "acetaminophen": "paracetamol", "tylenol": "paracetamol", "panadol": "paracetamol",
    "crocin": "paracetamol", "calpol": "paracetamol",
    "albuterol": "salbutamol", "levalbuterol": "levosalbutamol",
    "advil": "ibuprofen", "motrin": "ibuprofen", "brufen": "ibuprofen",
    "aleve": "naproxen", "disprin": "acetylsalicylic acid", "ecosprin": "acetylsalicylic acid",
    "benadryl": "diphenhydramine", "zyrtec": "cetirizine", "claritin": "loratadine",
    "allegra": "fexofenadine", "xyzal": "levocetirizine", "sudafed": "pseudoephedrine",
    "mucinex": "guaifenesin", "imodium": "loperamide", "pepcid": "famotidine",
    "nexium": "esomeprazole", "prilosec": "omeprazole", "zantac": "ranitidine",
    "flonase": "fluticasone", "otrivin": "xylometazoline", "betadine": "povidone-iodine",
    "neosporin": "neomycin", "lasix": "furosemide", "glucophage": "metformin",
    # common typos seen in the catalog
    "tazobactum": "tazobactam",
    "levocetrizine": "levocetirizine",
    "teneligliptn": "teneligliptin",
}

ATC_OVERRIDES: dict[str, list[str]] = {
    # name (as it appears after salt stripping) -> ATC codes of its class
    "levosalbutamol": ["R03AC"],        # selective beta-2 agonist (like salbutamol)
    "levalbuterol": ["R03AC"],
    "acebrophylline": ["R03DA"],        # xanthine derivative
    "serratiopeptidase": ["M09AB"],     # anti-inflammatory enzyme
    "serrapeptase": ["M09AB"],
    "trypsin chymotrypsin": ["M09AB"],
    # only listed by WHO inside combinations
    "clavulanic acid": ["J01CG"],       # beta-lactamase inhibitor (sold with amoxicillin)
    "cilastatin": ["J01DH"],
    "imipenem": ["J01DH"],
    "sacubitril": ["C09DX"],
    "lumefantrine": ["P01BF"],
    "arteether": ["P01BE"],
    "alpha-beta arteether": ["P01BE"],
    # safety-relevant topical/class members
    "methyl salicylate": ["M02AC"],     # salicylate: relevant to aspirin allergy
    "metaxalone": ["M03BX"],            # muscle relaxant
    "coal tar": ["D05AA"],
    "ferric carboxymaltose": ["B03AC"],
    "l methylfolate": ["B03BB"],
    "l methyl folate": ["B03BB"],
    "levomefolate": ["B03BB"],
    "recombinant human erythropoietin alfa": ["B03XA"],
    "erythropoietin": ["B03XA"],
    # minerals and multivitamins (supplement classes)
    "elemental iron": ["B03A"], "iron": ["B03A"],
    "elemental calcium": ["A12AA"], "calcium": ["A12AA"],
    "elemental zinc": ["A12CB"], "zinc": ["A12CB"],
    "elemental magnesium": ["A12CC"], "magnesium": ["A12CC"],
    "selenium": ["A12CE"], "elemental selenium": ["A12CE"],
    "chromium": ["A12CX"], "chromium picolinate": ["A12CX"],
    "multivitamins": ["A11A"], "multi vitamins": ["A11A"],
    "multi vitamins with minerals": ["A11A"],
    "multi minerals": ["A12C"], "multiminerals": ["A12C"],
    # probiotics -> antidiarrheal microorganisms
    "lactobacillus acidophilus": ["A07FA"], "lactobacillus rhamnosus": ["A07FA"],
    "lactobacillus sporogenes": ["A07FA"], "bacillus clausii": ["A07FA"],
    "bifidobacterium longum": ["A07FA"], "streptococcus thermophilus": ["A07FA"],
    "clostridium butyricum": ["A07FA"], "bacillus mesentericus": ["A07FA"],
    "saccharomyces boulardii": ["A07FA"],
}

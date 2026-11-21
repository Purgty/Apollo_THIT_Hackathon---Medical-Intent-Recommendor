"""
Phase 1 build: Sample_Catalog.csv -> clean, enriched tables in data/build/.

    python -m recommender.catalog.build

Outputs
  products.parquet             one row per product (product_id = Sr.No) with normalised
                               form/route, brand, price, tags, canonical ingredients, ATC codes
  product_ingredients.parquet  one row per (product, ingredient) with strength
  ingredients.parquet          one row per canonical ingredient with ATC codes + product count
  unmapped_ingredients.csv     ingredients with no ATC class, by product count (review list)
"""

from __future__ import annotations

import html
import re
import sys
import time

import pandas as pd

from recommender.catalog.molecules import parse_molecules
from recommender.catalog.normalize import IngredientNormalizer
from recommender.config import (
    BRANDS_PARQUET, BUILD_DIR, CATALOG_CSV, INGREDIENTS_PARQUET, PRODUCT_INGREDIENTS_PARQUET,
    PRODUCTS_PARQUET, UNMAPPED_REPORT_CSV,
)

# Exact column names in Sample_Catalog.csv. The build fails if any is missing.
COLS = {
    "Sr.No": "product_id",
    "name": "name",
    "price": "price_raw",
    "is_prescription_required": "rx_raw",
    "molecules": "molecules_raw",
    "Pack Form(Bottle, Tube , Strip etc.)": "pack_form",
    "Product Form(leaf category)": "form_raw",
    "Consume Type": "route_raw",
    "Key Ingredient": "key_ingredient",
    "Age": "age_raw",
    "Gender": "gender_raw",
    "100% vegetarian (Yes/No)": "veg_raw",
    "Product Information": "description_raw",
    "Key Benefits/Uses": "benefits_raw",
    "Direction for use/Dosage": "directions_raw",
    "Safety Information": "safety_raw",
    "Pharma Composition": "composition",
    "Classifier 1": "category_l1",
    "Classifier 2": "category_l2",
    "Classifier 3": "category_l3",
    "Product Type 1": "product_type",
}

# Product Form (237 raw values) -> small vocabulary. First match wins.
FORM_GROUPS: list[tuple[str, str]] = [
    (r"inhal|rotacap|respule|nebul|autohaler|redicap", "inhaler"),
    (r"eye drop|ear drop|nasal drop|oral drop|drops?\b", "drops"),
    (r"lozenge|pastille", "lozenge"),
    (r"tablet|\btab\b", "tablet"),
    (r"capsule|softgel|soft gel", "capsule"),
    (r"syrup|elixir|linctus|expectorant", "syrup"),
    (r"suspension", "suspension"),
    (r"injection|infusion|vial|ampoule|prefilled|cartridge|penfill", "injection"),
    (r"cream", "cream"),
    (r"ointment", "ointment"),
    (r"gel\b|jelly", "gel"),
    (r"lotion", "lotion"),
    (r"spray|mist", "spray"),
    (r"shampoo", "shampoo"),
    (r"soap|wash|cleanser|scrub", "wash"),
    (r"powder|granule|sachet|dusting", "powder"),
    (r"oil\b", "oil"),
    (r"solution|liquid|mouthwash|gargle|tincture|dilution|liniment", "liquid"),
    (r"paste", "paste"),
    (r"gumm|chocolate|\bbar\b|chew|candy|toffee", "chewable"),
    (r"patch|plaster", "patch"),
    (r"suppositor|pessar|enema", "suppository"),
    (r"serum|balm|butter|mask|toner|moisturi|sunscreen", "cosmetic"),
]

# Route -> ATC prefixes that make sense for that route (for route-aware ATC selection).
ROUTE_ATC_PREFIXES: dict[str, tuple[str, ...]] = {
    "topical": ("D", "M02", "C05", "N01B", "R01", "G01"),
    "ophthalmic": ("S01", "S03"),
    "ear": ("S02", "S03"),
    "eye/ear": ("S01", "S02", "S03"),
    "nasal": ("R01",),
    "inhalation": ("R03", "R05", "R01"),
    "vaginal": ("G01", "G02", "G03"),
    "dental": ("A01",),
}
# Local-use ATC groups. Note R01A (nasal, topical) is local but R01B (oral decongestants) is not.
LOCAL_ONLY_PREFIXES = ("D", "S01", "S02", "S03", "M02", "R01A", "R02", "A01", "G01", "C05")
# Rectal/anal products (suppositories) are usually systemic: keep systemic codes plus these.
RECTAL_EXTRA_PREFIXES = ("C05", "A06AG", "A07E")
# Systemic drug classes that should never appear in food/home products (data-error check):
# NSAIDs, analgesics, antibiotics, psychiatric, antiepileptics, cardiovascular, antihistamines,
# acid suppressants, corticosteroids, antidiabetics, oncology.
SYSTEMIC_DRUG_PREFIXES = ("M01", "N02", "J01", "N05", "N06", "N03", "C01", "C02", "C03", "C07",
                          "C08", "C09", "R06", "A02B", "H02", "A10", "L01")

# tag -> (pattern on NAME + product type + categories, pattern on description text or None).
# Gender/age words are only trusted in the name/category: descriptions say things like
# "not for children under 12" or "consult her doctor", which would create false tags.
TAG_PATTERNS: dict[str, tuple[str, str | None]] = {
    "sugar_free": (r"sugar[\s-]?free|\bsf\b|no added sugar|zero sugar",
                   r"sugar[\s-]?free|no added sugar|zero sugar|sucrose[\s-]?free|without sugar"),
    "paediatric": (r"\b(?:kids?|child(?:ren)?|baby|babies|infants?|paediatric|pediatric|junior|toddlers?|newborn|ped)\b",
                   r"\b(?:paediatric|pediatric)\b|\bfor (?:kids|children|babies|infants)\b"),
    "senior": (r"\b(?:senior|elderly|geriatric)\b", None),
    "women": (r"\b(?:women'?s?|woman|female|ladies|feminine|for her|intimate)\b", None),
    "men": (r"\b(?:men'?s?|male|for him|beard)\b", None),
    "pregnancy_mention": (r"pregnan|prenatal|maternal", r"pregnan"),
    "lactation_mention": (r"lactat|breast[\s-]?feed", r"lactat|breast[\s-]?feed"),
    "vegan": (r"\bvegan\b", r"\bvegan\b|plant[\s-]?based"),
    "gluten_free": (r"gluten[\s-]?free", r"gluten[\s-]?free"),
    "ayurvedic": (r"ayurved", r"ayurved"),
    "homeopathic": (r"homoeo|homeopath|mother tincture|dilution", None),
    "alcohol_free": (r"alcohol[\s-]?free", r"alcohol[\s-]?free"),
    "spf": (r"\bspf\b|sunscreen|sun screen|sun block", None),
}

FORM_WORDS = r"tablets?|capsules?|syrup|suspension|injection|cream|gel|ointment|lotion|drops?|spray|" \
             r"inhaler|powder|sachet|solution|soap|shampoo|oil|kit|strip|vial|respules?|softgels?|" \
             r"rotacaps?|lozenges?|granules?|liquid|wash|serum|plus|forte|ds|sr|er|xr|cr|mr|od|cv|lb|kid"


def _clean_text(t: str) -> str:
    if not t:
        return ""
    t = html.unescape(html.unescape(t))
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _form_group(form: str, route: str, name: str = "") -> str:
    # the name overrides mislabelled forms ("Vicks Cough Drops" is labelled "Drops" but is a lozenge)
    if re.search(r"lozenge|pastille|cough drops", name.lower()):
        return "lozenge"
    f = form.lower()
    for pat, grp in FORM_GROUPS:
        if re.search(pat, f):
            return grp
    if route == "inhalation":
        return "inhaler"
    if route == "non consumable":
        return "device"
    return "other"


def _brand(name: str, is_drug: bool) -> str:
    """Brand proxy: leading tokens before strength/form words (max 2 for drugs, 1 otherwise)."""
    tokens = re.split(r"[\s,\-/]+", name.lower().strip())
    out: list[str] = []
    for tok in tokens:
        if not tok or re.search(r"\d", tok) or re.fullmatch(FORM_WORDS, tok.strip("'s.()")):
            break
        out.append(tok.strip("()'"))
        if len(out) == (2 if is_drug else 1):
            break
    return " ".join(out) or tokens[0]


def _route_atc(codes: set[str], route: str) -> list[str]:
    """Keep ATC codes consistent with the product's route; fall back to all codes."""
    if not codes:
        return []
    if route in ROUTE_ATC_PREFIXES:
        keep = {c for c in codes if c.startswith(ROUTE_ATC_PREFIXES[route])}
    elif route in ("rectal", "anal"):
        keep = {c for c in codes
                if not c.startswith(LOCAL_ONLY_PREFIXES) or c.startswith(RECTAL_EXTRA_PREFIXES)}
    else:  # oral / parenteral / sublingual / buccal -> systemic codes
        keep = {c for c in codes if not c.startswith(LOCAL_ONLY_PREFIXES)}
    return sorted(keep or codes)


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(CATALOG_CSV, encoding="utf-8", dtype=str, keep_default_na=False)
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        sys.exit(f"Catalog is missing expected columns: {missing}\nFound: {list(df.columns)}")
    return df[list(COLS)].rename(columns=COLS).apply(lambda s: s.str.strip())


def build() -> None:
    t0 = time.perf_counter()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    print(f"loaded {len(df):,} products from {CATALOG_CSV.name}")

    # --- basic fields --------------------------------------------------------
    df["product_id"] = df["product_id"].astype(int)
    df["price"] = pd.to_numeric(df["price_raw"].str.replace(",", ""), errors="coerce")
    df["is_rx"] = df["rx_raw"] == "1"
    df["route"] = df["route_raw"].str.lower()
    df["form_group"] = [_form_group(f, r, n) for f, r, n in zip(df["form_raw"], df["route"], df["name"])]
    df["age_group"] = df["age_raw"].str.lower()                      # '' = unknown (91%)
    df["gender"] = df["gender_raw"].str.lower().replace({"unisex": "all"})  # '' = unknown
    df["is_vegetarian"] = df["veg_raw"].str.lower().eq("yes")        # False = unknown, not "non-veg"
    for col in ("description", "benefits", "directions", "safety"):
        df[col] = df[f"{col}_raw"].map(_clean_text)
    for col in ("category_l1", "category_l2", "category_l3", "product_type"):
        df[col] = df[col].str.lower()

    # --- ingredients -----------------------------------------------------------
    norm = IngredientNormalizer()
    pi_rows: list[dict] = []
    ingredients_col, atc_col, n_ing = [], [], []
    for pid, mol, route in zip(df["product_id"], df["molecules_raw"], df["route"]):
        comps = parse_molecules(mol)
        names, codes = [], set()
        for c in comps:
            r = norm.resolve(c.raw_name)
            names.append(r.canonical)
            codes.update(r.atc_codes)
            pi_rows.append({"product_id": pid, "ingredient": r.canonical, "raw_name": c.raw_name,
                            "strength_value": c.value, "strength_unit": c.unit,
                            "atc_codes": list(r.atc_codes), "match_method": r.method})
        ingredients_col.append(sorted(set(names)))
        atc_col.append(_route_atc(codes, route))
        n_ing.append(len(set(names)))
    df["ingredients"] = ingredients_col
    df["atc_codes"] = atc_col
    df["n_ingredients"] = n_ing
    df["is_combination"] = df["n_ingredients"] > 1
    df["is_drug"] = df["n_ingredients"] > 0

    # --- brand, tags -------------------------------------------------------------
    df["brand"] = [_brand(n, d) for n, d in zip(df["name"], df["is_drug"])]
    name_blob = (df["name"] + " | " + df["product_type"] + " | " + df["category_l2"] + " | " +
                 df["category_l3"]).str.lower()
    text_blob = (df["description"] + " " + df["benefits"] + " " + df["key_ingredient"]).str.lower()
    for tag, (name_pat, text_pat) in TAG_PATTERNS.items():
        hit = name_blob.str.contains(name_pat, regex=True)
        if text_pat:
            hit |= text_blob.str.contains(text_pat, regex=True)
        df[f"tag_{tag}"] = hit
    df["tag_paediatric"] |= df["age_group"].isin(["child", "infant"])
    df["tag_senior"] |= df["age_group"].eq("elderly")
    df["tag_women"] |= df["gender"].eq("female")
    df["tag_men"] |= df["gender"].eq("male")
    df["tag_vegetarian"] = df["is_vegetarian"]
    # systemic drug classes filed under food/home categories = data error (e.g. a badam drink
    # mix listing aceclofenac). Medicated soaps/shampoos in personal care are legitimate.
    systemic = df["atc_codes"].map(lambda cs: any(c.startswith(SYSTEMIC_DRUG_PREFIXES) for c in cs))
    df["data_conflict"] = systemic & df["category_l1"].isin(["food & beverages", "home needs"])

    keep = ["product_id", "name", "brand", "price", "is_rx", "is_drug", "is_combination",
            "n_ingredients", "ingredients", "atc_codes", "molecules_raw", "composition",
            "form_raw", "form_group", "pack_form", "route", "age_group", "gender", "is_vegetarian",
            "category_l1", "category_l2", "category_l3", "product_type", "key_ingredient",
            "description", "benefits", "directions", "safety", "data_conflict",
            *[f"tag_{t}" for t in TAG_PATTERNS]]
    products = df[keep]
    products.to_parquet(PRODUCTS_PARQUET, index=False)

    # brand token -> most common ingredient set (lets "Dolo 650" resolve to paracetamol)
    drugs = products[products["is_drug"]]
    bt = pd.DataFrame({"brand_token": drugs["brand"].str.split().str[0],
                       "ing": drugs["ingredients"].map("|".join)})
    top = (bt.groupby(["brand_token", "ing"]).size().reset_index(name="n")
             .sort_values("n", ascending=False).drop_duplicates("brand_token"))
    top["ingredients"] = top["ing"].str.split("|")
    top[["brand_token", "ingredients", "n"]].to_parquet(BRANDS_PARQUET, index=False)

    pi = pd.DataFrame(pi_rows)
    pi.to_parquet(PRODUCT_INGREDIENTS_PARQUET, index=False)

    ing = (pi.groupby("ingredient")
             .agg(n_products=("product_id", "nunique"),
                  atc_codes=("atc_codes", lambda s: sorted({c for codes in s for c in codes})),
                  match_method=("match_method", lambda s: s.mode().iat[0]),
                  raw_names=("raw_name", lambda s: sorted(set(s))[:10]))
             .reset_index().sort_values("n_products", ascending=False))
    ing.to_parquet(INGREDIENTS_PARQUET, index=False)
    ing[ing["atc_codes"].str.len() == 0][["ingredient", "n_products", "raw_names"]] \
        .to_csv(UNMAPPED_REPORT_CSV, index=False)

    # --- summary -----------------------------------------------------------------
    rows = len(pi)
    mapped = (pi["atc_codes"].str.len() > 0).sum()
    drugs = products["is_drug"]
    print(f"products: {len(products):,}  (drugs {drugs.sum():,}, non-drug {(~drugs).sum():,})")
    print(f"product-ingredient rows: {rows:,}  mapped to ATC: {mapped / rows:.1%}")
    print(f"drug products with >=1 ATC class: {(products.loc[drugs, 'atc_codes'].str.len() > 0).mean():.1%}")
    print(f"canonical ingredients: {len(ing):,}  (unmapped list -> {UNMAPPED_REPORT_CSV.name})")
    print("form groups:", products["form_group"].value_counts().head(12).to_dict())
    print("tags:", {t: int(products[f'tag_{t}'].sum()) for t in TAG_PATTERNS})
    print(f"data conflicts flagged: {int(products['data_conflict'].sum())}")
    print(f"done in {time.perf_counter() - t0:.0f}s -> {BUILD_DIR}")


if __name__ == "__main__":
    build()

"""
Ingredient normaliser: any drug/ingredient name -> canonical ingredient + WHO ATC codes.

Used for BOTH the catalog (offline build) and names extracted from conversations
(online), so "Amoxycillin", "amoxicillin trihydrate" and "AMOXICILLIN-500MG" all
land on the same canonical ingredient.

Resolution order:
  1. curated synonym table (Indian/British names, brands-as-salts, typos)
  2. exact match against WHO ATC substance names
  3. same, after stripping salt/ester words ("hydrochloride", "medoxomil", ...)
  4. fuzzy match against ATC names (high threshold, long names only)
  5. unmapped -> canonical = cleaned name, no ATC codes
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd
from rapidfuzz import fuzz, process

from recommender.catalog.synonyms import ATC_OVERRIDES, SYNONYMS
from recommender.config import ATC_HIERARCHY_CSV

# Salt / ester / hydrate / pharmacopoeia words that don't change the active moiety.
SALT_WORDS = {
    "hydrochloride", "hcl", "dihydrochloride", "hydrobromide", "sodium", "disodium", "potassium",
    "magnesium", "maleate", "sulphate", "sulfate", "mesylate", "mesilate", "besylate", "besilate",
    "succinate", "tartrate", "bitartrate", "citrate", "phosphate", "acetate", "dipropionate",
    "propionate", "valerate", "furoate", "fumarate", "bromide", "nitrate", "trihydrate",
    "monohydrate", "dihydrate", "hemihydrate", "sesquihydrate", "anhydrous", "proxetil", "axetil",
    "pivoxil", "cilexetil", "hyclate", "lactate", "gluconate", "palmitate", "decanoate",
    "enanthate", "estolate", "stearate", "ethylsuccinate", "embonate", "pamoate", "oxalate",
    "malate", "xinafoate", "tosylate", "napadisilate", "ip", "bp", "usp", "base", "micronised",
    "micronized", "hydrate", "salt", "medoxomil", "erbumine", "tromethamine", "diethylamine",
    "diethylammonium", "acetonide", "etabonate", "carbonate", "chloride", "mofetil", "olamine",
    "elemental", "extract", "ph", "eur",
}
# Note: stripping is only used as a *fallback* lookup, after the full name failed, so
# "sodium chloride" still matches its own ATC entry before "sodium" is ever stripped.


def match_key(name: str) -> str:
    """Spelling-insensitive key: lowercase ASCII, ph->f, y->i, ae/oe->e, th->t, alnum only."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", " ", s)  # drop parentheticals: "vitamin d3 (cholecalciferol)"
    for a, b in (("ph", "f"), ("ae", "e"), ("oe", "e"), ("th", "t"), ("y", "i")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9]", "", s)


def clean_name(name: str) -> str:
    """Readable lowercase name with whitespace collapsed (used for unmapped ingredients)."""
    s = re.sub(r"\s+", " ", name.lower()).strip(" .,-")
    return s


# Stereo / chemical prefixes that WHO names usually omit: "L ARGININE", "N-ACETYLCYSTEINE".
STEREO_PREFIXES = {"l", "d", "dl", "n", "s", "r"}


def strip_salts(name: str) -> str:
    words = re.split(r"[\s,\-]+", clean_name(name))
    kept = [w for w in words if w and w not in SALT_WORDS]
    while len(kept) > 1 and kept[0] in STEREO_PREFIXES:
        kept = kept[1:]
    return " ".join(kept)


@dataclass(frozen=True)
class Resolved:
    canonical: str           # canonical ingredient name (INN where known)
    atc_codes: tuple[str, ...] = field(default_factory=tuple)
    method: str = "unmapped"  # synonym | exact | salt_stripped | fuzzy | override | unmapped
    score: float = 0.0


class IngredientNormalizer:
    def __init__(self, atc_csv=ATC_HIERARCHY_CSV, fuzzy_threshold: float = 93.0) -> None:
        atc = pd.read_csv(atc_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        atc = atc[(atc["ATC code"].str.len() == 7) & ~atc["Name"].str.contains("combination", case=False)]
        self._by_key: dict[str, tuple[str, set[str]]] = {}
        self._by_stripped_key: dict[str, tuple[str, set[str]]] = {}
        for code, name in zip(atc["ATC code"], atc["Name"]):
            name = name.strip().lower()
            self._by_key.setdefault(match_key(name), (name, set()))[1].add(code)
            sk = match_key(strip_salts(name))
            if sk:
                self._by_stripped_key.setdefault(sk, (name, set()))[1].add(code)
        self._keys = list(self._by_key)
        self._fuzzy_threshold = fuzzy_threshold
        self._syn = {match_key(k): v for k, v in SYNONYMS.items()}
        self._overrides = {match_key(k): tuple(v) for k, v in ATC_OVERRIDES.items()}

    def atc_names(self) -> list[str]:
        """All WHO ATC substance names (lowercase)."""
        return [name for name, _ in self._by_key.values()]

    def _lookup(self, key: str) -> tuple[str, set[str], str] | None:
        if key in self._by_key:
            n, c = self._by_key[key]
            return n, c, "exact"
        if key in self._by_stripped_key:
            n, c = self._by_stripped_key[key]
            return n, c, "salt_stripped"
        return None

    @lru_cache(maxsize=200_000)
    def resolve(self, raw: str) -> Resolved:
        if not raw or not raw.strip():
            return Resolved("", (), "unmapped")
        key = match_key(raw)
        stripped = strip_salts(raw)
        skey = match_key(stripped)

        # 1. curated synonyms (on full name, then salt-stripped name)
        for k in (key, skey):
            if k in self._syn:
                target = self._syn[k]
                hit = self._lookup(match_key(target))
                codes = set(hit[1]) if hit else set()
                codes |= set(self._overrides.get(match_key(target), ()))
                return Resolved(hit[0] if hit else target, tuple(sorted(codes)), "synonym", 100)

        # 2/3. exact, then salt-stripped
        for k in (key, skey):
            hit = self._lookup(k)
            if hit:
                n, c, method = hit
                if k == skey and k != key:
                    method = "salt_stripped"
                return Resolved(n, tuple(sorted(c | set(self._overrides.get(k, ())))), method, 100)

        # curated ATC for drugs WHO doesn't list (common in India)
        for k in (key, skey):
            if k in self._overrides:
                return Resolved(clean_name(raw), self._overrides[k], "override", 100)

        # 4. fuzzy
        if len(skey) >= 8:
            best = process.extractOne(skey, self._keys, scorer=fuzz.ratio)
            if best and best[1] >= self._fuzzy_threshold:
                n, c = self._by_key[best[0]]
                return Resolved(n, tuple(sorted(c)), "fuzzy", float(best[1]))

        return Resolved(clean_name(raw), (), "unmapped")

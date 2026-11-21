"""
Parse the catalog's `molecules` column.

Format:  "ACECLOFENAC-100MG+PARACETAMOL-325MG+SERRATIOPEPTIDASE-15MG"
         "KETOCONAZOLE-2%W/V"   "LACTOBACILLUS-5 BILLION CFU"   "OMEGA-3 FATTY ACID"
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Units seen in the catalog (case-insensitive). Anything else after "-<number>" is
# treated as part of the name (e.g. "OMEGA-3 FATTY ACID").
_UNIT = re.compile(
    r"""^(
        %\s*[WV]\s*/\s*[WV] | %
      | (MCG|MG|GM|G|ML|I\.?U\.?|AU|MIU|UNITS?|M|B|NA)(\s*/\s*[\d.]*\s*(ML|GM|G|MG))?
      | (MILLIONS?|BILLIONS?|LAKHS?)\s*(SPORES|PORES|CFU|CELLS|IU)?
      | MILLIONS\s*PORES
    )(\s*-\s*[A-Z]{2})?$""",
    re.IGNORECASE | re.VERBOSE,
)
_STRENGTH = re.compile(r"^(?P<name>.*)-\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>.*)$")


@dataclass(frozen=True)
class Component:
    raw_name: str
    value: float | None
    unit: str | None


def _clean_unit(unit: str) -> str | None:
    u = re.sub(r"\s+", "", unit.upper()).replace("I.U.", "IU").replace("I.U", "IU")
    u = re.sub(r"-(SR|ER|PR|CR|XR|DR)$", "", u)  # release type sometimes glued to the unit
    return u or None


def parse_component(part: str) -> Component:
    part = part.strip().strip(".")
    m = _STRENGTH.match(part)
    if m and _UNIT.match(m.group("unit").strip() or "MG"):
        name = m.group("name").strip(" -")
        unit = m.group("unit").strip()
        if unit.upper() == "NA":
            return Component(name, None, None)
        return Component(name, float(m.group("value")), _clean_unit(unit) if unit else None)
    # second format seen in the catalog: "BIOTIN 10 MG", "VITAMIN D3 1000 IU", "LYCOPENE 10%"
    m = _SPACED_STRENGTH.match(part)
    if m:
        return Component(m.group("name").strip(), float(m.group("value")), _clean_unit(m.group("unit")))
    return Component(part, None, None)


_SPACED_STRENGTH = re.compile(r"^(?P<name>.*?[A-Za-z].*?)\s+(?P<value>\d+(?:\.\d+)?)\s*"
                              r"(?P<unit>MCG|MG|GM|G|IU|ML|%\s*W/[WV]|%)\s*$", re.IGNORECASE)


def parse_molecules(text: str) -> list[Component]:
    """Split a `molecules` cell into components. Empty input -> []."""
    if not text or not text.strip():
        return []
    comps = [parse_component(p) for p in text.split("+") if p.strip()]
    return [c for c in comps if c.raw_name.strip().lower() not in JUNK_NAMES]


# Placeholder values found in the molecules column.
JUNK_NAMES = {"", "na", "n/a", "nil", "none", "not available in whocc-atc", "not available"}

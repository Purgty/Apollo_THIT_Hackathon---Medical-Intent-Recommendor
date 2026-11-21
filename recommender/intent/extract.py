"""
Extraction entry point: LLM (if configured) cross-checked by the rule extractor.

  * LLM drug mentions are kept only if they resolve to a known ingredient, class or brand —
    anything else is dropped and reported (no invented drugs reach retrieval).
  * Safety-relevant lists (allergies, avoid, conditions, current meds) are the UNION of both
    extractors, so a constraint either one finds is applied.
  * If the LLM is not configured or fails, the rule result is used and the reason recorded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from recommender.catalog.normalize import IngredientNormalizer
from recommender.intent.llm_extractor import LLMExtractor, LLMUnavailable, llm_configured
from recommender.intent.rule_extractor import RuleExtractor
from recommender.intent.schema import ExtractedIntent, MedicineMention
from recommender.intent.semantic_matcher import SemanticMatcher
from recommender.knowledge.drug_classes import resolve_class


@dataclass
class ExtractionMeta:
    source: str = "rules"                       # rules | llm+rules | rules (llm failed)
    llm_error: str | None = None
    dropped_mentions: list[str] = field(default_factory=list)
    added_by_rules: list[str] = field(default_factory=list)


def _union(a: list, b: list) -> list:
    return list(dict.fromkeys([*a, *b]))


class IntentExtractor:
    def __init__(self, norm: IngredientNormalizer, encoder=None) -> None:
        """encoder: optional sentence-embedding model (enables colloquial symptom matching)."""
        self.norm = norm
        self.rules = RuleExtractor(norm, SemanticMatcher(encoder) if encoder is not None else None)
        self.llm = LLMExtractor() if llm_configured() else None

    def _validate_medicine(self, m: MedicineMention) -> list[MedicineMention]:
        """LLM medicine -> resolved mentions ([] if it's not a real ingredient/brand)."""
        r = self.norm.resolve(m.name)
        if r.method != "unmapped":
            return [m.model_copy(update={"name": r.canonical})]
        brand = self.rules.brand_map.get(m.name.lower().split()[0]) if m.name.strip() else None
        if brand:
            return [MedicineMention(name=i, strength=m.strength, form=m.form) for i in brand]
        lex = self.rules.drug_lexicon.get(" ".join(m.name.lower().split()))
        if lex and lex[0] == "ingredient":
            return [m.model_copy(update={"name": lex[1]})]
        return []

    def extract(self, user_query: str, doctor_response: str = "") -> tuple[ExtractedIntent, ExtractionMeta]:
        meta = ExtractionMeta()
        rule_it = self.rules.extract(user_query, doctor_response)
        if self.llm is None:
            return rule_it, meta
        try:
            llm_it = self.llm.extract(user_query, doctor_response)
        except LLMUnavailable as exc:
            meta.source, meta.llm_error = "rules (llm failed)", str(exc)
            return rule_it, meta

        meta.source = "llm+rules"
        it = llm_it.model_copy(deep=True)

        meds: list[MedicineMention] = []
        classes = list(it.advised_classes)
        for m in it.advised_medicines:
            cls = resolve_class(m.name)
            if cls:
                classes.append(cls)
                continue
            resolved = self._validate_medicine(m)
            if not resolved:
                meta.dropped_mentions.append(m.name)
            meds.extend(resolved)
        it.advised_classes = [resolve_class(c) or c for c in classes]

        have = {m.name for m in meds}
        for m in rule_it.advised_medicines:
            if m.name not in have and m.name not in it.avoid and m.name not in it.allergies:
                meds.append(m)
                meta.added_by_rules.append(m.name)
        it.advised_medicines = meds
        for fld in ("advised_classes", "allergies", "avoid", "conditions", "current_medications",
                    "symptoms", "preferred_forms", "product_needs", "dietary"):
            before = set(getattr(it, fld))
            setattr(it, fld, _union(getattr(it, fld), getattr(rule_it, fld)))
            meta.added_by_rules += [f"{fld}:{x}" for x in getattr(it, fld) if x not in before]
        it.age = it.age if it.age is not None else rule_it.age
        it.gender = it.gender or rule_it.gender
        it.pregnant = it.pregnant or rule_it.pregnant
        it.breastfeeding = it.breastfeeding or rule_it.breastfeeding
        return it, meta

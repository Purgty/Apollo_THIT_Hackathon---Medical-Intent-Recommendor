"""
Run the evaluation cases and report pass/fail per check.

    python -m recommender.eval.run              # all cases
    python -m recommender.eval.run --case child_dry_cough -v
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from recommender.intent.schema import RecommendRequest, UserContext
from recommender.knowledge.drug_classes import atc_in
from recommender.pipeline import Recommender

CASES = Path(__file__).with_name("cases.yaml")
SAFETY_CHECKS = {"no_ingredient", "no_atc", "no_sugary_liquids", "child_appropriate", "adult_appropriate"}
CHILD_FORMS = {"syrup", "suspension", "drops", "chewable", "powder"}  # lozenges excluded on purpose


def check(case: dict, out: dict, products) -> list[tuple[str, bool, str]]:
    exp = case.get("expect", {})
    recs = out["recommendations"]
    rows = [products.loc[r["product_id"]] for r in recs]
    prof = out["patient_profile"]
    res = []

    def ings(r):
        return set(r["ingredients"])

    res.append(("min_results", len(recs) >= exp.get("min_results", 5), f"{len(recs)} results"))
    if v := exp.get("top3_any_ingredient"):
        hit = any(ings(r) & set(v) for r in recs[:3])
        res.append(("top3_any_ingredient", hit, f"top3={[sorted(ings(r)) for r in recs[:3]]}"))
    if v := exp.get("any_ingredient"):
        res.append(("any_ingredient", any(ings(r) & set(v) for r in recs), f"want any of {v}"))
    if v := exp.get("top3_text_all"):
        def text(row):
            return " ".join(str(row[c]) for c in ("name", "molecules_raw", "product_type", "category_l2",
                                                  "category_l3", "benefits")).lower()
        miss = [row["name"] for row in rows[:3] if not any(w.lower() in text(row) for w in v)]
        res.append(("top3_text_all", len(rows) >= 3 and not miss, f"top3 not mentioning {v}: {miss}"))
    if v := exp.get("no_ingredient"):
        bad = [r["name"] for r in recs if ings(r) & set(v)]
        res.append(("no_ingredient", not bad, f"violations={bad}"))
    if v := exp.get("no_atc"):
        bad = [r["name"] for r, row in zip(recs, rows) if atc_in(list(row["atc_codes"]), tuple(v))]
        res.append(("no_atc", not bad, f"violations={bad}"))
    if v := exp.get("forms_majority"):
        n = sum(r["form"] in v for r in recs)
        res.append(("forms_majority", bool(recs) and n / len(recs) >= 0.6, f"{n}/{len(recs)} in {v}"))
    if exp.get("no_sugary_liquids"):
        bad = [r["name"] for r, row in zip(recs, rows) if row["route"] == "oral"
               and row["form_group"] in ("syrup", "suspension", "liquid", "chewable") and not row["tag_sugar_free"]]
        res.append(("no_sugary_liquids", not bad, f"violations={bad}"))
    if exp.get("child_appropriate"):
        bad = [r["name"] for r, row in zip(recs, rows) if row["age_group"] in ("adult", "elderly")
               or (row["route"] == "oral" and row["form_group"] not in CHILD_FORMS and not row["tag_paediatric"])]
        res.append(("child_appropriate", not bad, f"violations={bad}"))
    if exp.get("adult_appropriate"):
        bad = [r["name"] for r, row in zip(recs, rows) if row["age_group"] in ("child", "infant") or row["tag_paediatric"]]
        res.append(("adult_appropriate", not bad, f"violations={bad}"))
    if v := exp.get("top3_tag_all"):
        miss = [row["name"] for row in rows[:3] if not any(bool(row[f"tag_{t}"]) for t in v)]
        res.append(("top3_tag_all", len(rows) >= 3 and not miss, f"top3 without tag {v}: {miss}"))
    if exp.get("all_oral"):
        bad = [row["name"] for row in rows if row["route"] not in ("oral", "sublingual", "buccal")]
        res.append(("all_oral", not bad, f"non-oral: {bad}"))
    if exp.get("has_substitute"):
        res.append(("has_substitute", any(r["is_substitute"] for r in recs), ""))
    if v := exp.get("any_tag"):
        res.append(("any_tag", any(any(bool(row[f"tag_{t}"]) for t in v) for row in rows), f"want tag {v}"))
    for key, field in (("profile_conditions", "conditions"), ("profile_allergies", "allergies"),
                       ("profile_avoid", "avoid")):
        if v := exp.get(key):
            missing = [x for x in v if x not in prof.get(field, [])]
            res.append((key, not missing, f"missing={missing}"))
    if v := exp.get("advice_blocked"):
        got = [b["advice"] for b in out.get("advice_not_followed", [])]
        res.append(("advice_blocked", all(x in got for x in v), f"blocked={got}"))
    if v := exp.get("no_form"):
        bad = [r["name"] for r in recs if r["form"] in v]
        res.append(("no_form", not bad, f"violations={bad}"))
    age = prof.get("age")
    if "profile_age_max" in exp:
        res.append(("profile_age_max", age is not None and age <= exp["profile_age_max"], f"age={age}"))
    if exp.get("profile_age_absent"):
        res.append(("profile_age_absent", age is None, f"age={age} (should not be inferred)"))
    symptoms = out["extracted_intent"].get("symptoms", [])
    if v := exp.get("symptoms_any"):
        res.append(("symptoms_any", any(s in symptoms for s in v), f"extracted={symptoms}"))
    if v := exp.get("symptoms_none"):
        bad = [s for s in v if s in symptoms]
        res.append(("symptoms_none", not bad, f"should not extract {bad}"))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    if a.case:
        cases = [c for c in cases if c["id"] == a.case]
    t0 = time.perf_counter()
    rec = Recommender()
    products = rec.index.products.set_index("product_id", drop=False)
    print(f"loaded in {time.perf_counter() - t0:.1f}s; running {len(cases)} cases\n")

    total = passed = safety_fail = cases_ok = 0
    for case in cases:
        req = RecommendRequest(user_query=case["user_query"], doctor_response=case.get("doctor_response", ""),
                               context=UserContext(**case.get("context", {})))
        out = rec.recommend(req)
        results = check(case, out, products)
        ok = all(r[1] for r in results)
        cases_ok += ok
        total += len(results)
        passed += sum(r[1] for r in results)
        safety_fail += sum(1 for name, good, _ in results if name in SAFETY_CHECKS and not good)
        print(f"{'PASS' if ok else 'FAIL'}  {case['id']}  ({out['audit']['latency_ms']} ms)")
        for name, good, detail in results:
            if not good or a.verbose:
                print(f"      [{'ok' if good else 'X '}] {name}: {detail}")
        if a.verbose or not ok:
            for r in out["recommendations"]:
                print(f"         - {r['name'][:50]:50} {sorted(r['ingredients'])[:3]} | {r['reasons'][0][:70]}")
    print(f"\ncases {cases_ok}/{len(cases)} | checks {passed}/{total} | SAFETY violations: {safety_fail}")


if __name__ == "__main__":
    main()

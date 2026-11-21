"""
Run every demo scenario (the web UI's scenario cards) and publish the outputs for readers.

    python -m recommender.eval.save_demo

writes
    docs/EXAMPLES.md            a readable gallery: input -> what was understood -> safety -> ranked products
    docs/examples.json          the complete API responses
"""

from __future__ import annotations

import json
from pathlib import Path

from recommender.api import DEMO_EXAMPLES
from recommender.intent.schema import RecommendRequest, UserContext
from recommender.pipeline import Recommender

DOCS = Path(__file__).resolve().parents[2] / "docs"


def _ctx(c: dict) -> str:
    parts = [", ".join(v) if isinstance(v, list) else str(v) for k, v in c.items() if v]
    return " · ".join(parts) or "none given (read from the text)"


def _understood(p: dict, it: dict) -> str:
    bits = []
    if p.get("age") is not None:
        bits.append(f"age {p['age']}")
    if p.get("gender"):
        bits.append(p["gender"])
    for label, key in (("conditions", "conditions"), ("allergies", "allergies"), ("avoid", "avoid")):
        if p.get(key):
            bits.append(f"{label}: {', '.join(p[key])}")
    meds = [m["name"] + (f" {m['strength']}" if m.get("strength") else "") + (f" ({m['form']})" if m.get("form") else "")
            for m in it.get("advised_medicines", [])]
    if meds:
        bits.append("advised: " + ", ".join(meds))
    if it.get("advised_classes"):
        bits.append("advised class: " + ", ".join(it["advised_classes"]))
    if it.get("symptoms"):
        bits.append("symptoms: " + ", ".join(it["symptoms"]))
    return " · ".join(bits)


def _quote(text: str) -> str:
    text = " ".join(text.split())
    return f"“{text}”" if text else "—"


def main() -> None:
    rec = Recommender()
    DOCS.mkdir(exist_ok=True)
    runs, cards, summary = [], [], []
    for n, ex in enumerate(DEMO_EXAMPLES, 1):
        req = RecommendRequest(user_query=ex["user_query"], doctor_response=ex["doctor_response"],
                               context=UserContext(**ex["context"]))
        out = rec.recommend(req)
        runs.append({"scenario": n, "title": ex["title"], "story": ex["story"],
                     "request": req.model_dump(), "response": out})
        recs, audit = out["recommendations"], out["audit"]
        anchor = f"{n}-" + "".join(ch if ch.isalnum() else "-" for ch in ex["title"].lower()).strip("-")
        top = recs[0] if recs else None
        summary.append(f"| {n} | [{ex['title']}](#{anchor}) | "
                       f"{top['name'].replace('|', '/') if top else '—'} ({top['score']:.2f}) | "
                       f"{audit['excluded_by_safety']:,} of {audit['candidates_considered']:,} |" if top else
                       f"| {n} | [{ex['title']}](#{anchor}) | — | — |")

        transcript = "\n" in ex["user_query"]
        c = [f'<a id="{anchor}"></a>', f"### {n}. {ex['title']}", "", f"*{ex['story']}*", ""]
        if transcript:
            c += ["<details><summary><b>Consultation transcript</b> (click to expand)</summary>", "", "```text",
                  ex["user_query"].strip(), "```", "</details>", ""]
        c += ["| | |", "|---|---|"]
        if not transcript:
            c.append(f"| **User** | {_quote(ex['user_query'])} |")
            c.append(f"| **Doctor** | {_quote(ex['doctor_response'])} |")
        c.append(f"| **Context** | {_ctx(ex['context'])} |")
        c.append(f"| **Understood** | {_understood(out['patient_profile'], out['extracted_intent'])} |")
        reasons = sorted(audit["top_exclusion_reasons"].items(), key=lambda kv: -kv[1])[:2]
        why = "; ".join(f"{r} ({k:,})" for r, k in reasons)
        c.append(f"| **Safety** | {audit['candidates_considered']:,} candidates checked, "
                 f"**{audit['excluded_by_safety']:,} excluded**" + (f": {why}" if why else "") + " |")
        c.append("")
        for b in out.get("advice_not_followed", []):
            c += [f"> **Conflict flagged for review — {b['advice']}.** All {b['excluded_products']:,} matching products "
                  f"conflict with this patient ({b['reason']}); held back for the doctor to confirm.", ""]
        c += ["| # | Product | Form | Price | Score | Why |", "|--:|---|---|--:|--:|---|"]
        for i, r in enumerate(recs, 1):
            name = r["name"].replace("|", "/") + (" *(substitute)*" if r["is_substitute"] else "")
            reasons_txt = "; ".join(x for x in r["reasons"][:2] if not x.startswith("Prescription required"))
            if r["warnings"]:
                reasons_txt += " ⚠ " + r["warnings"][0]
            c.append(f"| {i} | {name} | {r['form']} | ₹{r['price']:g} | {r['score']:.2f} | "
                     f"{reasons_txt.replace('|', '/')} |")
        b = recs[0]["score_breakdown"] if recs else None
        if b:
            c += ["", f"<sub>#1 score = {b['relevance']:.2f} relevance + {b['dosage_form']:.2f} dosage form + "
                      f"{b['patient_fit']:.2f} patient fit + {b['advice_fit']:.2f} advice fit"
                      + (f" {b['penalties']:+.2f} penalties" if abs(b["penalties"]) >= 0.005 else "") + "</sub>"]
        c += ["", "---", ""]
        cards += c
        print(f"{n:2}. {ex['title']}: {len(recs)} products")

    md = ["# Demo gallery", "",
          "Every scenario below is a real run of the recommender on the Apollo catalog snapshot (317,407 products). "
          "The same scenarios are the clickable cards in the web app. Regenerate with "
          "`python -m recommender.eval.save_demo`.", "",
          "**Score** = 0.55 × relevance + 0.15 × dosage-form fit + 0.15 × patient fit + 0.15 × advice fit − penalties.",
          "", "| # | Scenario | #1 recommendation (score) | Excluded for safety |", "|--:|---|---|--:|",
          *summary, "", "---", "", *cards]
    (DOCS / "EXAMPLES.md").write_text("\n".join(md), encoding="utf-8")
    (DOCS / "examples.json").write_text(json.dumps(runs, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"saved {DOCS / 'EXAMPLES.md'} and {DOCS / 'examples.json'}")


if __name__ == "__main__":
    main()

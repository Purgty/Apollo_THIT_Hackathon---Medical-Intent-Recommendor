"""
Build a pharmacy-relevant benchmark sample from ChatDoctor (real user question + doctor answer).

    python -m recommender.eval.sample_chatdoctor [--n 300]

Keeps pairs where (a) the user writes about a common self-care topic and (b) the doctor's answer
names at least one specific drug that exists in our catalog. Those named drugs are the weak
label: a good recommender should surface at least one of them.
Output: data/eval/chatdoctor_sample.jsonl  (deterministic: fixed seed)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import zipfile

from recommender.catalog.normalize import IngredientNormalizer
from recommender.config import ROOT
from recommender.intent.rule_extractor import RuleExtractor

ZIP_GLOB = "Datasets-*.zip"
MEMBER = "Datasets/Medical Dialogue Dataset/ChatDoctor/chatdoctor_conversations.csv"
OUT = ROOT / "data" / "eval" / "chatdoctor_sample.jsonl"

TOPICS = {
    "cough_cold": r"\bcough|cold\b|sneez|runny nose|blocked nose|sore throat|congestion",
    "fever_pain": r"\bfever|headache|body ache|migraine|toothache|back pain|knee pain|joint pain",
    "gi": r"acidity|heartburn|gastritis|reflux|constipat|diarrh|loose motion|vomit|nausea|indigestion|bloat|gas\b",
    "skin": r"\bacne|pimple|rash|itch|eczema|fungal|ringworm|dry skin|pigment|dark spot",
    "hair": r"dandruff|hair ?fall|hair loss|scalp",
    "allergy": r"allerg|hives|urticaria",
    "supplements": r"vitamin|deficien|weakness|fatigue|tired|anemi|anaemi|calcium",
    "eye_mouth": r"dry eye|eye strain|mouth ulcer|canker",
}
# Doctor answers that are about procedures/serious care rather than products.
EXCLUDE = r"cancer|tumou?r|pregnan|surgery|operation|biopsy|hiv|stroke|heart attack|psychiatr|depress|suicid|ivf|sperm"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    zips = sorted(ROOT.glob(ZIP_GLOB))
    if not zips:
        raise SystemExit(f"dataset zip not found in {ROOT}")
    rules = RuleExtractor(IngredientNormalizer())
    csv.field_size_limit(10**8)
    by_topic: dict[str, list[dict]] = {t: [] for t in TOPICS}
    with zipfile.ZipFile(zips[0]) as z, z.open(MEMBER) as fh:
        for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")):
            q, d = (row.get("input") or "").strip(), (row.get("output") or "").strip()
            if not (40 <= len(q) <= 700 and 60 <= len(d) <= 1500):
                continue
            ql = q.lower()
            if re.search(EXCLUDE, ql + " " + d.lower()):
                continue
            topic = next((t for t, pat in TOPICS.items() if re.search(pat, ql)), None)
            if not topic:
                continue
            by_topic[topic].append({"user_query": q, "doctor_response": d, "topic": topic})

    rng = random.Random(a.seed)
    per_topic = a.n // len(TOPICS) + 1
    picked = []
    for topic, rows in by_topic.items():
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if kept >= per_topic:
                break
            # weak label: specific drugs named by the doctor that the catalog actually sells
            meds = rules.extract("", r["doctor_response"]).advised_medicines
            salts = sorted({m.name for m in meds if rules.norm.resolve(m.name).canonical in rules.drug_lexicon.values()
                            or m.name in {v for _, v in rules.drug_lexicon.values()}})
            if not salts:
                continue
            r["doctor_salts"] = salts
            picked.append(r)
            kept += 1
        print(f"{topic:12} pool={len(rows):6}  kept={kept}")
    rng.shuffle(picked)
    picked = picked[:a.n]
    for i, r in enumerate(picked):
        r["id"] = f"cd{i:03d}"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(picked)} cases -> {OUT}")


if __name__ == "__main__":
    main()

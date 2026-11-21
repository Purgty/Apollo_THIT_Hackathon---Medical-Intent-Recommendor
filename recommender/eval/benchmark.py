"""
Benchmarks on real conversations (no hand labels needed).

    python -m recommender.eval.benchmark chatdoctor      # recommendation benchmark (data/eval/chatdoctor_sample.jsonl)
    python -m recommender.eval.benchmark meditod         # extraction benchmark on MediTOD gold symptom annotations

chatdoctor: weak label = drugs the doctor named that the catalog sells. Metrics:
    salt_hit@k   at least one of those drugs is among our recommendations
    empty        no recommendation at all
    no_intent    extraction found nothing usable (no symptom/medicine/class/need)
  The label is noisy (doctors also mention drugs they rule out), so read failures, not just the number.

meditod: per patient utterance, compares extracted symptoms with the annotators' positive and
NEGATIVE symptoms (in-scope ones only) -> recall, and "negation errors" (we extracted a symptom
the patient explicitly denied).
"""

from __future__ import annotations

import argparse
import collections
import json
import time
import zipfile

from recommender.config import ROOT
from recommender.intent.schema import RecommendRequest

SAMPLE = ROOT / "data" / "eval" / "chatdoctor_sample.jsonl"
RESULTS = ROOT / "data" / "eval" / "chatdoctor_results.jsonl"
MEDITOD = "Datasets/Medical Dialogue Dataset/MediTOD Dataset/data/dialogs.json"

# MediTOD symptom labels -> our symptom keys (only pharmacy-relevant ones are scored)
MEDITOD_MAP = {
    "coughing": {"cough", "dry cough", "wet cough"}, "colored/excess sputum": {"wet cough", "cough"},
    "fever": {"fever"}, "headache": {"headache"}, "rhinorrhea": {"cold"}, "nasal congestion": {"cold"},
    "sneezing": {"cold", "allergy"}, "pharyngitis": {"sore throat"}, "sore throat": {"sore throat"},
    "nausea": {"nausea"}, "vomiting": {"nausea"}, "diarrhea": {"diarrhoea"}, "constipation": {"constipation"},
    "fatigue": {"fatigue"}, "rash": {"itching"}, "pruritus": {"itching"}, "myalgia": {"body ache"},
    "heartburn": {"acidity"}, "abdominal pain": {"stomach cramps"},
}


def run_chatdoctor(top_k: int, show: int) -> None:
    from recommender.pipeline import Recommender

    rows = [json.loads(line) for line in SAMPLE.open(encoding="utf-8")]
    rec = Recommender()
    norm = rec.norm
    stats = collections.defaultdict(lambda: collections.Counter())
    fails, lat = [], []
    with RESULTS.open("w", encoding="utf-8") as out:
        for r in rows:
            t0 = time.perf_counter()
            res = rec.recommend(RecommendRequest(user_query=r["user_query"], doctor_response=r["doctor_response"],
                                                 top_k=top_k))
            lat.append((time.perf_counter() - t0) * 1000)
            label = {norm.resolve(s).canonical for s in r["doctor_salts"]}
            got = {i for x in res["recommendations"] for i in x["ingredients"]}
            it = res["extracted_intent"]
            hit = bool(label & got)
            empty = not res["recommendations"]
            no_intent = not any(it.get(k) for k in ("symptoms", "advised_medicines", "advised_classes", "product_needs"))
            for key in ("all", r["topic"]):
                s = stats[key]
                s["n"] += 1
                s["hit"] += hit
                s["empty"] += empty
                s["no_intent"] += no_intent
            out.write(json.dumps({"id": r["id"], "topic": r["topic"], "hit": hit, "label": sorted(label),
                                  "recommended": [x["name"] for x in res["recommendations"]],
                                  "intent": it}, ensure_ascii=False) + "\n")
            if not hit:
                fails.append((r, sorted(label), it, [x["name"] for x in res["recommendations"]][:4]))

    print(f"\n{'topic':12} {'n':>4} {'salt_hit@'+str(top_k):>11} {'empty':>7} {'no_intent':>10}")
    for key in ["all", *sorted(k for k in stats if k != "all")]:
        s = stats[key]
        print(f"{key:12} {s['n']:4} {s['hit']/s['n']:11.0%} {s['empty']/s['n']:7.0%} {s['no_intent']/s['n']:10.0%}")
    lat.sort()
    print(f"\nlatency p50 {lat[len(lat)//2]:.0f} ms, p95 {lat[int(len(lat)*.95)]:.0f} ms | details -> {RESULTS}")
    for r, label, it, recs in fails[:show]:
        print(f"\n--- MISS {r['id']} [{r['topic']}] doctor named {label}")
        print(f"  user  : {r['user_query'][:220]}")
        print(f"  doctor: {r['doctor_response'][:260]}")
        print(f"  intent: meds={[m['name'] for m in it.get('advised_medicines', [])]} classes={it.get('advised_classes')} "
              f"symptoms={it.get('symptoms')} avoid={it.get('avoid')}")
        print(f"  recs  : {recs}")


def run_meditod() -> None:
    from recommender.catalog.normalize import IngredientNormalizer
    from recommender.intent.rule_extractor import RuleExtractor
    from recommender.intent.semantic_matcher import SemanticMatcher
    from sentence_transformers import SentenceTransformer

    from recommender.config import EMBED_MODEL
    rules = RuleExtractor(IngredientNormalizer(), SemanticMatcher(SentenceTransformer(EMBED_MODEL)))
    zips = sorted(ROOT.glob("Datasets-*.zip"))
    with zipfile.ZipFile(zips[0]) as z:
        dialogs = json.loads(z.read(MEDITOD))
    tp = fn = neg_err = neg_total = utt_n = 0
    errors = []
    for dlg in dialogs.values():
        for u in dlg["utterances"]:
            if u["speaker"] != "patient":
                continue
            pos, neg = set(), set()
            for nl in u.get("nlu", []):
                for x in nl.get("slots", {}).get("positive_symptom", []):
                    if x["value"] in MEDITOD_MAP:
                        pos.add(x["value"])
                for x in nl.get("slots", {}).get("negative_symptom", []):
                    if x["value"] in MEDITOD_MAP:
                        neg.add(x["value"])
            if not pos and not neg:
                continue
            utt_n += 1
            got = set(rules.extract(u["text"]).symptoms)
            for p in pos:
                if MEDITOD_MAP[p] & got:
                    tp += 1
                else:
                    fn += 1
                    errors.append(("missed", p, u["text"]))
            for n in neg:
                neg_total += 1
                if MEDITOD_MAP[n] & got:
                    neg_err += 1
                    errors.append(("denied but extracted", n, u["text"]))
    print(f"patient utterances with in-scope symptoms: {utt_n}")
    print(f"positive symptom recall: {tp}/{tp + fn} = {tp / max(tp + fn, 1):.0%}")
    print(f"negation errors: {neg_err}/{neg_total} denied symptoms were extracted")
    for kind, s, text in errors:
        print(f"  [{kind}] {s}: {text[:150]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["chatdoctor", "meditod"])
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--show", type=int, default=12, help="number of misses to print")
    a = ap.parse_args()
    run_chatdoctor(a.top_k, a.show) if a.which == "chatdoctor" else run_meditod()


if __name__ == "__main__":
    main()

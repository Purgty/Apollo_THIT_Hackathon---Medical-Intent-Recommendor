"""
Headline metrics on the 300 real ChatDoctor conversations (data/eval/chatdoctor_sample.jsonl).

    python -m recommender.eval.metrics

Measures what the problem statement asks for, per request:
  advice followed   the drug the doctor named is in our top 8 / top 3 (weak label; see benchmark.py)
  list size         5-10 products returned
  diversity         distinct brands; price bands covered (budget / mid-range / premium)
  explained         every product carries at least one reason
  safety work       candidates excluded per request (each with a reason)
  latency           p50 / p95 per request
  source mix        where the recommendations come from (doctor's salt, class, symptom, semantic search)
"""

from __future__ import annotations

import collections
import json
import statistics
import time

from recommender.config import ROOT
from recommender.intent.schema import RecommendRequest

SAMPLE = ROOT / "data" / "eval" / "chatdoctor_sample.jsonl"
OUT = ROOT / "data" / "eval" / "metrics.json"
SOURCE = {"med": "Doctor-named salt", "class": "Doctor-named class", "symptom": "Symptom whitelist",
          "need": "Semantic search", "system": "Semantic search", "veg-alt": "Doctor-named salt"}


def main() -> None:
    from recommender.pipeline import Recommender

    rows = [json.loads(line) for line in SAMPLE.open(encoding="utf-8")]
    rec = Recommender()
    norm = rec.norm
    m = collections.Counter()
    brands, bands, forms, excluded, lat, first_hit = [], [], [], [], [], []
    src = collections.Counter()
    for r in rows:
        t0 = time.perf_counter()
        res = rec.recommend(RecommendRequest(user_query=r["user_query"], doctor_response=r["doctor_response"], top_k=8))
        lat.append((time.perf_counter() - t0) * 1000)
        recs = res["recommendations"]
        label = {norm.resolve(s).canonical for s in r["doctor_salts"]}
        ranks = [i for i, x in enumerate(recs) if label & set(x["ingredients"])]
        m["n"] += 1
        m["hit8"] += bool(ranks)
        m["hit3"] += bool(ranks and ranks[0] < 3)
        m["hit1"] += bool(ranks and ranks[0] == 0)
        if ranks:
            first_hit.append(ranks[0] + 1)
        m["size_ok"] += 5 <= len(recs) <= 10
        m["empty"] += not recs
        m["explained"] += all(x["reasons"] for x in recs)
        m["products"] += len(recs)
        if recs:
            brands.append(len({x["name"].split()[0].lower() for x in recs}) / len(recs))
            bands.append(len({x["price_band"] for x in recs}))
            forms.append(len({x["form"] for x in recs}))
        excluded.append(res["audit"]["excluded_by_safety"])
        m["any_excluded"] += res["audit"]["excluded_by_safety"] > 0
        for x in recs:
            src[SOURCE.get(x["matched_intent"].split(":")[0], "Other")] += 1

    n = m["n"]
    lat.sort()
    out = {
        "conversations": n,
        "doctor_drug_in_top8": round(m["hit8"] / n, 3),
        "doctor_drug_in_top3": round(m["hit3"] / n, 3),
        "doctor_drug_at_rank1": round(m["hit1"] / n, 3),
        "median_rank_of_doctor_drug": statistics.median(first_hit) if first_hit else None,
        "returned_5_to_10": round(m["size_ok"] / n, 3),
        "empty_results": round(m["empty"] / n, 3),
        "every_product_explained": round(m["explained"] / n, 3),
        "distinct_brand_share": round(statistics.mean(brands), 3),
        "lists_with_2plus_price_bands": round(sum(b >= 2 for b in bands) / len(bands), 3),
        "lists_with_all_3_price_bands": round(sum(b >= 3 for b in bands) / len(bands), 3),
        "median_excluded_per_request": statistics.median(excluded),
        "requests_with_safety_exclusions": round(m["any_excluded"] / n, 3),
        "latency_ms_p50": round(lat[n // 2]), "latency_ms_p95": round(lat[int(n * 0.95)]),
        "source_mix_pct": {k: round(100 * v / sum(src.values()), 1) for k, v in src.most_common()},
        "products_recommended": m["products"],
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out.items():
        print(f"{k:34} {v}")
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()

"""
Command line:
    python -m recommender "I'm diabetic with a wet cough" --doctor "Take ambroxol, avoid sugary syrups" --age 45
"""

from __future__ import annotations

import argparse
import json

from recommender.intent.schema import RecommendRequest, UserContext
from recommender.pipeline import Recommender


def main() -> None:
    ap = argparse.ArgumentParser(description="Smart product recommender for health conversations")
    ap.add_argument("user_query")
    ap.add_argument("--doctor", default="", help="doctor / assistant response")
    ap.add_argument("--age", type=int)
    ap.add_argument("--gender", choices=["male", "female", "other"])
    ap.add_argument("--conditions", default="", help="comma-separated known conditions")
    ap.add_argument("--allergies", default="", help="comma-separated known allergies")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--json", action="store_true", help="print full JSON")
    a = ap.parse_args()

    req = RecommendRequest(user_query=a.user_query, doctor_response=a.doctor, top_k=a.top_k,
                           context=UserContext(age=a.age, gender=a.gender,
                                               known_conditions=[c for c in a.conditions.split(",") if c.strip()],
                                               allergies=[x for x in a.allergies.split(",") if x.strip()]))
    out = Recommender().recommend(req)
    if a.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return
    print("Profile:", json.dumps(out["patient_profile"]))
    print("Intent :", json.dumps(out["extracted_intent"]))
    for i, r in enumerate(out["recommendations"], 1):
        print(f"\n{i}. [{r['product_id']}] {r['name']}  (score {r['score']}, Rs {r['price']:g})")
        for x in r["reasons"]:
            print(f"     + {x}")
        for w in r["warnings"]:
            print(f"     ! {w}")
    print("\nAudit:", json.dumps(out["audit"]))


if __name__ == "__main__":
    main()

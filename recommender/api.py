"""
Web API + demo UI.

    C:\\Users\\<you>\\.venvs\\apollo\\Scripts\\python -m recommender.api      ->  http://127.0.0.1:8080

Endpoints
    GET  /                 demo UI (recommender/web/index.html)
    GET  /api/health       {"ready": bool}  (the catalog + model take ~20-40 s to load)
    GET  /api/examples     curated demo scenarios
    POST /api/recommend    RecommendRequest -> recommendations + understood profile + safety audit
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from recommender.intent.schema import RecommendRequest

WEB = Path(__file__).with_name("web")
app = FastAPI(title="Apollo Smart Product Recommender", version="2.0")
_state: dict = {"rec": None, "error": None}


def _load() -> None:
    try:
        from recommender.pipeline import Recommender
        _state["rec"] = Recommender()
    except Exception as exc:  # noqa: BLE001
        _state["error"] = f"{type(exc).__name__}: {exc}"


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_load, daemon=True).start()   # serve the page while the model loads


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"ready": _state["rec"] is not None, "error": _state["error"]}


@app.post("/api/recommend")
def recommend(req: RecommendRequest) -> dict:
    if _state["rec"] is None:
        raise HTTPException(503, _state["error"] or "Still loading the catalog and models, try again shortly.")
    return _state["rec"].recommend(req)


@app.get("/api/examples")
def examples() -> list[dict]:
    return DEMO_EXAMPLES


SHARMA_TRANSCRIPT = (
    "Doctor: Good afternoon, Mrs. Sharma. How have you been feeling since our last visit?\n"
    "Patient: Not great, doctor. My arthritis in my knees has been acting up severely for the past two weeks. "
    "The pain is constant, and I'm having trouble climbing the stairs at home. I'm a 68-year-old female, by the way.\n"
    "Doctor: I'm sorry to hear that. Have you been taking the oral ibuprofen we discussed last time?\n"
    "Patient: Yes, I tried it, but after a few days, my stomach started hurting a lot. I think it's irritating my ulcer. "
    "Plus, I read that since I'm on Ramipril for my high blood pressure, I should be careful with some painkillers.\n"
    "Doctor: That's a very good point. NSAIDs like oral ibuprofen can irritate the stomach, especially with a history of "
    "ulcers, and can also interfere with your blood pressure medication. Let's stop the oral ibuprofen immediately.\n"
    "Patient: Okay, I will stop it. Is there anything else I can take? I'm highly allergic to aspirin, so please don't "
    "prescribe anything related to that. Also, I am a strict vegetarian, so any capsules must not have gelatin.\n"
    "Doctor: Noted. Since we want to avoid oral NSAIDs due to your stomach and blood pressure, let's try a topical "
    "treatment. I'm going to recommend a diclofenac sodium topical gel. You can apply it directly to your knees up to "
    "four times a day.\n"
    "Patient: That sounds much better. Thank you, doctor. I'll get that from the pharmacy."
)

DEMO_EXAMPLES = [
    {"title": "Full consultation transcript", "story": "Paste a whole Doctor/Patient dialogue: six constraints read at once, "
     "and the diclofenac gel × aspirin-allergy conflict is flagged for the doctor to confirm.",
     "user_query": SHARMA_TRANSCRIPT, "doctor_response": "", "context": {}},
    {"title": "Hinglish: \"sugar aur BP\"", "story": "Read as diabetes + hypertension; 'avoid oral painkillers' blocks NSAID tablets "
     "but keeps the advised gel.",
     "user_query": "Meri mummy ko sugar aur BP hai, knee pain bahut hai.",
     "doctor_response": "Avoid oral painkillers because of her kidneys. Use a diclofenac gel on the knee.",
     "context": {"age": 68, "gender": "female"}},
    {"title": "Shampoo + supplement, vegetarian", "story": "Two salts in two forms: 2% ketoconazole shampoos first, then biotin; "
     "gelatin capsules removed.",
     "user_query": "Lots of dandruff and hair fall. I'm strictly vegetarian.",
     "doctor_response": "Ketoconazole 2% shampoo twice a week, plus a biotin supplement.",
     "context": {"age": 27, "gender": "female"}},
    {"title": "Diabetic: sugar-free syrup only", "story": "Exact salt (dextromethorphan) and form (syrup); every sugary syrup excluded.",
     "user_query": "Dry tickly cough for 4 days, worse at night. I'm diabetic.",
     "doctor_response": "Take a dextromethorphan cough syrup, but make sure it's sugar-free. Avoid regular syrups.",
     "context": {"age": 54, "gender": "male", "known_conditions": ["diabetes"]}},
    {"title": "Vegetarian: no fish oil", "story": "Omega-3 advised, but fish oil is animal-derived: plant omega-3 "
     "(flaxseed, algal) offered instead; fish-oil products and gelatin softgels removed.",
     "user_query": "I'm a strict vegetarian. My triglycerides are high.",
     "doctor_response": "Take omega-3 fatty acid capsules, 1000 mg once daily, along with diet changes.",
     "context": {"age": 45, "gender": "male"}},
    {"title": "Blood thinner, elderly father", "story": "'No ibuprofen or aspirin' read as avoid; warfarin is his current "
     "medicine, never recommended; paracetamol only.",
     "user_query": "My father is 75 and takes warfarin. He has a headache and body pain.",
     "doctor_response": "Paracetamol 500 mg if needed. No ibuprofen or aspirin.",
     "context": {"age": 75, "gender": "male"}},
    {"title": "Toddler fever", "story": "Age 2: tablets and adult products removed; paracetamol suspensions/syrups only.",
     "user_query": "My 2 year old has fever of 101F since last night.",
     "doctor_response": "Give paracetamol suspension 120mg/5ml as per body weight. No tablets.", "context": {"age": 2}},
    {"title": "Child diarrhoea: 3 products", "story": "ORS powder + zinc syrup + probiotic sachet, all child-appropriate.",
     "user_query": "My 5 year old has loose motions since yesterday.",
     "doctor_response": "Give ORS after every stool, zinc syrup for 14 days, and a probiotic sachet.", "context": {"age": 5}},
    {"title": "Brand refill: Asthalin inhaler", "story": "Brand -> salt (salbutamol); inhaler forms only, across price bands.",
     "user_query": "My Asthalin inhaler is finished, need a refill.",
     "doctor_response": "Continue salbutamol inhaler, 2 puffs when needed.",
     "context": {"age": 24, "gender": "female", "known_conditions": ["asthma"]}},
    {"title": "Eye infection: route-aware", "story": "Moxifloxacin eye drops only: no oral tablets of the same salt.",
     "user_query": "Red sticky eye since morning.",
     "doctor_response": "Moxifloxacin eye drops, 1 drop 3 times a day for 5 days.", "context": {"age": 35, "gender": "male"}},
    {"title": "Pregnant, heartburn", "story": "Pregnancy detected from text; antacid gels, anything with sodium bicarbonate removed.",
     "user_query": "I'm 6 months pregnant and get heartburn after meals.",
     "doctor_response": "An antacid gel or liquid after meals is fine. Avoid anything with sodium bicarbonate.",
     "context": {"age": 29, "gender": "female"}},
    {"title": "High BP, blocked nose", "story": "Amlodipine implies hypertension; saline sprays, no decongestants.",
     "user_query": "Blocked nose from a cold. I take amlodipine for BP.",
     "doctor_response": "Use a saline nasal spray and steam inhalation.",
     "context": {"age": 60, "gender": "male", "known_conditions": ["hypertension"]}},
    {"title": "Baby diaper rash", "story": "'8 month old' -> infant; zinc oxide rash creams, sunscreens with the same salt ranked down.",
     "user_query": "My 8 month old baby has red diaper rash.",
     "doctor_response": "Zinc oxide nappy cream at every change, keep the area dry.", "context": {}},
    {"title": "Exact strength not stocked", "story": "Pantoprazole 30 mg doesn't exist: 20/40 mg offered and labelled as substitutes.",
     "user_query": "Gastritis", "doctor_response": "Pantoprazole 30 mg once daily.", "context": {"age": 38}},
    {"title": "Drug not in the catalog", "story": "Nizatidine isn't sold: same-class H2 blockers offered.",
     "user_query": "Acid reflux at night", "doctor_response": "Take nizatidine 150 mg twice daily.", "context": {"age": 40}},
]


def main() -> None:
    import uvicorn
    uvicorn.run("recommender.api:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8080")))


if __name__ == "__main__":
    main()

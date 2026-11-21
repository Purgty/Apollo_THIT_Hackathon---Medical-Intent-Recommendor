<div align="center">

<br/>

# Apollo Clinical Intelligence

### Smart product recommender for health conversations

*Apollo Hospitals — THIT Solvathon*

<br/>

[![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Embeddings](https://img.shields.io/badge/MiniLM-sentence--transformers-orange?style=flat-square)](https://www.sbert.net)
[![WHO ATC](https://img.shields.io/badge/Drug%20classes-WHO%20ATC-0A8A22?style=flat-square)](https://atcddd.fhi.no/atc_ddd_index/)
[![No GPU](https://img.shields.io/badge/Runs%20on-CPU%2C%20no%20LLM%20required-2B2B2B?style=flat-square)](#getting-started)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](#license)

<br/>

![Welcome screen with demo scenarios](docs/screenshots/welcome.png)

![A full consultation transcript: six constraints read at once, one conflict flagged for review](docs/screenshots/transcript-conflict-flagged.png)
*A pasted consultation transcript: age, aspirin allergy, ulcer, blood pressure, a stopped medicine and a vegetarian diet are all applied at once, and the one piece of advice that conflicts with the patient is flagged for the doctor to confirm.*

</div>

---

## Overview

People reach Apollo 247 with a health question in three ways: they **chat with the assistant** (*"dry cough for four days, and I'm diabetic"*), they finish an **online consultation** (*"take a sugar-free dextromethorphan syrup"*), or they simply **search the site**. In every case the conversation is plain language full of context, while the catalog is 317,407 products with names like `ACECLOFENAC-100MG+PARACETAMOL-325MG`. Keyword search can't connect the two: it happily shows a diabetic hundreds of sugary syrups and doesn't know that *Dolo 650* is paracetamol.

**Apollo Clinical Intelligence** takes the user's message, the doctor's or assistant's reply and the user's context (age, gender, known conditions, allergies) and returns **5–10 products that are right for this person** — the advised salt and strength in a suitable dosage form, nothing unsafe for them, spread across price bands — each with a **score and a reason you can check**.

It is a hybrid system: **structured drug knowledge** (every catalog molecule mapped to the WHO ATC classification) for medicines, **sentence embeddings** for everyday language and non-drug products, and **patient-aware safety checks** before anything is ranked. It runs on a laptop CPU in well under a second, with no GPU and no LLM required.

---

## Architecture

![Architecture: offline catalog preparation and the five online stages](docs/architecture.png)

| Stage | What happens | Example |
|---|---|---|
| **Offline · once** | Parse the catalog's molecules column into salt + strength, normalise names (synonyms, salt stripping, fuzzy spelling), map each ingredient to **WHO ATC** (97.7% of drug products get a class), build parquet tables, a TF-IDF index and MiniLM vectors for 85K non-Rx products | `ACECLOFENAC-100MG+PARACETAMOL-325MG` → aceclofenac `M01AB16` (inside `M01A`, the NSAID class) + paracetamol `N02BE01` |
| **1 · Input** | User message, doctor's reply (or a whole Doctor/Patient transcript) and user context | |
| **2 · Understand** | Drug lexicons + MiniLM phrase matching turn text into structured intent: salts, strengths, brands, drug classes, negation, allergies, ages, everyday terms. An LLM can be plugged in but isn't needed | "Dolo 650" → paracetamol 650 mg · "stop NSAIDs" → avoid · "6mon old" → infant · "sugar and BP" → diabetes + hypertension |
| **3 · Find** | Exact salt-and-strength lookup; same ATC class for substitutes; hybrid TF-IDF + MiniLM search (reciprocal-rank fusion) for supplements, personal care, FMCG and Ayurveda; vegetarian alternatives | nizatidine (not sold) → other H2 blockers, labelled *substitute* |
| **4 · Safety** | Every candidate is checked against this patient before ranking: allergy **and its related class**, conditions, pregnancy, age, gender, diet. If composition can't be verified, the product is held back. Every exclusion carries its reason | aspirin allergy → all NSAIDs out, gels included |
| **5 · Rank** | Score, then select a diverse list (≤ 2 per brand, budget / mid-range / premium), each product with its reasons and score breakdown | see below |

**Score** = `0.55 × relevance` (exact salt + strength 1.0 … symptom-based 0.55) `+ 0.15 × dosage-form fit + 0.15 × patient fit` (sugar-free for a diabetic, child-friendly form for a child) `+ 0.15 × advice fit − penalties` (warnings, unverifiable allergy, implausible price).

When the doctor's advice itself conflicts with the patient (e.g. diclofenac gel for someone allergic to aspirin), it is **not silently swapped**: the response flags the conflict for the doctor to confirm and lists safe options meanwhile.

---

## Demo gallery

Fifteen scenarios ship as clickable cards in the web app; every one is a real run, published with inputs, safety numbers, ranked products and scores in **[docs/EXAMPLES.md](docs/EXAMPLES.md)**. Highlights:

| Scenario | Input (user · doctor · context) | What the system does | #1 pick (score) |
|---|---|---|---|
| **Diabetic, dry cough** | "Dry tickly cough, I'm diabetic" · "dextromethorphan syrup, sugar-free" · 54, male | 455 syrups not labelled sugar-free excluded | Suntuss DR Sugar Free syrup (0.94) |
| **Toddler with fever** | "My 2 year old has fever" · "paracetamol suspension 120 mg/5 ml, no tablets" | 342 adult tablets and adult-dose forms excluded | paracetamol 250 mg syrup (0.97) |
| **Vegetarian, omega-3** | "I'm a strict vegetarian, triglycerides high" · "omega-3 fatty acid capsules" | all 600 fish-oil products excluded; plant omega-3 (flaxseed, algal) offered | Neat Vegan Omega 369 (0.80) |
| **Full consultation transcript** | 68-year-old: knee arthritis, ulcer, on ramipril, aspirin allergy, vegetarian · "diclofenac gel" | 996 of 1,382 candidates excluded; diclofenac × aspirin allergy flagged for review | Pyrigesic paracetamol gel (0.68) |
| **Blood thinner, elderly father** | "He takes warfarin, headache" · "paracetamol 500 mg, no ibuprofen or aspirin" | "No X or Y" read as avoid; warfarin treated as a current medicine, never recommended | Dagmol 500 mg (0.86) |
| **Drug not in the catalog** | "Acid reflux at night" · "nizatidine 150 mg" | goes one ATC level up: other H2 blockers, labelled substitutes | Facid-AC famotidine (0.65) |

<table>
<tr>
<td width="33%"><img src="docs/screenshots/diabetic-sugar-free.png" alt="Diabetic: sugar-free syrups only"/><br/><sub><b>Diabetic</b> — sugar-free syrups only, 455 excluded</sub></td>
<td width="33%"><img src="docs/screenshots/toddler-fever.png" alt="Toddler: paediatric forms only"/><br/><sub><b>Toddler</b> — suspensions and syrups only</sub></td>
<td width="33%"><img src="docs/screenshots/vegetarian-omega3.png" alt="Vegetarian: plant omega-3 instead of fish oil"/><br/><sub><b>Vegetarian</b> — plant omega-3 instead of fish oil</sub></td>
</tr>
</table>

---

## Results

Measured on **300 real online doctor–patient conversations** (ChatDoctor) plus a regression suite of hand-written cases. Reproduce with the commands in [Evaluation](#evaluation).

| Metric | Result |
|---|---|
| Doctor's named medicine is our **#1 pick** | **87%** (top 3: 89%, top 8: 93%) |
| Requests answered with 5–10 products | **98.7%** |
| Lists spanning ≥ 2 price bands | **98%** (all three bands: 87%) |
| Products that come with a reason | **100%** |
| Safety violations across 43 test cases (allergy, age, pregnancy, diet, negation…) | **0** |
| Latency per request (laptop CPU, no LLM) | **0.65 s** median, 1.45 s p95 |

Where recommendations come from: doctor-named salt 60.6% · doctor-named class 27.4% · semantic search 9.9% · symptom-based 2.1%. The 87% / 93% figures use the drug the doctor named as a weak label: they show the advice is understood and mapped to the catalog correctly, not that the advice is clinically right — that needs pharmacist review (see [Next steps](#limitations-and-next-steps)).

---

## Previous approach: FAISS + MedLlama

The first version of this project (still on the [`main`](https://github.com/Purgty/Apollo_THIT_Hackathon---Medical-Intent-Recommendor/tree/main) branch, code in [`final_implementation/`](https://github.com/Purgty/Apollo_THIT_Hackathon---Medical-Intent-Recommendor/tree/34cd900/final_implementation)) used a local medical LLM (JSL MedLlama 3 8B via LM Studio) to extract intent as JSON, a **FAISS** vector index over one merged "semantic text" per product for retrieval (top 50), five hard filters, and a weighted re-rank (0.40 semantic similarity, 0.25 molecule match, 0.15 dosage form, 0.10 age, 0.05 OTC, 0.05 vegetarian).

| | v1 · FAISS + MedLlama | v2 · this version |
|---|---|---|
| **Understanding text** | 8B LLM via LM Studio; free-form, but slow and can invent fields | Drug lexicons + MiniLM; exact salts, strengths, brands, negation; LLM optional |
| **Finding medicines** | Vector similarity over merged product text — close in meaning ≠ same salt or strength | Exact salt + strength lookup; WHO ATC class for substitutes; route-aware (eye drops ≠ tablets) |
| **Non-drug products** | Same vector search | Hybrid TF-IDF + MiniLM search (still embeddings, fused by rank) |
| **Drug classes** | None: "avoid NSAIDs" only matches products whose text says NSAID | Every molecule mapped to WHO ATC: aceclofenac is blocked by "avoid NSAIDs" even though nobody named it |
| **Safety** | 5 filters on the LLM's output | Patient-aware checks with related-class allergies, conditions, pregnancy, age, gender, diet; unverifiable composition held back; a reason for every exclusion |
| **Explanations** | Reasons from the re-ranker | Reasons from what actually matched + a visible score breakdown; conflicting advice flagged |
| **Hardware / speed** | Needs LM Studio + an 8B model; end-to-end time dominated by the LLM, ~3 s for retrieval alone | CPU only, 0.65 s median end to end |
| **Same 68-year-old transcript** | Vegan glucosamine and a collagen drink, no mention of the diclofenac conflict | Paracetamol gel and tablets; the diclofenac × aspirin-allergy conflict flagged for review |
| **Evaluation** | Manual examples | 43-case regression suite + 300 real conversations, reproducible |

**Verdict:** semantic search alone is the right tool for "find me something like this", but a prescription-style request needs *the same salt, at the right strength, in a form this person can take*. v2 keeps embeddings where they shine (everyday language, non-drug products) and uses structured drug knowledge where exactness and safety matter.

---

## Tech stack

| Layer | Technology |
|---|---|
| **Understanding** | Drug lexicons built from the catalog + WHO ATC names; `all-MiniLM-L6-v2` phrase matching (cosine ≥ 0.72); optional OpenAI-compatible LLM |
| **Drug knowledge** | WHO ATC classification (5 levels, 5,678 substances); curated Indian / British / US / brand synonyms; RapidFuzz |
| **Search** | Parquet tables + inverted indexes; scikit-learn TF-IDF + MiniLM embeddings, reciprocal-rank fusion |
| **Backend** | FastAPI + Uvicorn; Pydantic request/response models |
| **Frontend** | Vanilla HTML/CSS/JS — Cormorant Garamond + DM Sans |
| **Evaluation** | YAML regression cases, ChatDoctor (300 real conversations), MediTOD |

---

## Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.11** | On Windows, create the venv on a short path (torch has very deep file paths) |
| **Apollo catalog** | `Sample_Catalog.csv` (317,407 products) from the hackathon — place it in the repository root (not included: large file) |
| **Hackathon Datasets zip** | Provides the WHO ATC reference table (and ChatDoctor for evaluation) — not included |

---

## Getting started

**1. Environment**
```bash
python -m venv .venv                       # Windows: py -3.11 -m venv C:\Users\<you>\.venvs\apollo
.venv/bin/pip install -r requirements.txt  # Windows: C:\Users\<you>\.venvs\apollo\Scripts\pip install -r requirements.txt
```

**2. Data** — put `Sample_Catalog.csv` in the repository root, then extract the WHO ATC table from the Datasets zip:
```bash
python -m recommender.catalog.setup_data path/to/Datasets-*.zip
```

**3. Build** (once)
```bash
python -m recommender.catalog.build          # ~30 s  — products, ingredients, ATC classes -> data/build/
python -m recommender.retrieval.embed_build  # ~7 min — MiniLM vectors for 85K non-Rx products
```

**4. Run**
```bash
python -m recommender.api                    # web app + API -> http://127.0.0.1:8080 (ready in ~20-40 s)
```
Open **http://127.0.0.1:8080**, click a demo scenario, or type your own. `?demo=N` opens scenario N directly.

**Command line**
```bash
python -m recommender "I'm 45 and diabetic, wet cough" --doctor "Take ambroxol 30 mg, avoid sugary syrups" --age 45
python -m recommender "Back sprain" --doctor "diclofenac gel" --allergies aspirin --json
```

**Optional LLM extractor** — any OpenAI-compatible server (Ollama, LM Studio, hosted). The LLM only extracts; anything it names that doesn't resolve to a real ingredient or brand is dropped, and the lexicon extractor still checks its output.
```bash
export LLM_BASE_URL=http://127.0.0.1:11434/v1   # Ollama (LM Studio: http://127.0.0.1:1234/v1)
export LLM_MODEL=qwen2.5:7b-instruct
```

---

## API reference

Interactive docs at **http://127.0.0.1:8080/docs**.

### `POST /api/recommend`

```json
{
  "user_query": "Dry tickly cough for 4 days, worse at night. I'm diabetic.",
  "doctor_response": "Take a dextromethorphan cough syrup, but make sure it's sugar-free.",
  "context": { "age": 54, "gender": "male", "known_conditions": ["diabetes"], "allergies": [] },
  "top_k": 8
}
```

**Response (abbreviated):**
```json
{
  "recommendations": [
    {
      "product_id": 122271,
      "name": "Suntuss DR Sugar Free Menthol-Lemon Flavour Syrup 100 ml",
      "score": 0.935,
      "score_breakdown": { "relevance": 0.522, "dosage_form": 0.15, "patient_fit": 0.112, "advice_fit": 0.15 },
      "price": 75.0, "price_band": "mid-range", "form": "syrup",
      "ingredients": ["dextromethorphan"], "requires_prescription": true, "is_substitute": false,
      "reasons": ["Matches advised salt: dextromethorphan 15 mg", "Preferred dosage form: syrup",
                  "Sugar-free, suitable for diabetes", "Mid-range option among matches (Rs 75)"],
      "warnings": []
    }
  ],
  "advice_not_followed": [],
  "patient_profile": { "age": 54, "gender": "male", "conditions": ["diabetes"] },
  "extracted_intent": { "symptoms": ["dry cough"], "advised_medicines": [{ "name": "dextromethorphan", "form": "syrup" }] },
  "audit": {
    "candidates_considered": 600, "excluded_by_safety": 455,
    "top_exclusion_reasons": { "Contains sugar (not labelled sugar-free); unsuitable for diabetes": 455 },
    "latency_ms": 156
  }
}
```
`advice_not_followed` lists advice that conflicts with the patient (flagged for review), with the number of products held back and the reason. A full Doctor/Patient transcript can be sent as `user_query` alone; it is split into the two sides automatically.

### `GET /api/examples` · `GET /api/health`
The demo scenarios shown in the web app · readiness probe (the catalog and model load in the background).

---

## Evaluation

```bash
python -m recommender.eval.run                    # 43 regression cases: relevance + safety checks (0 violations)
python -m recommender.eval.sample_chatdoctor      # once: sample 300 real ChatDoctor conversations from the zip
python -m recommender.eval.metrics                # headline metrics above -> data/eval/metrics.json
python -m recommender.eval.benchmark chatdoctor   # per-topic breakdown and failure listing
python -m recommender.eval.save_demo              # regenerate docs/EXAMPLES.md from the demo scenarios
```

---

## Project structure

```
├── recommender/
│   ├── catalog/            # molecule parsing, name normalisation -> WHO ATC, catalog build, data setup
│   ├── knowledge/          # drug classes (ATC prefixes), condition / age / diet safety knowledge, symptom map
│   ├── intent/             # request schema, lexicon + MiniLM extractor, optional LLM extractor, context merge
│   ├── retrieval/          # catalog index, TF-IDF + embedding search, candidate generation
│   ├── safety/gate.py      # patient-aware checks, applied before ranking
│   ├── ranking/rank.py     # scoring and diverse selection
│   ├── eval/               # regression cases, benchmarks, metrics, demo gallery generator
│   ├── web/index.html      # web app
│   ├── pipeline.py         # end-to-end recommend()
│   └── api.py              # FastAPI app + demo scenarios
├── docs/
│   ├── architecture.png
│   ├── EXAMPLES.md         # demo gallery (generated)
│   ├── examples.json       # full responses for every demo scenario
│   ├── Smart_Product_Recommender.pptx
│   └── screenshots/
├── requirements.txt
└── README.md
```

---

## Limitations and next steps

- **Pharmacist review** — the safety knowledge is written from drug labels and guidelines and needs a clinical sign-off before real use.
- **Drug–drug interactions** — current medicines are read but not yet cross-checked; DDInter is the planned source.
- **Availability** — the catalog snapshot has no stock, pincode or delivery data; once available, they become ranking signals.
- **Catalog gaps** — many herbal and FMCG products list no composition, so they are held back or flagged for allergic patients.
- **Feedback loop** — every case a pharmacist flags should become a rule and a regression test.

---

## Compliance notes

- **Safety is deterministic** — exclusions are made by code with a stated reason, never overridden by a similarity score.
- **Explainable** — every product carries the reasons and score breakdown that produced it; every exclusion is counted with its reason.
- **Advice conflicts are surfaced, not hidden** — the system doesn't silently replace what a doctor advised.
- **Not a prescriber** — recommendations support a pharmacist or doctor; prescription-only products are marked as such.
- **PII** — in production, de-identify patient names and identifiers before they reach this pipeline.

---

## Presentation

[`docs/Smart_Product_Recommender.pptx`](docs/Smart_Product_Recommender.pptx) — the project deck: approach, WHO ATC knowledge layer, worked example, examples, results and next steps.

---

## License

MIT License

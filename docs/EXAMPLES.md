# Demo gallery

Every scenario below is a real run of the recommender on the Apollo catalog snapshot (317,407 products). The same scenarios are the clickable cards in the web app. Regenerate with `python -m recommender.eval.save_demo`.

**Score** = 0.55 × relevance + 0.15 × dosage-form fit + 0.15 × patient fit + 0.15 × advice fit − penalties.

| # | Scenario | #1 recommendation (score) | Excluded for safety |
|--:|---|---|--:|
| 1 | [Full consultation transcript](#1-full-consultation-transcript) | Pyrigesic  Gel 30gm (0.68) | 996 of 1,382 |
| 2 | [Hinglish: "sugar aur BP"](#2-hinglish---sugar-aur-bp) | Voltaren Emulgel, 15 gm (0.90) | 2 of 600 |
| 3 | [Shampoo + supplement, vegetarian](#3-shampoo---supplement--vegetarian) | Ketoclean 2% Shampoo (0.93) | 208 of 1,312 |
| 4 | [Diabetic: sugar-free syrup only](#4-diabetic--sugar-free-syrup-only) | Suntuss DR Sugar Free Menthol-Lemon Flavour Syrup 100 ml (0.94) | 455 of 600 |
| 5 | [Vegetarian: no fish oil](#5-vegetarian--no-fish-oil) | Neat Vegan Omega 369 Soft Veg Capsules,10 Count (0.80) | 612 of 620 |
| 6 | [Blood thinner, elderly father](#6-blood-thinner--elderly-father) | Dagmol 500mg Tablet (0.86) | 14 of 600 |
| 7 | [Toddler fever](#7-toddler-fever) | Winopar 250 mg Syrup 60 ml (0.97) | 342 of 600 |
| 8 | [Child diarrhoea: 3 products](#8-child-diarrhoea--3-products) | Zifra Syrup 60 ml (0.86) | 9 of 640 |
| 9 | [Brand refill: Asthalin inhaler](#9-brand-refill--asthalin-inhaler) | Salbair Transpules 2.5 ml (0.90) | 4 of 270 |
| 10 | [Eye infection: route-aware](#10-eye-infection--route-aware) | AP H 0.5% Eye Drop (0.90) | 0 of 600 |
| 11 | [Pregnant, heartburn](#11-pregnant--heartburn) | Gasoquick Gel Sachet 10ml (0.65) | 1 of 167 |
| 12 | [High BP, blocked nose](#12-high-bp--blocked-nose) | Otrivin Saline Nasal Spray 10 ml (0.70) | 135 of 1,116 |
| 13 | [Baby diaper rash](#13-baby-diaper-rash) | Sofirash Cream 30 gm (0.94) | 191 of 274 |
| 14 | [Exact strength not stocked](#14-exact-strength-not-stocked) | Syndropan-40 Tablet 10's (0.73) | 0 of 600 |
| 15 | [Drug not in the catalog](#15-drug-not-in-the-catalog) | Facid-AC Tablet (0.65) | 0 of 322 |

---

<a id="1-full-consultation-transcript"></a>
### 1. Full consultation transcript

*Paste a whole Doctor/Patient dialogue: six constraints read at once, and the diclofenac gel × aspirin-allergy conflict is flagged for the doctor to confirm.*

<details><summary><b>Consultation transcript</b> (click to expand)</summary>

```text
Doctor: Good afternoon, Mrs. Sharma. How have you been feeling since our last visit?
Patient: Not great, doctor. My arthritis in my knees has been acting up severely for the past two weeks. The pain is constant, and I'm having trouble climbing the stairs at home. I'm a 68-year-old female, by the way.
Doctor: I'm sorry to hear that. Have you been taking the oral ibuprofen we discussed last time?
Patient: Yes, I tried it, but after a few days, my stomach started hurting a lot. I think it's irritating my ulcer. Plus, I read that since I'm on Ramipril for my high blood pressure, I should be careful with some painkillers.
Doctor: That's a very good point. NSAIDs like oral ibuprofen can irritate the stomach, especially with a history of ulcers, and can also interfere with your blood pressure medication. Let's stop the oral ibuprofen immediately.
Patient: Okay, I will stop it. Is there anything else I can take? I'm highly allergic to aspirin, so please don't prescribe anything related to that. Also, I am a strict vegetarian, so any capsules must not have gelatin.
Doctor: Noted. Since we want to avoid oral NSAIDs due to your stomach and blood pressure, let's try a topical treatment. I'm going to recommend a diclofenac sodium topical gel. You can apply it directly to your knees up to four times a day.
Patient: That sounds much better. Thank you, doctor. I'll get that from the pharmacy.
```
</details>

| | |
|---|---|
| **Context** | none given (read from the text) |
| **Understood** | age 68 · female · conditions: peptic ulcer, hypertension, vegetarian · allergies: acetylsalicylic acid · avoid: gelatin, ibuprofen, systemic nsaid · advised: diclofenac (gel) · symptoms: joint pain |
| **Safety** | 1,382 candidates checked, **996 excluded**: Allergy: acetylsalicylic acid (670); Advised to avoid: systemic nsaid (480) |

> **Conflict flagged for review — diclofenac.** All 600 matching products conflict with this patient (Allergy: acetylsalicylic acid); held back for the doctor to confirm.

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Pyrigesic  Gel 30gm | gel | ₹103 | 0.68 | Commonly used for joint pain: paracetamol (paracetamol); Preferred dosage form: gel |
| 2 | Dagmol 500mg Tablet | tablet | ₹2.9 | 0.56 | Commonly used for joint pain: paracetamol (paracetamol); Budget option among matches (Rs 2.9) |
| 3 | Glenpar 650 mg Tablet 10's | tablet | ₹19.4 | 0.56 | Commonly used for joint pain: paracetamol (paracetamol); Mid-range option among matches (Rs 19.4) |
| 4 | Animol 500mg Tablet | tablet | ₹4.7 | 0.56 | Commonly used for joint pain: paracetamol (paracetamol); Budget option among matches (Rs 4.7) |
| 5 | Auspara 650 Tablet 10's | tablet | ₹19.5 | 0.56 | Commonly used for joint pain: paracetamol (paracetamol); Mid-range option among matches (Rs 19.5) |
| 6 | Qualipar 650Mg Tablet 15's | tablet | ₹30.5 | 0.56 | Commonly used for joint pain: paracetamol (paracetamol); Premium option among matches (Rs 30.5) |
| 7 | Synamol P 125mg Tablet | tablet | ₹4.9 | 0.56 | Commonly used for joint pain: paracetamol (paracetamol); Budget option among matches (Rs 4.9) |
| 8 | Paracetamol 500 Tablet (Kaithy) 10's | tablet | ₹20 | 0.56 | Commonly used for joint pain: paracetamol (paracetamol); Mid-range option among matches (Rs 20) |

<sub>#1 score = 0.30 relevance + 0.15 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

<a id="2-hinglish---sugar-aur-bp"></a>
### 2. Hinglish: "sugar aur BP"

*Read as diabetes + hypertension; 'avoid oral painkillers' blocks NSAID tablets but keeps the advised gel.*

| | |
|---|---|
| **User** | “Meri mummy ko sugar aur BP hai, knee pain bahut hai.” |
| **Doctor** | “Avoid oral painkillers because of her kidneys. Use a diclofenac gel on the knee.” |
| **Context** | 68 · female |
| **Understood** | age 68 · female · conditions: diabetes, hypertension · advised: diclofenac (gel) · symptoms: joint pain |
| **Safety** | 600 candidates checked, **2 excluded**: Contains sugar (not labelled sugar-free); unsuitable for diabetes (2) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Voltaren Emulgel, 15 gm | gel | ₹50 | 0.90 | Matches advised salt: diclofenac 1 %; Preferred dosage form: gel |
| 2 | Diclofam Gel 30 gm | gel | ₹60 | 0.90 | Matches advised salt: diclofenac 1 %w/w; Preferred dosage form: gel |
| 3 | Tura Gel 30 gm | gel | ₹129 | 0.90 | Matches advised salt: diclofenac 1 %w/w; Preferred dosage form: gel |
| 4 | Valfen Gel 30 gm | gel | ₹53.17 | 0.90 | Matches advised salt: diclofenac 1 %w/w; Preferred dosage form: gel |
| 5 | Accunac-Dg Gel 30Gm | gel | ₹64.5 | 0.90 | Matches advised salt: diclofenac; Preferred dosage form: gel |
| 6 | Voveran Max Gel  30 gm | gel | ₹167.5 | 0.90 | Matches advised salt: diclofenac 2.3 %w/w; Preferred dosage form: gel |
| 7 | Alock Gel 30 gm | gel | ₹69 | 0.90 | Matches advised salt: diclofenac; Preferred dosage form: gel |
| 8 | Daze Power Nano Gel 30 gm | gel | ₹168 | 0.90 | Matches advised salt: diclofenac 4 %w/w; Preferred dosage form: gel |

<sub>#1 score = 0.52 relevance + 0.15 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

<a id="3-shampoo---supplement--vegetarian"></a>
### 3. Shampoo + supplement, vegetarian

*Two salts in two forms: 2% ketoconazole shampoos first, then biotin; gelatin capsules removed.*

| | |
|---|---|
| **User** | “Lots of dandruff and hair fall. I'm strictly vegetarian.” |
| **Doctor** | “Ketoconazole 2% shampoo twice a week, plus a biotin supplement.” |
| **Context** | 27 · female |
| **Understood** | age 27 · female · conditions: vegetarian · advised: ketoconazole 2 % (shampoo), biotin · symptoms: hair fall, dandruff |
| **Safety** | 1,312 candidates checked, **208 excluded**: Capsule shell may contain gelatin (not labelled vegetarian) (179); Contains animal-derived ingredient (51) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Ketoclean 2% Shampoo | shampoo | ₹67.96 | 0.93 | Matches advised salt and strength: ketoconazole 2 %w/v; Preferred dosage form: shampoo |
| 2 | Jacanzole Shampoo | shampoo | ₹120 | 0.93 | Matches advised salt and strength: ketoconazole 2 %w/v; Preferred dosage form: shampoo |
| 3 | Nizoket 60Ml Shampoo | shampoo | ₹160 | 0.93 | Matches advised salt and strength: ketoconazole 2 %w/w; Preferred dosage form: shampoo |
| 4 | Biotin Forte Tablet 10's | tablet | ₹14.9 | 0.84 | Matches advised salt: biotin 10 mg; Budget option among matches (Rs 14.9) |
| 5 | Bitmin-7 Tablet 10's | tablet | ₹133.5 | 0.84 | Matches advised salt: biotin 10000 mcg; Mid-range option among matches (Rs 133.5) |
| 6 | CO Bio R 20 Tablet 10's | tablet | ₹270 | 0.84 | Matches advised salt: biotin 20 mg; Premium option among matches (Rs 270) |
| 7 | Novegrow Anti Hair Fall Shampoo 100 ml | shampoo | ₹351 | 0.70 | Matches need: shampoo; Preferred dosage form: shampoo |
| 8 | VLCC Hair Fall ControlÂ Shampoo, 350 ml (Buy 1 Get 1 Free) | shampoo | ₹298 | 0.70 | Matches need: shampoo; Preferred dosage form: shampoo |

<sub>#1 score = 0.55 relevance + 0.15 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

<a id="4-diabetic--sugar-free-syrup-only"></a>
### 4. Diabetic: sugar-free syrup only

*Exact salt (dextromethorphan) and form (syrup); every sugary syrup excluded.*

| | |
|---|---|
| **User** | “Dry tickly cough for 4 days, worse at night. I'm diabetic.” |
| **Doctor** | “Take a dextromethorphan cough syrup, but make sure it's sugar-free. Avoid regular syrups.” |
| **Context** | 54 · male · diabetes |
| **Understood** | age 54 · male · conditions: diabetes · advised: dextromethorphan (syrup) · symptoms: dry cough |
| **Safety** | 600 candidates checked, **455 excluded**: Contains sugar (not labelled sugar-free); unsuitable for diabetes (455); Paediatric product; patient is not a child (25) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Suntuss DR Sugar Free Menthol-Lemon Flavour Syrup 100 ml | syrup | ₹75 | 0.94 | Matches advised salt: dextromethorphan 15 mg; Preferred dosage form: syrup |
| 2 | Delkodin DC Sugar Free Syrup 100 ml | syrup | ₹135 | 0.94 | Matches advised salt: dextromethorphan 15 mg; Preferred dosage form: syrup |
| 3 | Alex Sugar Free Cough Lozenges 10's | lozenge | ₹124 | 0.81 | Matches advised salt: dextromethorphan 5 mg; Sugar-free, suitable for diabetes |
| 4 | Dezex 5mg Tablet | tablet | ₹29 | 0.78 | Matches advised salt: dextromethorphan 5 mg; Budget option among matches (Rs 29) |
| 5 | Lastuss CT Tablet 10's | tablet | ₹34 | 0.78 | Matches advised salt: dextromethorphan 10 mg; Budget option among matches (Rs 34) |
| 6 | Ascoril D 5mg Ginger-Lemon Cough Lozenges 10's | lozenge | ₹71.5 | 0.78 | Matches advised salt: dextromethorphan 5 mg; Mid-range option among matches (Rs 71.5) |
| 7 | Softdmr Lozenges 10's | lozenge | ₹112.5 | 0.78 | Matches advised salt: dextromethorphan 5 mg; Premium option among matches (Rs 112.5) |
| 8 | DX-20 Tablet 10's | tablet | ₹37.4 | 0.78 | Matches advised salt: dextromethorphan 20 mg; Budget option among matches (Rs 37.4) |

<sub>#1 score = 0.52 relevance + 0.15 dosage form + 0.11 patient fit + 0.15 advice fit</sub>

---

<a id="5-vegetarian--no-fish-oil"></a>
### 5. Vegetarian: no fish oil

*Omega-3 advised, but fish oil is animal-derived: plant omega-3 (flaxseed, algal) offered instead; fish-oil products and gelatin softgels removed.*

| | |
|---|---|
| **User** | “I'm a strict vegetarian. My triglycerides are high.” |
| **Doctor** | “Take omega-3 fatty acid capsules, 1000 mg once daily, along with diet changes.” |
| **Context** | 45 · male |
| **Understood** | age 45 · male · conditions: vegetarian · advised: omega-3-triglycerides incl. other esters and acids (capsule) |
| **Safety** | 620 candidates checked, **612 excluded**: Contains animal-derived ingredient (600); Capsule shell may contain gelatin (not labelled vegetarian) (359) |

> **Conflict flagged for review — omega-3-triglycerides incl. other esters and acids.** All 600 matching products conflict with this patient (Contains animal-derived ingredient); held back for the doctor to confirm.

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Neat Vegan Omega 369 Soft Veg Capsules,10 Count *(substitute)* | capsule | ₹20.5 | 0.80 | Plant-based omega-3 (flaxseed / ALA / algal): vegetarian alternative to fish oil; Preferred dosage form: capsule |
| 2 | Oziva Plant Based 1000 mg Omega 369, 60 Capsules *(substitute)* | capsule | ₹467.5 | 0.80 | Plant-based omega-3 (flaxseed / ALA / algal): vegetarian alternative to fish oil; Preferred dosage form: capsule |
| 3 | Vlado's Himalayan Organics Vegan Omega 3, 90 Capsules *(substitute)* | capsule | ₹1170.5 | 0.80 | Plant-based omega-3 (flaxseed / ALA / algal): vegetarian alternative to fish oil; Preferred dosage form: capsule |
| 4 | Apollo Life Flaxseed Oil Omega 3-6-9 1000 mg, 30 Capsules *(substitute)* | capsule | ₹310.5 | 0.80 | Plant-based omega-3 (flaxseed / ALA / algal): vegetarian alternative to fish oil; Preferred dosage form: capsule |
| 5 | Revital Omega 3 Vegetarian 1000Mg Flaxseed Oil Capsule, 60 Count *(substitute)* | capsule | ₹785 | 0.80 | Plant-based omega-3 (flaxseed / ALA / algal): vegetarian alternative to fish oil; Preferred dosage form: capsule |
| 6 | RawRX Vegan Omega-3 / Best DHA + EPA + ALA Oil-based Formula / For Hair Growth, Heart & Joint Health, 60 Capsules *(substitute)* | capsule | ₹1190 | 0.80 | Plant-based omega-3 (flaxseed / ALA / algal): vegetarian alternative to fish oil; Preferred dosage form: capsule |

<sub>#1 score = 0.39 relevance + 0.15 dosage form + 0.11 patient fit + 0.15 advice fit</sub>

---

<a id="6-blood-thinner--elderly-father"></a>
### 6. Blood thinner, elderly father

*'No ibuprofen or aspirin' read as avoid; warfarin is his current medicine, never recommended; paracetamol only.*

| | |
|---|---|
| **User** | “My father is 75 and takes warfarin. He has a headache and body pain.” |
| **Doctor** | “Paracetamol 500 mg if needed. No ibuprofen or aspirin.” |
| **Context** | 75 · male |
| **Understood** | age 75 · male · conditions: bleeding risk · avoid: acetylsalicylic acid, ibuprofen · advised: paracetamol 500 mg · symptoms: body ache, headache |
| **Safety** | 600 candidates checked, **14 excluded**: Paediatric product; patient is not a child (13); Women's product (1) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Dagmol 500mg Tablet | tablet | ₹2.9 | 0.86 | Matches advised salt and strength: paracetamol 500 mg; Budget option among matches (Rs 2.9) |
| 2 | Crocin 500 mg Tablet 15's | tablet | ₹18.45 | 0.86 | Matches advised salt and strength: paracetamol 500 mg; Mid-range option among matches (Rs 18.45) |
| 3 | Pars-500 Tablet 10's | tablet | ₹23 | 0.86 | Matches advised salt and strength: paracetamol 500 mg; Premium option among matches (Rs 23) |
| 4 | Cipmol Tablet 10's | tablet | ₹306.8 | 0.74 | Same salt (paracetamol) at 600 mg; advised 500 mg; Premium option among matches (Rs 306.8) |
| 5 | Pararut 650mg Tablet | tablet | ₹10 | 0.73 | Same salt (paracetamol) at 650 mg; advised 500 mg; Budget option among matches (Rs 10) |
| 6 | Cmol-650 Tablet 10's | tablet | ₹18 | 0.73 | Same salt (paracetamol) at 650 mg; advised 500 mg; Mid-range option among matches (Rs 18) |
| 7 | Tyledol 650mg Tablet | tablet | ₹11 | 0.73 | Same salt (paracetamol) at 650 mg; advised 500 mg; Budget option among matches (Rs 11) |
| 8 | ACTMIN 650MG TABLET | tablet | ₹21.5 | 0.73 | Same salt (paracetamol) at 650 mg; advised 500 mg; Premium option among matches (Rs 21.5) |

<sub>#1 score = 0.55 relevance + 0.09 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

<a id="7-toddler-fever"></a>
### 7. Toddler fever

*Age 2: tablets and adult products removed; paracetamol suspensions/syrups only.*

| | |
|---|---|
| **User** | “My 2 year old has fever of 101F since last night.” |
| **Doctor** | “Give paracetamol suspension 120mg/5ml as per body weight. No tablets.” |
| **Context** | 2 |
| **Understood** | age 2 · advised: paracetamol (suspension) · symptoms: fever |
| **Safety** | 600 candidates checked, **342 excluded**: Adult-dose or unknown oral form; a paediatric formulation is needed for a child (342) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Winopar 250 mg Syrup 60 ml | syrup | ₹13 | 0.97 | Matches advised salt: paracetamol 250 mg/5ml; Preferred dosage form: syrup |
| 2 | Pyrigesic-120 Oral Suspension 60 ml | suspension | ₹38 | 0.97 | Matches advised salt: paracetamol 120 mg; Preferred dosage form: suspension |
| 3 | Dolodart DS Suspension 60 ml | suspension | ₹42.5 | 0.97 | Matches advised salt: paracetamol 250 mg; Preferred dosage form: suspension |
| 4 | Lupipara 125 mg Syrup 60 ml | syrup | ₹14.99 | 0.97 | Matches advised salt: paracetamol 125 mg; Preferred dosage form: syrup |
| 5 | Dolopar 120 Oral Suspension 60 ml | suspension | ₹38 | 0.97 | Matches advised salt: paracetamol 120 mg; Preferred dosage form: suspension |
| 6 | PA-250 Suspension 60 ml | suspension | ₹42.5 | 0.97 | Matches advised salt: paracetamol 250 mg; Preferred dosage form: suspension |
| 7 | Parasyp 125 Oral Suspension 60 ml | suspension | ₹19.5 | 0.97 | Matches advised salt: paracetamol 125 mg; Preferred dosage form: suspension |
| 8 | Dolodart 120 Suspension 60 ml | suspension | ₹38 | 0.97 | Matches advised salt: paracetamol 120 mg; Preferred dosage form: suspension |

<sub>#1 score = 0.52 relevance + 0.15 dosage form + 0.15 patient fit + 0.15 advice fit</sub>

---

<a id="8-child-diarrhoea--3-products"></a>
### 8. Child diarrhoea: 3 products

*ORS powder + zinc syrup + probiotic sachet, all child-appropriate.*

| | |
|---|---|
| **User** | “My 5 year old has loose motions since yesterday.” |
| **Doctor** | “Give ORS after every stool, zinc syrup for 14 days, and a probiotic sachet.” |
| **Context** | 5 |
| **Understood** | age 5 · advised class: ors, zinc supplement, probiotic · symptoms: diarrhoea |
| **Safety** | 640 candidates checked, **9 excluded**: Phenylephrine is not advised under 6 years (5); Adult product; patient is a child (2) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Zifra Syrup 60 ml | syrup | ₹6.55 | 0.86 | In advised class: zinc supplement (zinc sulfate); Preferred dosage form: syrup |
| 2 | Ozolab Sachets 1.8gm | powder | ₹5.5 | 0.86 | In advised class: probiotic (lactic acid producing organisms); Preferred dosage form: powder |
| 3 | Z & D DS 10 Suspension 15 ml | suspension | ₹120.5 | 0.86 | In advised class: zinc supplement (zinc sulfate); Preferred dosage form: suspension |
| 4 | Biozora Orange & Vanilla Gluten Free Powder 0.84 gm | powder | ₹33.5 | 0.86 | In advised class: probiotic (saccharomyces boulardii); Preferred dosage form: powder |
| 5 | Medizinc Syrup 200 ml | syrup | ₹190 | 0.86 | In advised class: zinc supplement (zinc sulfate); Preferred dosage form: syrup |
| 6 | ProGG RF Sachet 0.5 gm | powder | ₹46.5 | 0.86 | In advised class: probiotic (lactobacillus rhamnosus); Preferred dosage form: powder |
| 7 | Prolyte ORS Refreshing Orange Flavour Powder 4.2 gm | powder | ₹4 | 0.78 | Matches need: ors; Preferred dosage form: powder |
| 8 | Ors Orange Powder Sachet 21.8 gm | powder | ₹25 | 0.78 | Matches need: ors; Preferred dosage form: powder |

<sub>#1 score = 0.41 relevance + 0.15 dosage form + 0.15 patient fit + 0.15 advice fit</sub>

---

<a id="9-brand-refill--asthalin-inhaler"></a>
### 9. Brand refill: Asthalin inhaler

*Brand -> salt (salbutamol); inhaler forms only, across price bands.*

| | |
|---|---|
| **User** | “My Asthalin inhaler is finished, need a refill.” |
| **Doctor** | “Continue salbutamol inhaler, 2 puffs when needed.” |
| **Context** | 24 · female · asthma |
| **Understood** | age 24 · female · conditions: asthma · advised: salbutamol (inhaler) |
| **Safety** | 270 candidates checked, **4 excluded**: Paediatric product; patient is not a child (4) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Salbair Transpules 2.5 ml | inhaler | ₹12 | 0.90 | Matches advised salt: salbutamol 2.5 mg; Preferred dosage form: inhaler |
| 2 | Leoresp 1.25 mg/2.5 ml Mistpules 5's | inhaler | ₹40 | 0.90 | Matches advised salt: salbutamol 1.25 mg; Preferred dosage form: inhaler |
| 3 | Ascoair Inhaler 200 MDI | inhaler | ₹142 | 0.90 | Matches advised salt: salbutamol 100 mcg; Preferred dosage form: inhaler |
| 4 | Axamol 2.5mg Respules 2.5ml | inhaler | ₹22 | 0.90 | Matches advised salt: salbutamol 2.5 mg; Preferred dosage form: inhaler |
| 5 | Asthalin Respules 5 x 2.5 ml | inhaler | ₹40 | 0.90 | Matches advised salt: salbutamol 2.5 mg; Preferred dosage form: inhaler |
| 6 | Asthalin 100 mcg Inhaler 200 Mdi | inhaler | ₹168.5 | 0.90 | Matches advised salt: salbutamol 100 mcg; Preferred dosage form: inhaler |
| 7 | Axodil 0.63 mg Respules 5x2.5 ml | inhaler | ₹57 | 0.90 | Matches advised salt: salbutamol 0.63 mg; Preferred dosage form: inhaler |
| 8 | Ibires Nexhaler 200 mdi | inhaler | ₹202 | 0.90 | Matches advised salt: salbutamol 50 mcg; Preferred dosage form: inhaler |

<sub>#1 score = 0.52 relevance + 0.15 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

<a id="10-eye-infection--route-aware"></a>
### 10. Eye infection: route-aware

*Moxifloxacin eye drops only: no oral tablets of the same salt.*

| | |
|---|---|
| **User** | “Red sticky eye since morning.” |
| **Doctor** | “Moxifloxacin eye drops, 1 drop 3 times a day for 5 days.” |
| **Context** | 35 · male |
| **Understood** | age 35 · male · advised: moxifloxacin (drops) |
| **Safety** | 600 candidates checked, **0 excluded** |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | AP H 0.5% Eye Drop | drops | ₹13.48 | 0.90 | Matches advised salt: moxifloxacin 0.5 %w/v; Preferred dosage form: drops |
| 2 | Moxiase 0.25% Eye Drop | drops | ₹93 | 0.90 | Matches advised salt: moxifloxacin 0.5 %w/v; Preferred dosage form: drops |
| 3 | Mighty Mox 0.5mg Eye Drops 5ml | drops | ₹135.5 | 0.90 | Matches advised salt: moxifloxacin 0.5 mg; Preferred dosage form: drops |
| 4 | Zoxicin Eye/Ear Drops | drops | ₹15 | 0.90 | Matches advised salt: moxifloxacin 0.5 %w/v; Preferred dosage form: drops |
| 5 | Metox Eye Drop | drops | ₹95 | 0.90 | Matches advised salt: moxifloxacin 0.5 %; Preferred dosage form: drops |
| 6 | Moxpearl 0.5% Eye Drops 5 ml | drops | ₹135.5 | 0.90 | Matches advised salt: moxifloxacin 0.5 %w/v; Preferred dosage form: drops |
| 7 | Bmox Eye Drop | drops | ₹36 | 0.90 | Matches advised salt: moxifloxacin 5 mg/5ml; Preferred dosage form: drops |
| 8 | Moxitech Eye Drops 5 ml | drops | ₹95 | 0.90 | Matches advised salt: moxifloxacin 5 mg; Preferred dosage form: drops |

<sub>#1 score = 0.52 relevance + 0.15 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

<a id="11-pregnant--heartburn"></a>
### 11. Pregnant, heartburn

*Pregnancy detected from text; antacid gels, anything with sodium bicarbonate removed.*

| | |
|---|---|
| **User** | “I'm 6 months pregnant and get heartburn after meals.” |
| **Doctor** | “An antacid gel or liquid after meals is fine. Avoid anything with sodium bicarbonate.” |
| **Context** | 29 · female |
| **Understood** | age 29 · female · conditions: acid reflux, pregnancy · avoid: sodium bicarbonate · advised class: antacid · symptoms: acidity |
| **Safety** | 167 candidates checked, **1 excluded**: Advised to avoid: sodium bicarbonate (1) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Gasoquick Gel Sachet 10ml | gel | ₹12 | 0.65 | In advised class: antacid (aluminium hydroxide, magnesium hydroxide); also contains silicones, sorbitol; Preferred dosage form: gel |
| 2 | Savocid Oral Gel | gel | ₹78 | 0.65 | In advised class: antacid (aluminium hydroxide, magnesium hydroxide); also contains silicones, sorbitol; Preferred dosage form: gel |
| 3 | Bloat Oral Gel | gel | ₹135 | 0.65 | In advised class: antacid (aluminium hydroxide, magnesium hydroxide); also contains silicones; Preferred dosage form: gel |
| 4 | Gasoquick 3S Sugar Free Mint Flavour Gel Sachet 10 ml | gel | ₹19 | 0.65 | In advised class: antacid (aluminium hydroxide, magnesium hydroxide); also contains silicones, sorbitol; Preferred dosage form: gel |
| 5 | Zybol Oral Gel | gel | ₹78 | 0.65 | In advised class: antacid (magaldrate); also contains silicones; Preferred dosage form: gel |
| 6 | Wellam-MPS Sugar Free Mint Flavour Gel 200 ml | gel | ₹145 | 0.65 | In advised class: antacid (aluminium hydroxide, magnesium hydroxide); also contains smethicone; Preferred dosage form: gel |
| 7 | Magapol Gel | gel | ₹29 | 0.65 | In advised class: antacid (magaldrate); also contains silicones; Preferred dosage form: gel |
| 8 | Shicid Gel Mint Sugar Free | gel | ₹80 | 0.65 | In advised class: antacid (aluminium hydroxide); also contains magnesium, silicones; Preferred dosage form: gel |

<sub>#1 score = 0.28 relevance + 0.15 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

<a id="12-high-bp--blocked-nose"></a>
### 12. High BP, blocked nose

*Amlodipine implies hypertension; saline sprays, no decongestants.*

| | |
|---|---|
| **User** | “Blocked nose from a cold. I take amlodipine for BP.” |
| **Doctor** | “Use a saline nasal spray and steam inhalation.” |
| **Context** | 60 · male · hypertension |
| **Understood** | age 60 · male · conditions: hypertension · symptoms: cold |
| **Safety** | 1,116 candidates checked, **135 excluded**: Paediatric product; patient is not a child (129); Oral decongestants (e.g. phenylephrine) can raise blood pressure (6) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Otrivin Saline Nasal Spray 10 ml | spray | ₹80 | 0.70 | Matches need: saline nasal spray; Preferred dosage form: spray |
| 2 | Otrinoz Saline Nasal Spray 10 ml | spray | ₹47.1 | 0.70 | Matches need: saline nasal spray; Preferred dosage form: spray |
| 3 | Naselin Saline Nasal Spray, 20 ml | spray | ₹47 | 0.69 | Matches need: saline nasal spray; Preferred dosage form: spray |
| 4 | Sozel Saline Nasal Spray 20 ml | spray | ₹79 | 0.69 | Matches need: saline nasal spray; Preferred dosage form: spray |
| 5 | Florinse Isotonic Nasal Spray, 100 ml | spray | ₹350 | 0.68 | Matches need: saline nasal spray; Preferred dosage form: spray |
| 6 | Nostriheal Adult Nasal Spray, 10 ml | spray | ₹90 | 0.68 | Matches need: saline nasal spray; Preferred dosage form: spray |
| 7 | Diaclear Saline Nasal Spray/Drops 20 ml | spray | ₹53 | 0.68 | Matches need: saline nasal spray; Preferred dosage form: spray |
| 8 | Noxguard Advanced Nasal Spray 25 ml | spray | ₹699 | 0.67 | Matches need: saline nasal spray; Preferred dosage form: spray |

<sub>#1 score = 0.33 relevance + 0.15 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

<a id="13-baby-diaper-rash"></a>
### 13. Baby diaper rash

*'8 month old' -> infant; zinc oxide rash creams, sunscreens with the same salt ranked down.*

| | |
|---|---|
| **User** | “My 8 month old baby has red diaper rash.” |
| **Doctor** | “Zinc oxide nappy cream at every change, keep the area dry.” |
| **Context** | none given (read from the text) |
| **Understood** | age 0 · advised: zinc oxide (cream) · symptoms: itching |
| **Safety** | 274 candidates checked, **191 excluded**: Adult-dose or unknown oral form; a paediatric formulation is needed for a child (167); Tablets/capsules/chewables are not suitable for an infant (167) |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Sofirash Cream 30 gm | cream | ₹140.5 | 0.94 | Matches advised salt: zinc oxide 15 %w/w; Preferred dosage form: cream |
| 2 | Rashcare Cream 20 gm | cream | ₹79.5 | 0.90 | Matches advised salt: zinc oxide 8.5 %w/w; Preferred dosage form: cream |
| 3 | Zio-Smile 15% Cream 30 gm | cream | ₹103 | 0.90 | Matches advised salt: zinc oxide 15 %w/w; Preferred dosage form: cream |
| 4 | Dermaseal-P Cream 20 gm | cream | ₹145 | 0.90 | Matches advised salt: zinc oxide 10 %w/w; Preferred dosage form: cream |
| 5 | Rashfree Cream, 20 gm | cream | ₹261 | 0.69 | Contains advised salt zinc oxide 8.5 %w/w; also contains benzalkonium; Preferred dosage form: cream |
| 6 | A-Derma Emollient Cream 50ml | cream | ₹430 | 0.65 | Contains advised salt zinc oxide; also contains benzoic acid, chlorphenesin; Preferred dosage form: cream |
| 7 | Lichansa Ointment 10 gm | ointment | ₹33 | 0.65 | Contains advised salt zinc oxide 5 %; also contains boric acid, clotrimazole, menthol; Preferred dosage form: ointment |
| 8 | Sunstop 19 Sunscreen Cream 60 gm | cream | ₹361 | 0.65 | Matches advised salt: zinc oxide; Preferred dosage form: cream |

<sub>#1 score = 0.52 relevance + 0.15 dosage form + 0.11 patient fit + 0.15 advice fit</sub>

---

<a id="14-exact-strength-not-stocked"></a>
### 14. Exact strength not stocked

*Pantoprazole 30 mg doesn't exist: 20/40 mg offered and labelled as substitutes.*

| | |
|---|---|
| **User** | “Gastritis” |
| **Doctor** | “Pantoprazole 30 mg once daily.” |
| **Context** | 38 |
| **Understood** | age 38 · conditions: peptic ulcer · advised: pantoprazole 30 mg |
| **Safety** | 600 candidates checked, **0 excluded** |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Syndropan-40 Tablet 10's *(substitute)* | tablet | ₹6.5 | 0.73 | Same salt (pantoprazole) at 40 mg; 30 mg not available in catalog; Budget option among matches (Rs 6.5) |
| 2 | Panum 40 Tablet 10's *(substitute)* | tablet | ₹70.5 | 0.73 | Same salt (pantoprazole) at 40 mg; 30 mg not available in catalog; Mid-range option among matches (Rs 70.5) |
| 3 | Protop 40 mg Tablet 10's *(substitute)* | tablet | ₹89.39 | 0.73 | Same salt (pantoprazole) at 40 mg; 30 mg not available in catalog; Premium option among matches (Rs 89.39) |
| 4 | Pantoart Tablet 10's *(substitute)* | tablet | ₹7 | 0.73 | Same salt (pantoprazole) at 40 mg; 30 mg not available in catalog; Budget option among matches (Rs 7) |
| 5 | Well-40 Tablet 10's *(substitute)* | tablet | ₹70.5 | 0.73 | Same salt (pantoprazole) at 40 mg; 30 mg not available in catalog; Mid-range option among matches (Rs 70.5) |
| 6 | Pantocef-40mg Tablet 10's *(substitute)* | tablet | ₹90 | 0.73 | Same salt (pantoprazole) at 40 mg; 30 mg not available in catalog; Premium option among matches (Rs 90) |
| 7 | Avepan 40mg Tablet 10S *(substitute)* | tablet | ₹8 | 0.73 | Same salt (pantoprazole) at 40 mg; 30 mg not available in catalog; Budget option among matches (Rs 8) |
| 8 | Panris 40 mg Tablet 10's *(substitute)* | tablet | ₹71 | 0.73 | Same salt (pantoprazole) at 40 mg; 30 mg not available in catalog; Mid-range option among matches (Rs 71) |

<sub>#1 score = 0.42 relevance + 0.09 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

<a id="15-drug-not-in-the-catalog"></a>
### 15. Drug not in the catalog

*Nizatidine isn't sold: same-class H2 blockers offered.*

| | |
|---|---|
| **User** | “Acid reflux at night” |
| **Doctor** | “Take nizatidine 150 mg twice daily.” |
| **Context** | 40 |
| **Understood** | age 40 · conditions: acid reflux · advised: nizatidine 150 mg · symptoms: acidity |
| **Safety** | 322 candidates checked, **0 excluded** |

| # | Product | Form | Price | Score | Why |
|--:|---|---|--:|--:|---|
| 1 | Facid-AC Tablet *(substitute)* | tablet | ₹2.24 | 0.65 | nizatidine is not in the catalog; alternative with same therapeutic group (famotidine); Budget option among matches (Rs 2.24) |
| 2 | Tinadin 150mg Tablet *(substitute)* | tablet | ₹9.02 | 0.65 | nizatidine is not in the catalog; alternative with same therapeutic group (ranitidine); Mid-range option among matches (Rs 9.02) |
| 3 | Retiva 150 Tablet 30's *(substitute)* | tablet | ₹40.8 | 0.65 | nizatidine is not in the catalog; alternative with same therapeutic group (ranitidine); Premium option among matches (Rs 40.8) |
| 4 | Famowal 20mg Tablet *(substitute)* | tablet | ₹2.38 | 0.65 | nizatidine is not in the catalog; alternative with same therapeutic group (famotidine); Budget option among matches (Rs 2.38) |
| 5 | Niratin 300mg Tablet *(substitute)* | tablet | ₹9.17 | 0.65 | nizatidine is not in the catalog; alternative with same therapeutic group (ranitidine); Mid-range option among matches (Rs 9.17) |
| 6 | Peploc-150 Tablet 30's *(substitute)* | tablet | ₹42 | 0.65 | nizatidine is not in the catalog; alternative with same therapeutic group (ranitidine); Premium option among matches (Rs 42) |
| 7 | Afdiloc 300mg Tablet *(substitute)* | tablet | ₹2.81 | 0.65 | nizatidine is not in the catalog; alternative with same therapeutic group (ranitidine); Budget option among matches (Rs 2.81) |
| 8 | H2Loc 300mg Tablet *(substitute)* | tablet | ₹9.4 | 0.65 | nizatidine is not in the catalog; alternative with same therapeutic group (ranitidine); Mid-range option among matches (Rs 9.4) |

<sub>#1 score = 0.33 relevance + 0.09 dosage form + 0.07 patient fit + 0.15 advice fit</sub>

---

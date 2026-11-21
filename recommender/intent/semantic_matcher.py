"""
Semantic phrase matching: colloquial text -> symptom keys, using the sentence-embedding model
that's already loaded for product search (no extra model, no LLM).

    "my tummy has been upset and I keep running to the loo"  -> diarrhoea
    "burning feeling in my chest after meals"                 -> acidity

How: split the text into clauses (and short windows inside long clauses), embed them, and compare
with every symptom alias. A clause maps to its best symptom if cosine >= THRESHOLD. Clauses with
a negation cue ("no fever", "not coughing") are skipped.
"""

from __future__ import annotations

import re

import numpy as np

from recommender.knowledge.symptoms import SYMPTOMS

# Calibrated: real symptom phrasings scored 0.80-0.98; unrelated sentences <= 0.69
# ("avoid NSAIDs because of the ulcer" vs mouth ulcer). Raise to be stricter.
THRESHOLD = 0.72
WINDOW = 5                 # words per sliding window inside long clauses
NEGATION_RE = re.compile(r"\b(?:no|not|never|without|denies|don'?t|do not|didn'?t|haven'?t|hasn'?t|isn'?t|"
                         r"no longer|used to|went away|gone away|resolved|cleared up|nothing recent)\b")
CLAUSE_SPLIT_RE = re.compile(r"[.!?;\n,]|\b(?:and|but|also|plus|since|so|because|though|although)\b")

# Extra everyday phrasings, embedded alongside the curated aliases.
COLLOQUIAL: dict[str, tuple[str, ...]] = {
    "diarrhoea": ("upset tummy", "tummy upset", "running to the toilet", "watery stools", "stomach is upset"),
    "acidity": ("burning feeling in chest after eating", "food comes back up", "sour taste after meals"),
    "dry skin": ("skin feels rough like sandpaper", "skin is very dry", "skin peeling and flaky"),
    "dandruff": ("white flakes in hair", "flakes on my shoulders", "scalp is itchy and flaky"),
    "cold": ("nose keeps running", "stuffy nose", "can't breathe through my nose", "sniffles"),
    "fever": ("feeling hot", "body is burning with fever", "temperature is high"),
    "body ache": ("whole body is aching", "body pains everywhere"),
    "constipation": ("can't pass stool", "haven't pooped in days", "difficulty passing motion"),
    "nausea": ("throwing up", "feel like throwing up", "puking"),
    "hair fall": ("hair is falling a lot", "losing hair", "hair coming out in comb"),
    "acne": ("pimples on my face", "skin breaking out"),
    "insomnia": ("can't fall asleep", "awake all night"),
    "dry eyes": ("eyes feel dry and gritty", "eyes burn after screen time"),
    "sore throat": ("throat hurts when swallowing", "throat is scratchy"),
    "headache": ("head is pounding", "my head hurts"),
    "fatigue": ("always tired", "no energy"),
}


class SemanticMatcher:
    def __init__(self, model) -> None:
        self.model = model
        phrases, keys = [], []
        for key, (aliases, _, _) in SYMPTOMS.items():
            for p in (key, *aliases, *COLLOQUIAL.get(key, ())):
                phrases.append(p)
                keys.append(key)
        self.keys = keys
        self.bank = model.encode(phrases, normalize_embeddings=True, convert_to_numpy=True)

    @staticmethod
    def _chunks(text: str) -> list[str]:
        out = []
        for clause in CLAUSE_SPLIT_RE.split(text.lower()):
            words = clause.split()
            if len(words) < 2 or NEGATION_RE.search(clause):
                continue
            out.append(" ".join(words))
            if len(words) > WINDOW + 1:
                out += [" ".join(words[i:i + WINDOW]) for i in range(len(words) - WINDOW + 1)]
        return out

    def match(self, text: str) -> list[tuple[str, float, str]]:
        """-> [(symptom_key, score, matched_chunk)] best first, one per symptom."""
        chunks = self._chunks(text)
        if not chunks:
            return []
        q = self.model.encode(chunks, normalize_embeddings=True, convert_to_numpy=True)
        sims = q @ self.bank.T                                  # chunks x phrases
        best: dict[str, tuple[float, str]] = {}
        for ci, row in enumerate(sims):
            j = int(np.argmax(row))
            if row[j] >= THRESHOLD:
                k = self.keys[j]
                if k not in best or row[j] > best[k][0]:
                    best[k] = (float(row[j]), chunks[ci])
        return sorted(((k, s, c) for k, (s, c) in best.items()), key=lambda x: -x[1])

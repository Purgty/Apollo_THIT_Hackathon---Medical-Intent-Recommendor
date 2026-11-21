"""
LLM extractor via any OpenAI-compatible endpoint (Ollama, LM Studio, OpenAI, Groq, Azure, ...).

Configure with environment variables (unset LLM_BASE_URL = LLM disabled, rules only):
    LLM_BASE_URL   e.g. http://127.0.0.1:11434/v1  (Ollama)   http://127.0.0.1:1234/v1 (LM Studio)
    LLM_MODEL      e.g. qwen2.5:7b-instruct
    LLM_API_KEY    any string for local servers
    LLM_TIMEOUT    seconds (default 60)

The model only EXTRACTS into the ExtractedIntent schema; it never recommends products.
JSON-schema structured output is requested; servers that don't support it fall back to JSON mode,
and the result is always validated with Pydantic.
"""

from __future__ import annotations

import json
import os
import re

from openai import OpenAI

from recommender.intent.schema import ExtractedIntent

SYSTEM_PROMPT = """You extract structured facts from a health conversation between a user and a doctor/assistant.
Return ONLY a JSON object matching the schema. Do not recommend anything yourself.

Rules:
- Extract only what is stated or clearly implied. Unknown -> null or [].
- advised_medicines: specific salts or brand names the DOCTOR suggests, with strength/form if given.
- advised_classes: drug classes the doctor suggests without naming a salt (e.g. "antihistamine", "antacid").
- avoid: anything the doctor says to avoid / not take (drugs, classes, ingredients). NOT the same as advised.
- allergies: drugs or ingredients the user is allergic or intolerant to.
- current_medications: what the user already takes regularly.
- conditions: diagnosed or chronic conditions (diabetes, asthma, hypertension, ulcer, kidney disease...).
- symptoms: what the user is experiencing, in plain words (dry cough, dandruff, acidity...).
- preferred_forms: dosage forms asked for or advised (tablet, syrup, gel, cream, drops, inhaler, shampoo...).
- product_needs: non-medicine products needed (anti-dandruff shampoo, sunscreen, moisturiser, ORS...).
- dietary: vegetarian, vegan, gluten-free, sugar-free if stated or implied (e.g. "avoid sugary syrups" -> sugar-free).
- pregnant / breastfeeding: true only if stated.
- Use generic names when the text gives them; keep brand names as written otherwise.

Example
User: "I'm a 34 year old woman, allergic to sulfa drugs. Itchy rash since yesterday."
Doctor: "Take cetirizine 10 mg at night and apply calamine lotion. Avoid hot showers."
JSON: {"age":34,"gender":"female","pregnant":null,"breastfeeding":null,"symptoms":["itchy rash"],
"conditions":[],"advised_medicines":[{"name":"cetirizine","strength":"10 mg","form":"tablet"}],
"advised_classes":[],"avoid":[],"allergies":["sulfa drugs"],"current_medications":[],
"preferred_forms":["lotion"],"product_needs":["calamine lotion"],"dietary":[]}"""


class LLMUnavailable(RuntimeError):
    pass


def llm_configured() -> bool:
    return bool(os.getenv("LLM_BASE_URL"))


class LLMExtractor:
    def __init__(self) -> None:
        if not llm_configured():
            raise LLMUnavailable("LLM_BASE_URL is not set")
        self.model = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
        self.client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.getenv("LLM_API_KEY", "local"),
                             timeout=float(os.getenv("LLM_TIMEOUT", "60")), max_retries=1)
        self._schema_mode = True

    def _call(self, messages: list[dict]) -> str:
        if self._schema_mode:
            fmt = {"type": "json_schema", "json_schema": {"name": "extracted_intent",
                                                          "schema": ExtractedIntent.model_json_schema()}}
        else:
            fmt = {"type": "json_object"}
        try:
            resp = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0,
                                                       response_format=fmt)
        except Exception as exc:  # noqa: BLE001
            if self._schema_mode and "response_format" in str(exc).lower():
                self._schema_mode = False          # server lacks json_schema support
                return self._call(messages)
            raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
        return resp.choices[0].message.content or ""

    def extract(self, user_query: str, doctor_response: str = "") -> ExtractedIntent:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"User: {user_query!r}\nDoctor: {doctor_response!r}\nJSON:"}]
        raw = self._call(messages).strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
        try:
            return ExtractedIntent.model_validate(json.loads(raw))
        except Exception as exc:  # noqa: BLE001
            raise LLMUnavailable(f"invalid JSON from LLM: {exc}; raw={raw[:200]!r}") from exc

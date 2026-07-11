import os
import json
import re
from typing import Any, Dict
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

# ---- Setup ----
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

MODELS_TO_TRY = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash"]


class DynamicExtractRequest(BaseModel):
    text: str
    schema: Dict[str, str]


def build_prompt(text: str, schema: Dict[str, str]) -> str:
    schema_desc = "\n".join(f'- "{k}": {v}' for k, v in schema.items())
    return f"""Extract structured data from the text below, matching exactly these fields and types:

{schema_desc}

Text to extract from:
\"\"\"
{text}
\"\"\"

Rules:
- Return ONLY a JSON object with EXACTLY these keys: {list(schema.keys())}. No extra keys, no missing keys.
- Field names are HINTS about meaning, not literal words you need to find in the text. Use context
  and common sense to interpret them. For example:
  - "team_a" / "team_1" / "player_a" usually means the FIRST entity/participant mentioned in the text,
    and "team_b" / "team_2" / "player_b" means the SECOND one, even if the text never uses those exact words.
  - A field like "customer_name" could be phrased in the text as just a person's name with no label at all.
  - Numeric or date fields may appear anywhere in the sentence, not just after a colon or label.
- Only use JSON null for a field if it is truly impossible to determine from the text, after considering
  context and reasonable inference. Do not default to null just because the exact field name isn't mentioned.
- For type "date", format the value as ISO YYYY-MM-DD.
- For type "integer", return a JSON integer (no quotes, no decimals).
- For type "float", return a JSON number (no quotes).
- For type "boolean", return JSON true or false.
- For type "string", return a plain JSON string.
- Output raw JSON only. No markdown, no code fences, no explanation, no extra text.
"""


def normalize_date(value):
    if not value or not isinstance(value, str):
        return value
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return value
    try:
        from dateutil import parser as dateparser
        dt = dateparser.parse(value, fuzzy=True)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return value


def coerce_type(value, type_name):
    if value is None:
        return None
    type_name = (type_name or "").strip().lower()

    if type_name == "integer":
        try:
            if isinstance(value, str):
                value = re.sub(r"[^\d\-]", "", value)
            return int(float(value))
        except Exception:
            return None

    if type_name == "float":
        try:
            if isinstance(value, str):
                value = re.sub(r"[^\d.\-]", "", value)
            return float(value)
        except Exception:
            return None

    if type_name == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "yes", "1")
        return bool(value)

    if type_name == "date":
        return normalize_date(value)

    return str(value)


def run_extraction(model_name: str, text: str, schema: Dict[str, str]) -> Dict[str, Any]:
    prompt = build_prompt(text, schema)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    raw = response.text.strip().strip("`")
    if raw.lower().startswith("json"):
        raw = raw[4:].strip()
    return json.loads(raw)


@app.get("/")
def home():
    return {"status": "ok", "message": "Dynamic Extraction API is running"}


@app.post("/dynamic-extract")
def dynamic_extract(req: DynamicExtractRequest):
    schema = req.schema
    result = {k: None for k in schema.keys()}

    parsed = None
    for model_name in MODELS_TO_TRY:
        try:
            parsed = run_extraction(model_name, req.text, schema)
            break
        except Exception:
            continue

    if parsed:
        for key, type_name in schema.items():
            raw_value = parsed.get(key, None)
            result[key] = coerce_type(raw_value, type_name)

    return result

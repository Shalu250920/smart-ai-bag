"""
llm_intent.py
-------------
Optional "real AI" upgrade layer for the free-text understanding step.

Why this exists
----------------
The core project already works fully offline using a local TF-IDF +
Logistic Regression classifier (see nlp_intent.py). That local model
is what makes the project *reliable* -- it needs no internet and no
API key, so a demo never breaks in front of a teacher.

This module adds an OPTIONAL layer on top: if the user provides free
API keys for Grok (xAI) and/or Gemini (Google), their free-text plan
for the day is instead understood by a real hosted LLM, which is more
flexible with messy/creative phrasing than the small local classifier.

Key rotation & provider fallback
---------------------------------
Free-tier API keys run out of credits/requests quickly. So this module
supports MULTIPLE keys per provider, and MULTIPLE providers:

    1. Try Grok key #1.
       - If it fails because of quota/rate-limit/invalid-key, try
         Grok key #2, then key #3, ...
    2. If every Grok key fails, move to Gemini and repeat the same
       key-by-key fallback.
    3. If every key on every provider fails (or no keys are
       configured at all), return None so the caller can fall back
       to the local offline classifier. The app never crashes just
       because credits ran out.

Configuring keys
-----------------
Copy `src/api_keys.example.json` to `src/api_keys.json` and paste in
your real keys (get free ones from https://console.x.ai for Grok and
https://aistudio.google.com/apikey for Gemini). `api_keys.json` is
listed in .gitignore so you never accidentally commit real keys.

You can also set keys via environment variables instead, as a
comma-separated list, which take priority over the JSON file:
    export GROK_API_KEYS="key1,key2,key3"
    export GEMINI_API_KEYS="key1,key2"
"""
import json
import os

import requests

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "api_keys.json")

# Model names as of August 2026. xAI and Google both update these
# periodically, so don't trust this file blindly — verify what your
# own key currently has access to before a demo:
#   Grok:   curl https://api.x.ai/v1/models -H "Authorization: Bearer YOUR_KEY"
#   Gemini: curl "https://generativelanguage.googleapis.com/v1beta/models?key=YOUR_KEY"
# or check the docs directly: docs.x.ai/developers/models and
# ai.google.dev/gemini-api/docs/models
GROK_MODEL = "grok-4.1-fast"     # cheap/fast, good for free-credit demos; use "grok-4.6" for the flagship
GEMINI_MODEL = "gemini-2.5-flash"

GROK_URL = "https://api.x.ai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Errors that mean "this key is done, try the next one" rather than
# "something is fundamentally broken". 401/403 = bad/revoked key,
# 429 = rate limited or out of quota, 402 = payment/credits required.
RETRYABLE_STATUS_CODES = {401, 402, 403, 429}

VALID_ACTIVITIES = [
    "normal_college", "presentation", "exam", "sports", "meeting", "holiday",
]
VALID_EXTRA_ITEMS = [
    "umbrella", "calculator", "project_file", "sports_kit", "water_bottle",
]

PROMPT_TEMPLATE = """You are the NLP layer of a student's smart-bag assistant.
Read the student's free-text plan for the day and respond with ONLY a
JSON object (no markdown, no explanation) in exactly this shape:

{{"activity": "<one of {activities}>", "extra_items": [<zero or more of {extras}>]}}

Pick the single best-matching activity. Only include an extra item if
the text clearly implies it (e.g. mentions of rain -> umbrella, an
exam with maths/numbers -> calculator, presenting/demoing a project ->
project_file).

Student's text: "{text}"
"""


def _load_keys() -> dict:
    """Loads API keys from environment variables first, then falls
    back to src/api_keys.json. Missing file or missing keys simply
    means that provider is skipped -- not an error."""
    env_grok = os.environ.get("GROK_API_KEYS")
    env_gemini = os.environ.get("GEMINI_API_KEYS")
    if env_grok or env_gemini:
        return {
            "grok": [k.strip() for k in env_grok.split(",") if k.strip()] if env_grok else [],
            "gemini": [k.strip() for k in env_gemini.split(",") if k.strip()] if env_gemini else [],
            "provider_order": ["grok", "gemini"],
        }

    if not os.path.exists(CONFIG_PATH):
        return {"grok": [], "gemini": [], "provider_order": ["grok", "gemini"]}

    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)

    # Filter out placeholder values from the example file so an
    # un-edited copy is treated as "no key configured".
    for provider in ("grok", "gemini"):
        cfg[provider] = [
            k for k in cfg.get(provider, [])
            if k and "PASTE_" not in k
        ]
    cfg.setdefault("provider_order", ["grok", "gemini"])
    return cfg


def _call_grok(prompt: str, api_key: str) -> str:
    resp = requests.post(
        GROK_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": GROK_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
        timeout=15,
    )
    if resp.status_code != 200:
        raise _ProviderError(resp.status_code, resp.text)
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _call_gemini(prompt: str, api_key: str) -> str:
    url = GEMINI_URL.format(model=GEMINI_MODEL)
    resp = requests.post(
        url,
        params={"key": api_key},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=15,
    )
    if resp.status_code != 200:
        raise _ProviderError(resp.status_code, resp.text)
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


class _ProviderError(Exception):
    def __init__(self, status_code, text):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {text[:200]}")


_CALLERS = {"grok": _call_grok, "gemini": _call_gemini}


def _clean_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())


def get_ai_understanding(text: str) -> dict:
    """Tries every configured key, across every configured provider,
    in order, until one succeeds. Returns a dict like:

        {"activity": "presentation", "extra_items": ["umbrella"],
         "source": "grok"}

    or None if every provider/key failed (or none were configured),
    so the caller can fall back to the local offline classifier.
    """
    cfg = _load_keys()
    prompt = PROMPT_TEMPLATE.format(
        activities=", ".join(VALID_ACTIVITIES),
        extras=", ".join(VALID_EXTRA_ITEMS),
        text=text,
    )

    last_error = None
    for provider in cfg.get("provider_order", ["grok", "gemini"]):
        keys = cfg.get(provider, [])
        caller = _CALLERS.get(provider)
        if not keys or caller is None:
            continue
        for key in keys:
            try:
                raw = caller(prompt, key)
                parsed = _clean_json(raw)
                activity = parsed.get("activity")
                extras = parsed.get("extra_items", [])
                if activity not in VALID_ACTIVITIES:
                    continue  # malformed response, try next key
                extras = [e for e in extras if e in VALID_EXTRA_ITEMS]
                return {"activity": activity, "extra_items": extras, "source": provider}
            except _ProviderError as e:
                last_error = e
                if e.status_code in RETRYABLE_STATUS_CODES:
                    continue  # this key is exhausted/invalid, try the next one
                continue  # any other error: still safest to just try the next key
            except (requests.RequestException, json.JSONDecodeError, KeyError, IndexError) as e:
                last_error = e
                continue

    return None  # every provider/key failed -- caller should use the local model


if __name__ == "__main__":
    samples = [
        "I have my final year project presentation today and it might rain.",
        "Just a normal day, heading to college as usual.",
    ]
    for s in samples:
        result = get_ai_understanding(s)
        print(s, "->", result if result else "(no API keys configured / all failed, would fall back locally)")

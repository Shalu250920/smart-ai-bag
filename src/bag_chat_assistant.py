"""
bag_chat_assistant.py
----------------------
Feature 2: "Ask My Bag" AI Assistant.
Conversational assistant that answers packing questions using the
today's context (predicted items, weather, missing items) as grounding.
Tries the same Grok -> Gemini LLM chain as llm_intent.py; if every
provider is unavailable, falls back to an offline rule-based answer so
the demo NEVER breaks without internet.
"""
import os
import sys

sys.path.append(os.path.dirname(__file__))

try:
    from llm_intent import _call_grok, _call_gemini, _load_keys  # existing project helpers
except Exception:
    _call_grok = None
    _call_gemini = None
    _load_keys = None


def _offline_answer(question: str, context: dict) -> str:
    q = question.lower()
    required = context.get("required_items", [])
    missing = context.get("missing_items", [])
    weather = context.get("weather", "")

    if "umbrella" in q or "rain" in q:
        if "rain" in weather.lower():
            return "Yes — the forecast shows rain today, so take your umbrella."
        return "No rain expected today, but pack it if you're unsure."
    if "missing" in q or "forgot" in q or "left" in q:
        if missing:
            return "You're currently missing: " + ", ".join(i.replace("_", " ") for i in missing) + "."
        return "Nothing looks missing right now — you're all set."
    if "why" in q and "laptop" in q:
        return "Your laptop is suggested because today's plan involves a presentation/college activity, based on your packing history."
    if required:
        return "Based on today's plan, your bag should have: " + ", ".join(i.replace("_", " ") for i in required) + "."
    return "Run the NLP + ML analysis first so I have today's context, then ask again."


def ask_bag(question: str, context: dict, use_ai: bool = False) -> dict:
    """
    context should include: required_items, missing_items, weather,
    activity, day_of_week (whatever is available from session state).
    """
    prompt = (
        "You are 'Ask My Bag', a friendly assistant for a smart backpack app. "
        f"Today's context: {context}. "
        f"Answer the student's question in 1-2 short sentences. Question: {question}"
    )

    if use_ai and _load_keys is not None:
        keys = {}
        try:
            keys = _load_keys()
        except Exception:
            keys = {}
        if _call_grok is not None and keys.get("grok"):
            try:
                answer = _call_grok(prompt, keys["grok"][0])
                if answer:
                    return {"answer": answer, "source": "grok"}
            except Exception:
                pass
        if _call_gemini is not None and keys.get("gemini"):
            try:
                answer = _call_gemini(prompt, keys["gemini"][0])
                if answer:
                    return {"answer": answer, "source": "gemini"}
            except Exception:
                pass

    return {"answer": _offline_answer(question, context), "source": "offline"}

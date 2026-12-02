# 🎒 Smart AI Bag: Predicting What You Forgot

An AI assistant for a "smart bag" that learns which items you need for your day, understands plans written in plain English or spoken aloud, and warns you when something is missing, when the bag is left behind, or when a temperature-sensitive item is at risk.

**Final-year project by [Sharon L Gerad](https://shalu250920.github.io) and Rakhi P** · Mount Carmel University · Guide: Ms. Aishwarya R  
Python · scikit-learn · Streamlit

> **Live demo:** _coming soon_ · **Demo video:** _coming soon_

### Highlights
- **Item prediction:** a multi-output Random Forest predicts the full list of items needed from day of week, activity and time
- **Natural-language planning:** a TF-IDF + Logistic Regression intent classifier turns "I have my project presentation today and it might rain" into an activity plus extra items (umbrella)
- **Optional LLM layer:** Grok or Gemini with automatic key rotation, falling back to the offline model so the demo never breaks
- **Voice input**, anomaly detection for unusual packing patterns, anti-loss and anti-theft alerts, weight and temperature monitoring
- **Results:** micro-averaged F1 ≈ 0.95 and Hamming loss ≈ 0.037 on an 80/20 split of synthetic packing data (real behavioural data would be the next step)
- Hardware sensors (RFID, GPS, Bluetooth) are **simulated in Python**, so the full AI pipeline runs on any laptop

---

## About this build

A fully software-simulated version of the "Smart AI Bag" concept: no
RFID reader, ESP32, or GPS module required. Every sensor input (item
detection, GPS location, Bluetooth range, battery level) is simulated
in Python so the **AI decision-making layer** — the actual innovation
in the original idea — can be built, trained, and demoed end-to-end.

## Why software-only still makes a strong AI/DS project

The original idea's own conclusion was: *"The hardware itself isn't
the innovation — the AI that learns what you need and predicts what
you've forgotten is the interesting part."* This build leans entirely
into that: real machine learning, real NLP, and a real (simulated)
event pipeline, with hardware sensors mocked out.

## Architecture

```
                     User (Streamlit UI)
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
  nlp_intent.py       train_model.py       location_tracker.py
  (TF-IDF + Logistic   (RandomForest        (simulated GPS /
   Regression intent    multi-output         Bluetooth range,
   classifier: free      classifier:          anti-loss & "forgot
   text -> activity)     day+activity+hour    bag" logic)
        │                -> required items)          │
        │                       │                     │
        └──────────► bag_simulator.py ◄───────────────┘
                    (simulated RFID/NFC item
                     presence + battery state)
                            │
                            ▼
                     notification.py
                  (aggregates + severity-
                   tags all AI alerts)
                            │
                            ▼
                   app.py (Streamlit dashboard)
```

## Modules

| File | Role |
|---|---|
| `src/generate_data.py` | Generates a synthetic dataset simulating weeks of a student's bag-packing habits (stands in for real sensor logs). |
| `src/train_model.py` | Trains the **AI Bag Intelligence Engine** — a `MultiOutputClassifier(RandomForestClassifier)` that predicts required items from `day_of_week`, `activity`, `hour`. |
| `src/nlp_intent.py` | NLP intent classifier (TF-IDF + Logistic Regression) that turns a free-text sentence like *"I have my project presentation today"* into a structured `activity` label, plus keyword-based extraction of context items (e.g. rain mention → umbrella). |
| `src/bag_simulator.py` | Simulates the RFID/NFC item-detection layer and power-bank battery state. |
| `src/location_tracker.py` | Simulates GPS/Bluetooth for anti-loss, anti-theft, and "you forgot your bag" detection using simple 2D coordinates. |
| `src/notification.py` | Collects and severity-tags alerts from every module for display. |
| `app.py` | Streamlit dashboard — the interactive demo UI. |
| `demo_cli.py` | Terminal walkthrough of the exact "presentation day" demo scenario, no Streamlit needed. |

## Setup

```bash
pip install -r requirements.txt
python src/generate_data.py     # creates data/synthetic_schedule_data.csv
python src/train_model.py       # trains & saves models/item_predictor.joblib
python demo_cli.py              # quick terminal demo (optional)
streamlit run app.py            # full interactive dashboard
```

## Demo scenario

1. Type: *"I have my final year project presentation today and it
   might rain."*
2. The NLP module detects `activity = presentation` and flags
   `umbrella` from the weather mention.
3. The ML model predicts the full required-items list for that
   day/activity/hour (laptop, charger, notebook, ID card, pen,
   project file, water bottle).
4. Uncheck "Project File" to simulate forgetting it.
5. Click **Run AI checks** → the app raises: *"Reminder: your project
   file was not detected in the bag."*
6. Drag the phone position slider away from the bag position slider
   to simulate walking away → the anti-loss / "forgot your bag" alert
   fires automatically.

## Optional: real AI API (Grok + Gemini, with automatic fallback)

By default everything runs fully offline on the local TF-IDF/RandomForest
models — good for reliable demos. If you want the "wow factor" of a real
hosted LLM understanding your free text, you can plug in free API keys:

1. Get a free Grok key from https://console.x.ai and/or a free Gemini key
   from https://aistudio.google.com/apikey.
2. Copy `src/api_keys.example.json` to `src/api_keys.json` and paste in your
   key(s). You can list **multiple keys per provider** — if one runs out of
   free credits, the app automatically tries the next one, and if every Grok
   key fails it moves on to Gemini.
3. Run the app, tick **"✨ Use real AI API"**, and analyze your text.

If no keys are configured, or every key/provider fails (no internet, expired
credits, etc.), the app silently falls back to the local offline model — the
demo never breaks. See `src/llm_intent.py` for how the fallback chain works.

## Possible extensions (future work)

- Swap the synthetic CSV for a real logged dataset (e.g. a phone app
  that logs which items you actually carried each day) to make the
  ML genuinely personalized.
- Replace the TF-IDF intent classifier with a small transformer model
  or an LLM call for richer free-text understanding.
- Connect to a real calendar API (Google Calendar) instead of typed
  text, and real GPS/Bluetooth RSSI if a hardware phase is added
  later.
- Add a lightweight anomaly-detection model (e.g. Isolation Forest)
  over historical packing patterns to flag "this is unusual for you"
  rather than only rule-based missing items.

## Tech stack

Python 3, pandas, scikit-learn (RandomForest, TF-IDF + Logistic
Regression), joblib, Streamlit, SpeechRecognition.

## New in this version

- **Voice input (Step 1)**: choose "Speak it 🎤" to record your plan
  for the day using your mic (via `st.audio_input`), instead of
  typing it. The recording is transcribed to text by
  `src/voice_input.py` (Google Web Speech API — requires internet)
  and then passed through the exact same NLP pipeline as the typed
  text box, so the underlying AI logic is unchanged.
- **Temperature monitoring (Step 4)**: simulates a temperature sensor
  patch inside the bag for temperature-sensitive items (ice cream,
  cooked rice, cold-chain medicine, milk, chocolate, etc.). Pick an
  item, set a simulated current temperature, and `src/temperature_monitor.py`
  checks it against the item's known safe range and raises an alert
  if it's out of range — shown alongside the other AI notifications.

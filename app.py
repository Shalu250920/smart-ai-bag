"""
app.py
------
Streamlit dashboard for the AI-Powered Intelligent Bag project
(software-only simulation, no hardware required).

Run with:
    streamlit run app.py

Flow demonstrated (matches the project's "memorable demo" scenario):
 1. User types today's plan in plain English      -> NLP intent module
 2. ML model predicts the items required today     -> item_predictor
 3. User simulates packing the bag via checkboxes  -> bag_simulator
 4. User simulates "leaving home" with a location
    slider                                         -> location_tracker
 5. All alerts are aggregated and shown            -> notification
"""
import os
import sys

import joblib
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from nlp_intent import parse_schedule_text_hybrid, load_or_train  # noqa: E402
from bag_simulator import BagState  # noqa: E402
from location_tracker import Point, bag_disconnected, leaving_without_bag, suspicious_movement  # noqa: E402
from notification import NotificationCenter  # noqa: E402
from temperature_monitor import ITEM_TEMP_RANGES, check_temperature  # noqa: E402
from voice_input import transcribe_audio  # noqa: E402
from anomaly_detector import AnomalyDetector  # noqa: E402
from weight_guard import check_weight  # noqa: E402
from bag_chat_assistant import ask_bag  # noqa: E402
from weather_service import fetch_weather, simulate_weather, weather_recommendations  # noqa: E402
from safety_sos import detect_fall, sos_message  # noqa: E402
from security_lock import SecurityLock  # noqa: E402

MODEL_PATH = os.path.join("models", "item_predictor.joblib")
ITEM_LABELS = {
    "laptop": "Laptop", "charger": "Charger", "notebook": "Notebook",
    "id_card": "ID Card", "pen": "Pen", "project_file": "Project File",
    "water_bottle": "Water Bottle", "calculator": "Calculator",
    "sports_kit": "Sports Kit", "umbrella": "Umbrella",
}

st.set_page_config(page_title="AI Smart Bag (Software Simulation)", page_icon="🎒", layout="wide")

# ---------------------------------------------------------------- #
# Visual theme only — pure CSS injection, no widget logic touched.
# Safe to delete this block to return to the default Streamlit look.
# ---------------------------------------------------------------- #
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
  --bg:#07090d;
  --glass: rgba(255,255,255,0.035); --glass-strong: rgba(255,255,255,0.065);
  --line: rgba(255,255,255,0.09); --line-soft: rgba(255,255,255,0.05);
  --text:#f1f5f9; --text-dim:#9aa7b8; --text-faint:#5f6b7c;
  --violet:#9b8cff; --blue:#5aa7ff; --cyan:#3fe8c9; --green:#79e29a; --amber:#ffbb54; --rose:#ff6b85; --pink:#ff8fd6;
}

/* ambient mesh background, applied once behind the whole app */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"]{
  background:
    radial-gradient(760px 520px at -6% -12%, rgba(155,140,255,0.16), transparent 60%),
    radial-gradient(680px 480px at 108% 10%, rgba(63,232,201,0.11), transparent 60%),
    radial-gradient(720px 480px at 45% 118%, rgba(255,107,133,0.09), transparent 60%),
    var(--bg) !important;
  color: var(--text) !important;
  font-family:'Inter', sans-serif !important;
}
[data-testid="stHeader"]{ background: transparent !important; }
.block-container{ padding-top: 2.2rem !important; max-width: 1180px; }

/* Main title — gradient headline, the one bold moment on the page */
.block-container > div:first-child h1:first-of-type, h1{
  font-family:'Space Grotesk', sans-serif !important; font-weight:700 !important; letter-spacing:-0.02em !important;
  background: linear-gradient(100deg, #fff 20%, var(--violet) 65%, var(--cyan) 100%) !important;
  -webkit-background-clip: text !important; background-clip: text !important; -webkit-text-fill-color: transparent !important;
  font-size: 1.9rem !important;
}
h2, h3{ font-family:'Space Grotesk', sans-serif !important; font-weight:600 !important; letter-spacing:-0.01em; color: var(--text) !important; }
h2{ font-size: 1.15rem !important; margin-top: 0.3rem !important; padding-left: 14px; border-left: 3px solid var(--violet); }
/* cycle the spectrum color across each section header, in the order they appear */
h2:nth-of-type(7n+1){ border-color: var(--violet); }
h2:nth-of-type(7n+2){ border-color: var(--cyan); }
h2:nth-of-type(7n+3){ border-color: var(--blue); }
h2:nth-of-type(7n+4){ border-color: var(--amber); }
h2:nth-of-type(7n+5){ border-color: var(--green); }
h2:nth-of-type(7n+6){ border-color: var(--rose); }
h2:nth-of-type(7n+7){ border-color: var(--pink); }

p, span, label, li, [data-testid="stMarkdownContainer"] p{ color: var(--text-dim) !important; }
[data-testid="stCaptionContainer"]{ color: var(--text-faint) !important; }

/* Glass panels for each column */
div[data-testid="column"]{
  background: var(--glass);
  border: 1px solid var(--line);
  border-radius: 20px;
  padding: 20px 22px !important;
  backdrop-filter: blur(16px);
  transition: transform .2s ease, background .2s ease;
}
div[data-testid="column"]:hover{ background: var(--glass-strong); transform: translateY(-2px); }

hr, [data-testid="stDivider"]{ border-color: var(--line) !important; opacity: 1 !important; }

/* Buttons — gradient, glowing */
.stButton>button, .stDownloadButton>button{
  background: linear-gradient(135deg, var(--violet), var(--cyan)) !important;
  color:#0a0e14 !important; border:none !important; border-radius:11px !important;
  font-weight:600 !important; padding:0.55rem 1.2rem !important;
  box-shadow: 0 8px 22px -8px rgba(155,140,255,0.55);
  transition: filter 0.15s ease, transform 0.15s ease;
}
.stButton>button:hover{ filter: brightness(1.1); transform: translateY(-1px); }
.stButton>button p{ color:#0a0e14 !important; font-weight:600 !important; }

/* Inputs, selects, textareas, number inputs */
.stTextInput input, .stTextArea textarea, .stNumberInput input,
[data-baseweb="select"] > div, [data-baseweb="input"] > div{
  background: rgba(255,255,255,0.045) !important; color: var(--text) !important;
  border: 1px solid var(--line) !important; border-radius: 11px !important;
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder{ color: var(--text-faint) !important; }

/* Radio / checkbox */
[data-testid="stCheckbox"] label, [data-testid="stRadio"] label{ color: var(--text-dim) !important; }
[data-testid="stCheckbox"] span[data-baseweb="checkbox"] > div{
  background: rgba(255,255,255,0.045) !important; border-color: var(--line) !important;
}

/* Sliders */
[data-testid="stSlider"] div[role="slider"]{
  background: linear-gradient(135deg, var(--violet), var(--cyan)) !important;
  box-shadow: 0 0 0 5px rgba(155,140,255,0.16) !important; border: none !important;
}
[data-testid="stTickBar"]{ background: rgba(255,255,255,0.06) !important; }
[data-testid="stThumbValue"]{ color: var(--cyan) !important; font-family:'JetBrains Mono', monospace !important; }

/* Alerts */
[data-testid="stAlertContentSuccess"]{ background: rgba(63,232,201,0.14) !important; color: var(--cyan) !important; border-radius: 12px !important; }
[data-testid="stAlertContentInfo"]{ background: rgba(155,140,255,0.14) !important; color:#d7d1ff !important; border-radius:12px !important; }
[data-testid="stAlertContentWarning"]{ background: rgba(255,187,84,0.14) !important; color: var(--amber) !important; border-radius:12px !important; }
[data-testid="stAlertContentError"]{ background: rgba(255,107,133,0.14) !important; color: var(--rose) !important; border-radius:12px !important; }

/* Expander */
[data-testid="stExpander"]{ background: var(--glass) !important; border:1px solid var(--line) !important; border-radius: 14px !important; backdrop-filter: blur(14px); }

[data-testid="stMetricValue"]{ font-family:'JetBrains Mono', monospace !important; color: var(--cyan) !important; }

::-webkit-scrollbar{ width:10px; height:10px; }
::-webkit-scrollbar-thumb{ background: rgba(255,255,255,0.12); border-radius:8px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_item_model():
    if not os.path.exists(MODEL_PATH):
        st.error("Model not found. Run `python src/generate_data.py` then `python src/train_model.py` first.")
        st.stop()
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["items"]


@st.cache_resource
def load_nlp_model():
    return load_or_train()


@st.cache_resource
def load_anomaly_detector():
    return AnomalyDetector()


st.title("🎒 AI-Powered Intelligent Bag — Software Simulation")
st.caption("No hardware required. RFID tags, GPS, and Bluetooth are simulated so the AI logic can be demoed end-to-end.")

pipeline, ITEMS = load_item_model()
nlp_clf = load_nlp_model()
anomaly = load_anomaly_detector()

if "bag" not in st.session_state:
    st.session_state.bag = BagState()
if "notif" not in st.session_state:
    st.session_state.notif = NotificationCenter()
if "lock" not in st.session_state:
    st.session_state.lock = SecurityLock()

col_left, col_right = st.columns([1, 1])

# ---------------------------------------------------------------- #
# STEP 1: NLP — describe today's plan in plain English
# ---------------------------------------------------------------- #
with col_left:
    st.header("1️⃣ Tell the AI about today")
    default_text = "I have my final year project presentation today and it might rain."

    input_mode = st.radio("How do you want to tell the AI?", ["Type it", "Speak it 🎤"], horizontal=True)

    if input_mode == "Speak it 🎤":
        audio_value = st.audio_input("Record your plan for today")
        if audio_value is not None:
            with st.spinner("Transcribing..."):
                result = transcribe_audio(audio_value.read())
            if result["success"]:
                st.session_state.voice_text = result["text"]
                st.success(f"Heard: \"{result['text']}\"")
            else:
                st.error(result["error"])
        user_text = st.text_area(
            "Transcribed text (edit if needed):",
            value=st.session_state.get("voice_text", default_text),
            height=90,
        )
    else:
        user_text = st.text_area("Describe your day (used by the NLP intent module):", value=default_text, height=90)

    use_ai = st.checkbox(
        "✨ Use real AI API (Grok, falls back to Gemini, then offline model)",
        value=False,
        help="Requires API keys configured in src/api_keys.json or environment "
             "variables. If every key/provider fails or none are configured, "
             "this automatically falls back to the local offline model below.",
    )

    day = st.selectbox("Day of week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], index=3)
    hour = st.slider("Hour you plan to leave", 5, 22, 8)

    if st.button("Analyze with NLP + ML", type="primary"):
        with st.spinner("Understanding your day..."):
            nlp_result = parse_schedule_text_hybrid(user_text, nlp_clf, use_ai=use_ai)
        st.session_state.nlp_result = nlp_result
        if use_ai:
            if nlp_result["source"] == "local":
                st.info("API keys unavailable/exhausted — used the local offline model instead.")
            else:
                st.info(f"Understood using **{nlp_result['source'].title()}** API.")

        pred_input = pd.DataFrame([{"day_of_week": day, "activity": nlp_result["activity"], "hour": hour}])
        pred = pipeline.predict(pred_input)[0]
        required = [item for item, flag in zip(ITEMS, pred) if flag == 1]
        required = sorted(set(required) | set(nlp_result["extra_items"]))
        st.session_state.required_items = required

    if "nlp_result" in st.session_state:
        r = st.session_state.nlp_result
        st.success(f"Detected activity: **{r['activity']}** (confidence {r['confidence']*100:.1f}%)")
        if r["extra_items"]:
            st.info("NLP also detected extra items from your text: " + ", ".join(r["extra_items"]))

    # ---- "Why did AI suggest this?" explainability (image 1) ----
    if "required_items" in st.session_state:
        with st.expander("🧠 Why did AI suggest these items?"):
            for item in st.session_state.required_items:
                freq_pct = int(anomaly.item_freq.get(item, 0) * 100)
                label = ITEM_LABELS.get(item, item)
                st.write(
                    f"**{label}** — because it's **{day}** and your plan is "
                    f"\"{st.session_state.nlp_result['activity']}\" "
                    f"(you carry this on ~{freq_pct}% of similar days). Not a black box!"
                )

# ---------------------------------------------------------------- #
# STEP 2: Bag simulator — simulate RFID packing
# ---------------------------------------------------------------- #
with col_right:
    st.header("2️⃣ Simulate packing the bag")
    if "required_items" not in st.session_state:
        st.write("Run the analysis on the left first to see your required items.")
    else:
        st.write("Check the items you actually packed (simulates RFID tag detection):")
        for item in st.session_state.required_items:
            label = ITEM_LABELS.get(item, item)
            checked = st.checkbox(label, value=True, key=f"chk_{item}")
            st.session_state.bag.set_item(item, checked)

    st.divider()
    st.subheader("🔋 Power bank / charging")
    bag_battery = st.slider("Bag power bank level (%)", 0, 100, 72)
    phone_battery = st.slider("Phone battery level (%)", 0, 100, 18)
    st.session_state.bag.battery_percent = bag_battery

    st.divider()
    st.subheader("🏋️ Weight & Posture Guard")
    body_weight = st.slider("Your body weight (kg)", 25, 100, 55)

# ---------------------------------------------------------------- #
# STEP 3: Location / anti-loss / forgot-bag simulation
# ---------------------------------------------------------------- #
st.header("3️⃣ Simulate location (anti-loss / \"forgot your bag\")")
loc_col1, loc_col2 = st.columns(2)
with loc_col1:
    st.write("Phone position (0,0 = home)")
    phone_x = st.slider("Phone X", -50, 50, 0, key="px")
    phone_y = st.slider("Phone Y", -50, 50, 0, key="py")
with loc_col2:
    st.write("Bag position (0,0 = home)")
    bag_x = st.slider("Bag X", -50, 50, 0, key="bx")
    bag_y = st.slider("Bag Y", -50, 50, 0, key="by")

# ---------------------------------------------------------------- #
# Security — fingerprint lock, lockdown, backup PIN, theft check
# ---------------------------------------------------------------- #
st.header("🔐 Security — Lock the Bag")
sec_col1, sec_col2 = st.columns(2)
with sec_col1:
    st.write("**Fingerprint lock**")
    fp_choice = st.selectbox("Simulate a fingerprint scan", ["OWNER", "PARENT", "STRANGER"])
    if st.button("Scan fingerprint"):
        result = st.session_state.lock.try_fingerprint(fp_choice)
        (st.success if result["unlocked"] else st.error)(result["message"])

    if st.session_state.lock.locked_down:
        st.warning("Bag is currently in lockdown.")
        pin_try = st.text_input("Enter backup 4-digit PIN", max_chars=4, type="password")
        if st.button("Unlock with PIN"):
            r = st.session_state.lock.try_backup_pin(pin_try)
            (st.success if r["unlocked"] else st.error)(r["message"])

with sec_col2:
    st.write("**Smart theft check** (reuses the phone↔bag distance logic)")
    bag_opened = st.checkbox("Someone opened the bag right now", value=False)
    theft_result = SecurityLock.theft_check(Point(phone_x, phone_y), Point(bag_x, bag_y), bag_opened)
    if theft_result["suspicious"]:
        st.error(theft_result["message"])
    elif bag_opened:
        st.info(theft_result["message"])

# ---------------------------------------------------------------- #
# STEP 4: Temperature-sensitive item monitoring (food / medicine)
# ---------------------------------------------------------------- #
st.header("4️⃣ Simulate item temperature monitoring")
st.write(
    "If you're carrying something temperature-sensitive (food, medicine, etc.), "
    "simulate the bag's internal temperature sensor here."
)
temp_col1, temp_col2 = st.columns(2)
with temp_col1:
    item_options = {key: rng.label for key, rng in ITEM_TEMP_RANGES.items()}
    selected_item_key = st.selectbox(
        "Item in your bag",
        options=list(item_options.keys()),
        format_func=lambda k: item_options[k],
    )
    rng = ITEM_TEMP_RANGES[selected_item_key]
    st.caption(f"Required safe range: {rng.min_c}C to {rng.max_c}C — {rng.note}")
with temp_col2:
    current_temp = st.slider(
        "Simulated current temperature inside bag (°C)",
        -30.0, 40.0, float(rng.min_c), step=0.5,
    )

# ---------------------------------------------------------------- #
# Live Weather-Smart Packing
# ---------------------------------------------------------------- #
st.header("🌦️ Live Weather-Smart Packing")
weather_mode = st.radio("Weather source", ["Simulate manually", "Fetch live (Open-Meteo, needs internet)"], horizontal=True)
if weather_mode == "Fetch live (Open-Meteo, needs internet)":
    wlat = st.number_input("Latitude", value=12.9716, format="%.4f")
    wlon = st.number_input("Longitude", value=77.5946, format="%.4f")
    if st.button("Fetch live weather"):
        try:
            st.session_state.weather = fetch_weather(wlat, wlon)
        except Exception as e:
            st.error(f"Couldn't reach Open-Meteo ({e}). Falling back to manual simulation below.")
else:
    wcond = st.selectbox("Condition", ["Clear", "Rain", "Drizzle", "Thunderstorm", "Cloudy"])
    wtemp = st.slider("Temperature (°C)", -5, 45, 27)
    st.session_state.weather = simulate_weather(wcond, wtemp)

if "weather" in st.session_state:
    for tip in weather_recommendations(st.session_state.weather):
        st.info("☂️ " + tip)

# ---------------------------------------------------------------- #
# Safety SOS / Fall Detector
# ---------------------------------------------------------------- #
st.header("🚨 Safety SOS / Fall Detector")
st.caption("Simulates an accelerometer stream: normal motion, then a sudden impact, then stillness.")
simulate_fall = st.checkbox("Simulate a fall event", value=False)
if simulate_fall:
    accel_stream = [(0, 1.0), (1, 1.0), (2, 1.1), (3, 3.4), (4, 0.05), (5, 0.05), (6, 0.05), (7, 0.05)]
else:
    accel_stream = [(0, 1.0), (1, 1.0), (2, 0.9), (3, 1.0), (4, 1.1), (5, 1.0)]
fall_result = detect_fall(accel_stream)
if fall_result["fall_detected"]:
    st.error(sos_message())
else:
    st.info("No fall pattern detected — motion looks normal.")

# ---------------------------------------------------------------- #
# "Ask My Bag" AI Assistant
# ---------------------------------------------------------------- #
st.header("💬 Ask My Bag")
ask_use_ai = st.checkbox("Use real AI API for chat (falls back offline)", value=False, key="ask_ai")
user_question = st.text_input("Ask your bag a question", placeholder="Do I need my umbrella today?")
if st.button("Ask") and user_question:
    ctx = {
        "required_items": st.session_state.get("required_items", []),
        "missing_items": st.session_state.bag.missing_items(st.session_state.get("required_items", [])),
        "weather": st.session_state.get("weather", {}).get("condition", ""),
        "activity": st.session_state.get("nlp_result", {}).get("activity", ""),
        "day_of_week": day,
    }
    resp = ask_bag(user_question, ctx, use_ai=ask_use_ai)
    st.success(f"🎒 {resp['answer']}")
    st.caption(f"(source: {resp['source']})")

# ---------------------------------------------------------------- #
# Run all checks and show alerts
# ---------------------------------------------------------------- #
if st.button("🔍 Run AI checks now"):
    st.session_state.notif.clear()
    nc = st.session_state.notif

    if "required_items" in st.session_state:
        missing = st.session_state.bag.missing_items(st.session_state.required_items)
        nc.missing_items_alert(missing)

        # Feature 1 + 4: unusual packing alert with adaptive learning
        packed = {i: 1 for i in st.session_state.required_items if st.session_state.bag.is_present(i)}
        unusual = anomaly.unusual_missing_items(packed, day, st.session_state.nlp_result["activity"])
        st.session_state.unusual_flags = unusual
        for flag in unusual:
            nc.add("warning", flag["reason"])

        # Feature 3: weight & posture guard
        weight_result = check_weight(
            {i: st.session_state.bag.is_present(i) for i in st.session_state.required_items},
            body_weight,
        )
        st.session_state.weight_result = weight_result
        if weight_result["overloaded"]:
            suggest = ", ".join(s.replace("_", " ") for s in weight_result["suggest_remove"])
            nc.add("warning", f"Bag is heavy: {weight_result['total_weight_kg']}kg (safe limit ~{weight_result['safe_limit_kg']}kg). Consider removing: {suggest}.")

    nc.battery_alert(bag_battery, phone_battery)

    phone_pt, bag_pt = Point(phone_x, phone_y), Point(bag_x, bag_y)
    if leaving_without_bag(phone_pt, bag_pt):
        nc.forgot_bag_alert()
    elif bag_disconnected(phone_pt, bag_pt):
        nc.anti_loss_alert()

    # Feature 9: unusual movement / theft alert (bag moved while far from phone)
    prev_bag_pt = st.session_state.get("prev_bag_point", bag_pt)
    if suspicious_movement(prev_bag_pt, bag_pt, phone_pt):
        nc.theft_alert()
    st.session_state.prev_bag_point = bag_pt

    temp_result = check_temperature(selected_item_key, current_temp)
    if temp_result["status"] == "alert":
        nc.add("warning", temp_result["message"])
    else:
        nc.add("info", temp_result["message"])

    st.session_state.checked = True

st.header("🔔 AI Notifications")
if st.session_state.notif.alerts:
    for severity, message in st.session_state.notif.as_list():
        if severity == "critical":
            st.error(message)
        elif severity == "warning":
            st.warning(message)
        else:
            st.info(message)
else:
    st.write("No alerts yet — run the checks above.")

if st.session_state.get("unusual_flags"):
    st.subheader("🧠 Learns From You Over Time")
    st.caption("Dismiss a suggestion 3 times for the same day and the AI stops flagging it — alert fatigue reduction.")
    for flag in st.session_state.unusual_flags:
        label = flag["item"].replace("_", " ")
        if st.button(f"Dismiss '{label}' suggestion (not needed today)", key=f"dismiss_{flag['item']}"):
            anomaly.record_dismissal(flag["item"], day)
            st.success(f"Got it — the AI is learning and will suggest '{label}' less on {day}s.")

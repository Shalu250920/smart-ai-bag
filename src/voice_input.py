"""
voice_input.py
---------------
Converts recorded speech (from the browser mic, via Streamlit's
st.audio_input widget) into text, so the user can speak their plan
for the day instead of typing it.

The transcribed text is then passed into the *same*
parse_schedule_text() function already used for the typed text box
-- so the NLP/ML logic underneath is completely unchanged. Only the
way the text arrives is different.

Uses Google's free Web Speech API via the `speech_recognition`
library. This requires an internet connection (same as most free
speech-to-text options). If no internet is available, an error
message is returned instead of crashing the app, so the typed text
box can always be used as a fallback.
"""
import io

import speech_recognition as sr


def transcribe_audio(audio_bytes: bytes) -> dict:
    """
    Takes raw audio bytes (WAV format, as produced by Streamlit's
    st.audio_input widget) and returns a dict with either the
    transcribed text or an error message.
    """
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data)
        return {"success": True, "text": text, "error": None}
    except sr.UnknownValueError:
        return {"success": False, "text": None, "error": "Could not understand the audio. Please try speaking clearly."}
    except sr.RequestError:
        return {"success": False, "text": None, "error": "Speech recognition service unavailable (needs internet). Please type instead."}
    except Exception as e:  # noqa: BLE001 - surface any unexpected error to the UI instead of crashing
        return {"success": False, "text": None, "error": f"Could not process audio: {e}"}

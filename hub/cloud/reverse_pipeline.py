"""
reverse_pipeline.py
===================
Reverse Translation Pipeline — Role 1A (Mbuso Moteke 240728599)
Wearable AI Audio Translator

Translates ENGLISH speech → SPANISH audio (or any target language)

This is the reverse of pipeline.py:
    pipeline.py:         Spanish/SA Language → English
    reverse_pipeline.py: English → Spanish/SA Language

Use cases:
- English-speaking doctor speaks to Spanish-speaking patient
- English teacher communicates with SA language students
- Two-way conversation mode (combine with pipeline.py)

Usage:
    python hub/cloud/reverse_pipeline.py --demo
    python hub/cloud/reverse_pipeline.py --demo --target af
    python hub/cloud/reverse_pipeline.py audio.wav
    python hub/cloud/reverse_pipeline.py audio.wav --target zu

Target language codes:
    es  = Spanish (default)
    af  = Afrikaans
    zu  = isiZulu
    xh  = isiXhosa
    st  = Sesotho
    nso = Sepedi
"""

import os
import sys
import time
import argparse
import requests
from io import BytesIO
from dotenv import load_dotenv

load_dotenv("hub/cloud/.env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_TRANSLATE_API_KEY") or os.getenv("GOOGLE_API_KEY")
TRANSLATE_URL  = "https://translation.googleapis.com/language/translate/v2"

# ── target language display names ─────────────────────────────────────────
LANG_NAMES = {
    "es":  "Spanish",
    "af":  "Afrikaans",
    "zu":  "isiZulu",
    "xh":  "isiXhosa",
    "st":  "Sesotho",
    "nso": "Sepedi",
}

# ── demo sentences (English) ───────────────────────────────────────────────
DEMO_SENTENCES = {
    "es": "Good morning, how are you feeling today?",
    "af": "Good morning, how are you feeling today?",
    "zu": "Hello, I need help at the hospital.",
    "xh": "Where is the nearest school?",
    "st": "Thank you very much for your help.",
}


# ══════════════════════════════════════════════════════════════════════════
# STAGE 1 — SPEECH TO TEXT (English)
# ══════════════════════════════════════════════════════════════════════════
def english_to_text(audio_path, use_api=True):
    """
    Transcribe English audio to text.
    Source language is always English (en).
    Returns (text, elapsed_seconds, method)
    """
    t0 = time.perf_counter()

    if use_api and OPENAI_API_KEY:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)
            with open(audio_path, "rb") as f:
                resp = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    language="en",          # always English source
                    response_format="text"
                )
            return resp.strip(), round(time.perf_counter()-t0, 3), "whisper-api"
        except Exception as e:
            print(f"  [STT] Whisper API failed ({e}) — using local model")

    # Local fallback
    try:
        import whisper
        model = whisper.load_model("tiny")
        result = model.transcribe(audio_path, language="en")
        return result["text"].strip(), round(time.perf_counter()-t0, 3), "whisper-tiny"
    except Exception as e:
        raise RuntimeError(f"STT failed: {e}")


# ══════════════════════════════════════════════════════════════════════════
# STAGE 2 — TRANSLATION (English → Target Language)
# ══════════════════════════════════════════════════════════════════════════
def translate_to_target(text, target_lang="es"):
    """
    Translate English text to the target language.
    Returns (translated_text, elapsed_seconds)
    """
    t0 = time.perf_counter()

    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_TRANSLATE_API_KEY not found in hub/cloud/.env")

    r = requests.post(
        TRANSLATE_URL,
        params={"key": GOOGLE_API_KEY},
        json={"q": text, "source": "en", "target": target_lang},
        verify=False
    )
    data = r.json()

    if "data" not in data:
        raise RuntimeError(f"Google Translate error: {data}")

    translation = data["data"]["translations"][0]["translatedText"]
    return translation, round(time.perf_counter()-t0, 3)


# ══════════════════════════════════════════════════════════════════════════
# STAGE 3 — TEXT TO SPEECH (Target Language)
# ══════════════════════════════════════════════════════════════════════════
def speak_in_target(text, target_lang="es",
                    output_path="hub/cloud/reverse_output.mp3",
                    play=True, offline=False):
    """
    Convert target language text to speech.
    Uses gTTS with the target language code.
    Falls back to pyttsx3 (English only) if offline.
    Returns (elapsed_seconds, method)
    """
    t0 = time.perf_counter()

    if not offline:
        try:
            from gtts import gTTS

            # gTTS language code mapping
            # gTTS uses slightly different codes for some languages
            gtts_lang_map = {
                "es":  "es",
                "af":  "af",
                "zu":  "zu",
                "xh":  "xh",    # isiXhosa — may fall back to English on some gTTS versions
                "st":  "st",    # Sesotho
                "nso": "af",    # Sepedi not in gTTS — use Afrikaans as closest
            }
            gtts_code = gtts_lang_map.get(target_lang, "es")

            tts = gTTS(text=text, lang=gtts_code, slow=False)
            tts.save(output_path)
            elapsed = round(time.perf_counter()-t0, 3)

            if play:
                _play(output_path)

            return elapsed, f"gtts-{gtts_code}"

        except Exception as e:
            print(f"  [TTS] gTTS failed ({e}) — falling back to pyttsx3")

    # Offline fallback — pyttsx3 speaks in English voice
    # (pyttsx3 espeak on Pi does not support SA languages natively)
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        wav_path = output_path.replace(".mp3", ".wav")
        engine.save_to_file(text, wav_path)
        engine.runAndWait()
        elapsed = round(time.perf_counter()-t0, 3)
        if play:
            _play(wav_path)
        return elapsed, "pyttsx3-fallback"
    except Exception as e:
        raise RuntimeError(f"TTS failed: {e}")


def _play(filepath):
    import platform
    system = platform.system()
    try:
        if system == "Windows":
            os.system(f'start /wait "" "{filepath}"')
        elif system == "Linux":
            if filepath.endswith(".wav"):
                os.system(f"aplay -q {filepath}")
            else:
                os.system(f"mpg321 -q {filepath}")
        elif system == "Darwin":
            os.system(f"afplay {filepath}")
    except Exception:
        print(f"  [TTS] Audio saved at: {filepath}")


# ══════════════════════════════════════════════════════════════════════════
# FULL REVERSE PIPELINE
# ══════════════════════════════════════════════════════════════════════════
def run_reverse_pipeline(audio_path=None, demo_text=None,
                          target_lang="es", use_whisper_api=True,
                          offline_mode=False, play_audio=True):
    """
    Full reverse pipeline: English speech → target language audio

    audio_path: path to English WAV file
    demo_text:  English text to use instead of audio (skips STT)
    target_lang: output language code (default: es)
    """
    lang_name = LANG_NAMES.get(target_lang, target_lang.upper())

    print("=" * 70)
    print("  WEARABLE AI AUDIO TRANSLATOR — REVERSE PIPELINE")
    print("=" * 70)
    print(f"  Direction: English → {lang_name}")
    print()

    stage_times = {}

    # ── Stage 1: English STT ──────────────────────────────────────────────
    if demo_text:
        print(f"  [DEMO MODE] Using fixed English text")
        english_text = demo_text
        stage_times["stt"] = 0.0
        stt_method = "demo-skip"
        print(f"  English input: \"{english_text}\"")
    else:
        if not audio_path or not os.path.exists(audio_path):
            print(f"  ERROR: Audio file not found: {audio_path}")
            print(f"  Run with --demo to test without a file.")
            return None

        print(f"  [1/3] Speech-to-Text  (English → text)")
        english_text, stt_t, stt_method = english_to_text(
            audio_path, use_api=use_whisper_api and not offline_mode
        )
        stage_times["stt"] = stt_t
        print(f"        Method:  {stt_method}")
        print(f"        Time:    {stt_t:.2f}s")
        print(f"        English: \"{english_text}\"")

    # ── Stage 2: Translation ──────────────────────────────────────────────
    print(f"\n  [2/3] Translation  (English → {lang_name})")
    translated_text, trans_t = translate_to_target(english_text, target_lang)
    stage_times["translation"] = trans_t
    print(f"        Time:       {trans_t:.2f}s")
    print(f"        {lang_name}: \"{translated_text}\"")

    # ── Stage 3: TTS in target language ───────────────────────────────────
    print(f"\n  [3/3] Text-to-Speech  ({lang_name})")
    tts_t, tts_method = speak_in_target(
        translated_text,
        target_lang=target_lang,
        offline=offline_mode,
        play=play_audio
    )
    stage_times["tts"] = tts_t
    print(f"        Method: {tts_method}")
    print(f"        Time:   {tts_t:.2f}s")

    # ── Summary ───────────────────────────────────────────────────────────
    total_time = sum(stage_times.values())
    target     = 1.5 if offline_mode else 2.5
    status     = "PASS" if total_time <= target else "OVER TARGET"

    print()
    print("=" * 70)
    print("  REVERSE PIPELINE SUMMARY")
    print("=" * 70)
    print(f"  English:          \"{english_text}\"")
    print(f"  {lang_name:<16}  \"{translated_text}\"")
    print(f"  ─────────────────────────────────────────────")
    print(f"  STT time:         {stage_times['stt']:.2f}s")
    print(f"  Translation time: {stage_times['translation']:.2f}s")
    print(f"  TTS time:         {stage_times['tts']:.2f}s")
    print(f"  ─────────────────────────────────────────────")
    print(f"  TOTAL TIME:       {total_time:.2f}s   (target: <{target}s)   [{status}]")
    print("=" * 70)

    return {
        "english_text":    english_text,
        "translated_text": translated_text,
        "target_lang":     target_lang,
        "stage_times":     stage_times,
        "total_time":      total_time,
        "stt_method":      stt_method,
        "tts_method":      tts_method,
        "status":          status,
    }


# ══════════════════════════════════════════════════════════════════════════
# TWO-WAY CONVERSATION MODE
# ══════════════════════════════════════════════════════════════════════════
def two_way_demo(target_lang="es"):
    """
    Demonstrates a two-way conversation:
    - pipeline.py direction:         Spanish → English
    - reverse_pipeline.py direction: English → Spanish
    Shows how both pipelines work together for full two-way translation.
    """
    lang_name = LANG_NAMES.get(target_lang, target_lang.upper())

    print("=" * 70)
    print("  TWO-WAY CONVERSATION DEMO")
    print(f"  {lang_name} ↔ English")
    print("=" * 70)

    conversations = {
        "es": [
            ("es", "Hola, necesito ayuda.",           "Hello, I need help."),
            ("en", "Of course! What do you need?",    "¡Por supuesto! ¿Qué necesitas?"),
            ("es", "¿Dónde está el hospital?",        "Where is the hospital?"),
            ("en", "The hospital is two blocks away.", "El hospital está a dos cuadras."),
        ],
        "af": [
            ("af", "Goeie môre, hoe gaan dit?",       "Good morning, how are you?"),
            ("en", "I am well, thank you!",            "Ek is goed, dankie!"),
            ("af", "Ek het hulp nodig.",               "I need help."),
            ("en", "Of course, how can I help you?",   "Natuurlik, hoe kan ek jou help?"),
        ],
        "zu": [
            ("zu", "Sawubona, ngicela usizo.",         "Hello, please help me."),
            ("en", "Hello! What do you need?",         "Sawubona! Udinga ini?"),
            ("zu", "Ngidinga udokotela.",              "I need a doctor."),
            ("en", "I will call the doctor right away.", "Ngizobiza udokotela manje."),
        ],
    }

    pairs = conversations.get(target_lang, conversations["es"])

    for i, (direction, source, expected) in enumerate(pairs, 1):
        print(f"\n  [{i}] {'→ English' if direction != 'en' else f'→ {lang_name}'}")
        if direction == "en":
            # English → target language
            translated, t = translate_to_target(source, target_lang)
            print(f"  English:    \"{source}\"")
            print(f"  {lang_name:<10}  \"{translated}\"")
            print(f"  Expected:   \"{expected}\"")
            print(f"  Time: {t:.2f}s")
        else:
            # Target language → English
            translated, t = translate_to_target(source, "en")
            print(f"  {lang_name:<10}  \"{source}\"")
            print(f"  English:    \"{translated}\"")
            print(f"  Expected:   \"{expected}\"")
            print(f"  Time: {t:.2f}s")

    print("\n  Two-way demo complete.")


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wearable AI Audio Translator — Reverse Pipeline (English → Target Language)"
    )
    parser.add_argument("audio_file", nargs="?", default=None,
        help="Path to English audio file to translate")
    parser.add_argument("--target", default="es",
        help="Target language ISO code (default: es). Options: es, af, zu, xh, st, nso")
    parser.add_argument("--demo", action="store_true",
        help="Run with built-in English demo sentence (no audio file needed)")
    parser.add_argument("--two-way", action="store_true",
        help="Run two-way conversation demo showing both directions")
    parser.add_argument("--no-api", action="store_true",
        help="Force local Whisper tiny instead of Whisper API")
    parser.add_argument("--offline", action="store_true",
        help="Force fully offline mode (no internet)")
    parser.add_argument("--no-play", action="store_true",
        help="Do not play audio output")

    args = parser.parse_args()

    if args.two_way:
        two_way_demo(target_lang=args.target)

    elif args.demo:
        demo_text = DEMO_SENTENCES.get(args.target, DEMO_SENTENCES["es"])
        run_reverse_pipeline(
            demo_text=demo_text,
            target_lang=args.target,
            use_whisper_api=not args.no_api,
            offline_mode=args.offline,
            play_audio=not args.no_play,
        )

    else:
        run_reverse_pipeline(
            audio_path=args.audio_file,
            target_lang=args.target,
            use_whisper_api=not args.no_api,
            offline_mode=args.offline,
            play_audio=not args.no_play,
        )

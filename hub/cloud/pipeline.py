"""
pipeline.py
===========
The main cloud pipeline for the Wearable AI Audio Translator (Role 1A).

Chains together:
  1. Speech-to-Text   (Whisper API, with local Whisper tiny fallback)
  2. Translation       (Google Translate REST API)
  3. Text-to-Speech    (gTTS, with pyttsx3 offline fallback)

Usage:
    python hub/cloud/pipeline.py path/to/audio.wav --lang es

If no audio file is given, it runs in DEMO mode using a built-in test sentence
so you can verify the pipeline works end-to-end without recorded audio yet.
"""

import os
import sys
import time
import argparse
import requests
from io import BytesIO
from dotenv import load_dotenv
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ── load API keys ───────────────────────────────────────────────────────────
load_dotenv("hub/cloud/.env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_TRANSLATE_API_KEY") or os.getenv("GOOGLE_API_KEY")

GOOGLE_TRANSLATE_URL = "https://translation.googleapis.com/language/translate/v2"


# ══════════════════════════════════════════════════════════════════════════
# STAGE 1 — SPEECH TO TEXT
# ══════════════════════════════════════════════════════════════════════════
def speech_to_text(audio_path, lang="es", use_api=True):
    """
    Transcribe audio to text.
    Tries Whisper API first (if use_api=True and key is set).
    Falls back to local Whisper tiny model if API fails or is disabled.
    Returns (transcription_text, elapsed_seconds, method_used)
    """
    t0 = time.perf_counter()

    if use_api and OPENAI_API_KEY:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)
            with open(audio_path, "rb") as f:
                response = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    language=lang,
                    response_format="text"
                )
            elapsed = time.perf_counter() - t0
            return response.strip(), elapsed, "whisper-api"
        except Exception as e:
            print(f"  [STT] Whisper API failed ({e}) — falling back to local model")

    # ── local Whisper tiny fallback (also used when use_api=False) ─────────
    try:
        import whisper
        model = whisper.load_model("tiny")
        result = model.transcribe(audio_path, language=lang)
        elapsed = time.perf_counter() - t0
        return result["text"].strip(), elapsed, "whisper-tiny-local"
    except Exception as e:
        raise RuntimeError(f"Both Whisper API and local fallback failed: {e}")


# ══════════════════════════════════════════════════════════════════════════
# STAGE 2 — TRANSLATION
# ══════════════════════════════════════════════════════════════════════════
def translate_text(text, source_lang="es", target_lang="en"):
    """
    Translate text using the Google Translate REST API directly
    (avoids the google-cloud-translate library's credential issues).
    Returns (translated_text, elapsed_seconds)
    """
    t0 = time.perf_counter()

    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_TRANSLATE_API_KEY / GOOGLE_API_KEY not found in hub/cloud/.env")

    r = requests.post(
    GOOGLE_TRANSLATE_URL,
    params={"key": GOOGLE_API_KEY},
    json={"q": text, "source": source_lang, "target": target_lang},
    verify=False
    )
    data = r.json()

    if "data" not in data:
        raise RuntimeError(f"Google Translate API error: {data}")

    translation = data["data"]["translations"][0]["translatedText"]
    elapsed = time.perf_counter() - t0
    return translation, elapsed


# ══════════════════════════════════════════════════════════════════════════
# STAGE 3 — TEXT TO SPEECH
# ══════════════════════════════════════════════════════════════════════════
def text_to_speech(text, output_path="hub/cloud/output_audio.mp3", offline=False, play=True):
    """
    Convert English text to speech.
    Primary: gTTS (natural voice, requires internet)
    Fallback: pyttsx3 (robotic voice, fully offline)
    Returns (elapsed_seconds, method_used)
    """
    t0 = time.perf_counter()

    if not offline:
        try:
            from gtts import gTTS
            tts = gTTS(text=text, lang="en", slow=False)
            tts.save(output_path)
            elapsed = time.perf_counter() - t0

            if play:
                _play_audio(output_path)

            return elapsed, "gtts"
        except Exception as e:
            print(f"  [TTS] gTTS failed ({e}) — falling back to pyttsx3 (offline)")

    # ── offline fallback ────────────────────────────────────────────────────
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        wav_path = output_path.replace(".mp3", ".wav")
        engine.save_to_file(text, wav_path)
        engine.runAndWait()
        elapsed = time.perf_counter() - t0

        if play:
            _play_audio(wav_path)

        return elapsed, "pyttsx3"
    except Exception as e:
        raise RuntimeError(f"Both gTTS and pyttsx3 failed: {e}")


def _play_audio(filepath):
    """Play an audio file using the platform's default player."""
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
        print(f"  [TTS] Could not auto-play. Audio saved at: {filepath}")


# ══════════════════════════════════════════════════════════════════════════
# FULL PIPELINE
# ══════════════════════════════════════════════════════════════════════════
def run_pipeline(audio_path=None, source_lang="es", demo_text=None,
                  use_whisper_api=True, offline_mode=False, play_audio=True):
    """
    Runs the full cloud pipeline: STT -> Translation -> TTS

    If audio_path is given, transcribes that file.
    If demo_text is given instead, skips STT and uses the text directly
    (useful for testing translation + TTS without recorded audio).
    """
    print("=" * 70)
    print("  WEARABLE AI AUDIO TRANSLATOR — CLOUD PIPELINE")
    print("=" * 70)

    stage_times = {}

    # ── Stage 1: STT ─────────────────────────────────────────────────────
    if demo_text:
        print(f"\n  [DEMO MODE] Using fixed source text (no audio file)")
        source_text = demo_text
        stage_times["stt"] = 0.0
        stt_method = "demo-text (skipped)"
        print(f"  Source text ({source_lang}): \"{source_text}\"")
    else:
        if not audio_path or not os.path.exists(audio_path):
            print(f"\n  ERROR: Audio file not found: {audio_path}")
            print(f"  Tip: run with --demo to test the pipeline without an audio file.")
            return None

        print(f"\n  [1/3] Speech-to-Text  ({'Whisper API' if use_whisper_api else 'Local Whisper'})")
        source_text, stt_time, stt_method = speech_to_text(
            audio_path, lang=source_lang, use_api=use_whisper_api and not offline_mode
        )
        stage_times["stt"] = stt_time
        print(f"        Method: {stt_method}")
        print(f"        Time:   {stt_time:.2f}s")
        print(f"        Text:   \"{source_text}\"")

    # ── Stage 2: Translation ────────────────────────────────────────────
    print(f"\n  [2/3] Translation  (Google Translate)")
    english_text, trans_time = translate_text(source_text, source_lang=source_lang)
    stage_times["translation"] = trans_time
    print(f"        Time:   {trans_time:.2f}s")
    print(f"        Text:   \"{english_text}\"")

    # ── Stage 3: TTS ─────────────────────────────────────────────────────
    print(f"\n  [3/3] Text-to-Speech  ({'pyttsx3 (offline)' if offline_mode else 'gTTS'})")
    tts_time, tts_method = text_to_speech(english_text, offline=offline_mode, play=play_audio)
    stage_times["tts"] = tts_time
    print(f"        Method: {tts_method}")
    print(f"        Time:   {tts_time:.2f}s")

    # ── Summary ──────────────────────────────────────────────────────────
    total_time = sum(stage_times.values())
    target = 1.5 if offline_mode else 2.5
    status = "PASS" if total_time <= target else "OVER TARGET"

    print("\n" + "=" * 70)
    print("  PIPELINE SUMMARY")
    print("=" * 70)
    print(f"  Source ({source_lang}): \"{source_text}\"")
    print(f"  English:        \"{english_text}\"")
    print(f"  ─────────────────────────────────────────────")
    print(f"  STT time:         {stage_times['stt']:.2f}s")
    print(f"  Translation time: {stage_times['translation']:.2f}s")
    print(f"  TTS time:         {stage_times['tts']:.2f}s")
    print(f"  ─────────────────────────────────────────────")
    print(f"  TOTAL TIME:       {total_time:.2f}s   (target: <{target}s)   [{status}]")
    print("=" * 70)

    return {
        "source_text": source_text,
        "english_text": english_text,
        "stage_times": stage_times,
        "total_time": total_time,
        "stt_method": stt_method,
        "tts_method": tts_method,
        "status": status,
    }


# ══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wearable AI Audio Translator — Cloud Pipeline")
    parser.add_argument("audio_file", nargs="?", default=None,
                         help="Path to audio file to translate (WAV, MP3, etc.)")
    parser.add_argument("--lang", default="es",
                         help="Source language ISO code (default: es for Spanish)")
    parser.add_argument("--demo", action="store_true",
                         help="Run in demo mode with a built-in test sentence (no audio needed)")
    parser.add_argument("--no-api", action="store_true",
                         help="Force local Whisper tiny model instead of the API")
    parser.add_argument("--offline", action="store_true",
                         help="Force fully offline mode (local Whisper + pyttsx3, no internet)")
    parser.add_argument("--no-play", action="store_true",
                         help="Don't auto-play the output audio")

    args = parser.parse_args()

    demo_sentences = {
        "es": "Hola, necesito ayuda en el hospital, por favor.",
        "af": "Goeie môre, hoe gaan dit met jou?",
        "zu": "Sawubona, ngicela usizo.",
        "xh": "Molo, ndifuna uncedo.",
        "st": "Lumela, ke hloka thuso.",
    }

    if args.demo:
        result = run_pipeline(
            demo_text=demo_sentences.get(args.lang, demo_sentences["es"]),
            source_lang=args.lang,
            use_whisper_api=not args.no_api,
            offline_mode=args.offline,
            play_audio=not args.no_play,
        )
    else:
        result = run_pipeline(
            audio_path=args.audio_file,
            source_lang=args.lang,
            use_whisper_api=not args.no_api,
            offline_mode=args.offline,
            play_audio=not args.no_play,
        )

    if result is None:
        sys.exit(1)
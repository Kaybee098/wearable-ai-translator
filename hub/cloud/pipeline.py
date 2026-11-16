import os
import sys
import time
import argparse
import requests
import subprocess
import threading
from pathlib import Path
from dotenv import load_dotenv
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import html

try:
    import sounddevice as sd
except ImportError:
    print("ERROR: sounddevice not installed. Run: pip install sounddevice")
    sys.exit(1)

# ── Directory & Path Setup ──────────────────────────────────────────────────
CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent.parent
EDGE_DIR = CURRENT_DIR.parent / "edge"
if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

# ── load API keys ───────────────────────────────────────────────────────────
for env_candidate in (CURRENT_DIR / ".env", ROOT_DIR / ".env"):
    if env_candidate.exists():
        load_dotenv(env_candidate)
        break

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_TRANSLATE_API_KEY") or os.getenv("GOOGLE_API_KEY")
GOOGLE_TRANSLATE_URL = "https://translation.googleapis.com/language/translate/v2"

# ── Piper Paths for Streaming ───────────────────────────────────────────────
PIPER_EXE = EDGE_DIR / "Voices" / "piper" / "piper.exe"
PIPER_MODEL = EDGE_DIR / "Voices" / "en_US-ryan-low.onnx"


# ══════════════════════════════════════════════════════════════════════════
# STAGE 1 — SPEECH TO TEXT
# ══════════════════════════════════════════════════════════════════════════
def speech_to_text(audio_path=None, lang="es", use_api=True, audio_file=None):
    t0 = time.perf_counter()

    if use_api and OPENAI_API_KEY:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)
            if audio_file is None:
                with open(audio_path, "rb") as f:
                    response = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=f,
                        language=lang,
                        response_format="text"
                    )
            else:
                audio_file.seek(0)
                response = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language=lang,
                    response_format="text"
                )
            elapsed = time.perf_counter() - t0
            return response.strip(), elapsed, "whisper-api"
        except Exception as e:
            print(f"  [STT] Whisper API failed ({e}) — falling back to local C++ model")

    # ── Local Whisper C++ Fallback ─────────────────────────────────────────
    try:
        if audio_file is None:
            from Transcriber.transcribe_engine import transcribe_audio
            text = transcribe_audio(audio_path)
        else:
            import numpy as np
            import wave
            from Transcriber.transcribe_engine import transcribe_array

            audio_file.seek(0)
            with wave.open(audio_file, "rb") as wav:
                pcm = np.frombuffer(
                    wav.readframes(wav.getnframes()), dtype="<i2"
                )
                sample_rate = wav.getframerate()
            text = transcribe_array(pcm.astype(np.float32) / 32768.0,
                                    sample_rate)
        elapsed = time.perf_counter() - t0
        return text.strip(), elapsed, "whisper-cpp-local"
    except Exception as e:
        raise RuntimeError(f"Both Whisper API and local fallback failed: {e}")


# ══════════════════════════════════════════════════════════════════════════
# STAGE 2 — TRANSLATION
# ══════════════════════════════════════════════════════════════════════════
def translate_text(text, source_lang="es", target_lang="en"):
    t0 = time.perf_counter()

    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_TRANSLATE_API_KEY / GOOGLE_API_KEY not found in .env")

    r = requests.post(
        GOOGLE_TRANSLATE_URL,
        params={"key": GOOGLE_API_KEY},
        json={"q": text, "source": source_lang, "target": target_lang},
        verify=False
    )
    data = r.json()

    if "data" not in data:
        raise RuntimeError(f"Google Translate API error: {data}")

    translation = html.unescape(data["data"]["translations"][0]["translatedText"])
    elapsed = time.perf_counter() - t0
    return translation, elapsed


# ══════════════════════════════════════════════════════════════════════════
# STAGE 3 — STREAMING TEXT TO SPEECH (PIPER)
# ══════════════════════════════════════════════════════════════════════════
def stream_text_to_speech(text: str, sample_rate: int = 16_000, device=None):
    """Synthesizes speech via Piper and streams 16-bit PCM bytes directly to speakers."""
    t0 = time.perf_counter()

    if not PIPER_EXE.exists() or not PIPER_MODEL.exists():
        raise RuntimeError(f"Piper binary ({PIPER_EXE}) or model ({PIPER_MODEL}) missing.")

    cmd = [
        str(PIPER_EXE),
        "--model", str(PIPER_MODEL),
        "--output-raw",
    ]

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

        def feed_text():
            try:
                if proc.stdin:
                    proc.stdin.write(text.encode("utf-8"))
                    proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass

        threading.Thread(target=feed_text, daemon=True).start()

        # Stream raw 16-bit mono PCM chunks straight to the speaker
        time_to_first_audio = None
        with sd.RawOutputStream(
            samplerate=sample_rate, channels=1, dtype="int16", device=device
        ) as stream:
            chunk_size = 1024
            while True:
                data = proc.stdout.read(chunk_size)
                if not data:
                    break
                if time_to_first_audio is None:
                    time_to_first_audio = time.perf_counter() - t0
                stream.write(data)

        proc.wait()
        if proc.returncode:
            raise RuntimeError(f"Piper exited with code {proc.returncode}.")
        if time_to_first_audio is None:
            raise RuntimeError("Piper produced no audio.")
        return time_to_first_audio, "piper-streamed"
    except Exception as exc:
        raise RuntimeError(f"Piper streaming playback failed: {exc}")


# ══════════════════════════════════════════════════════════════════════════
# FULL PIPELINE
# ══════════════════════════════════════════════════════════════════════════
def run_pipeline(audio_path=None, source_lang="es", demo_text=None,
                 use_whisper_api=True, offline_mode=False, play_audio=True,
                 output_device=None, audio_file=None):

    print("=" * 70)
    print("  WEARABLE AI AUDIO TRANSLATOR — CLOUD/STREAMING PIPELINE")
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
        if audio_file is None and (not audio_path or not os.path.exists(audio_path)):
            print(f"\n  ERROR: Audio file not found: {audio_path}")
            print(f"  Tip: run with --demo to test the pipeline without an audio file.")
            return None

        print(f"\n  [1/3] Speech-to-Text  ({'Whisper API' if use_whisper_api else 'Local Whisper'})")
        source_text, stt_time, stt_method = speech_to_text(
            audio_path,
            lang=source_lang,
            use_api=use_whisper_api and not offline_mode,
            audio_file=audio_file,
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

    # ── Stage 3: Streaming TTS ──────────────────────────────────────────
    print(f"\n  [3/3] Text-to-Speech  (Piper Direct Stream)")
    if play_audio and english_text.strip():
        tts_time, tts_method = stream_text_to_speech(
            english_text, device=output_device
        )
    else:
        tts_time, tts_method = 0.0, "playback-disabled"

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
    print(f"  English:         \"{english_text}\"")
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
                        help="Force local Whisper C++ model instead of the API")
    parser.add_argument("--offline", action="store_true",
                        help="Force fully offline mode")
    parser.add_argument("--no-play", action="store_true",
                        help="Don't play the synthesized audio")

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
        target_audio = args.audio_file
        if not target_audio:
            target_audio = str(EDGE_DIR / "Transcriber" / "test_audio1.wav")

        result = run_pipeline(
            audio_path=target_audio,
            source_lang=args.lang,
            use_whisper_api=not args.no_api,
            offline_mode=args.offline,
            play_audio=not args.no_play,
        )

    if result is None:
        sys.exit(1)
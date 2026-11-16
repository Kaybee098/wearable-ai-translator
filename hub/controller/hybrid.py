#!/usr/bin/env python3
"""Route captured audio between cloud and offline translation in one process.

Usage:
    python hub/controller/hybrid.py
    python hub/controller/hybrid.py --input-device 1 --output-device 2
"""
from __future__ import annotations

import argparse
import html
import queue
import os
import socket
import sys
import threading
import time
import wave
from io import BytesIO
from pathlib import Path

import sounddevice as sd
from dotenv import load_dotenv
import numpy as np

CONTROLLER_DIR = Path(__file__).resolve().parent
HUB_DIR = CONTROLLER_DIR.parent
REPO_ROOT = HUB_DIR.parent
CLOUD_DIR = HUB_DIR / "cloud"
EDGE_DIR = HUB_DIR / "edge"

for env_file in (CLOUD_DIR / ".env", REPO_ROOT / ".env"):
    if env_file.exists():
        load_dotenv(env_file)
        break

ONLINE_READY = bool(
    os.getenv("OPENAI_API_KEY")
    and (os.getenv("GOOGLE_TRANSLATE_API_KEY") or os.getenv("GOOGLE_API_KEY"))
)
CLOUD_TIMEOUT_SECONDS = 3.8
offline_ready = False
is_online = False
offline_warmup_error: Exception | None = None
offline_warmup_done = threading.Event()


def cloud_translate(audio_data: bytes, lang: str) -> tuple[str, str]:
    """Run cloud STT and translation without falling back to local recognition."""
    import requests
    from openai import OpenAI

    from pipeline import GOOGLE_API_KEY, GOOGLE_TRANSLATE_URL, OPENAI_API_KEY

    if not OPENAI_API_KEY or not GOOGLE_API_KEY:
        raise RuntimeError("Cloud API keys are not configured.")

    audio_file = BytesIO(audio_data)
    audio_file.name = f"{lang}_captured.wav"
    client = OpenAI(
        api_key=OPENAI_API_KEY,
        timeout=CLOUD_TIMEOUT_SECONDS,
        max_retries=0,
    )
    response = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
        language=lang,
        response_format="text",
    )
    source_text = response.strip()
    if not source_text:
        raise RuntimeError("Cloud speech recognition returned no text.")

    translation_response = requests.post(
        GOOGLE_TRANSLATE_URL,
        params={"key": GOOGLE_API_KEY},
        json={"q": source_text, "source": lang, "target": "en"},
        timeout=CLOUD_TIMEOUT_SECONDS,
    )
    translation_response.raise_for_status()
    data = translation_response.json()
    if "data" not in data:
        raise RuntimeError(f"Google Translate API error: {data}")
    translation = html.unescape(data["data"]["translations"][0]["translatedText"])
    if not translation:
        raise RuntimeError("Cloud translation returned no text.")
    return source_text, translation


def play_wav(path: str, device=None) -> None:
    with wave.open(path, "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        if wav_file.getsampwidth() != 2:
            raise RuntimeError("Offline speech output must be 16-bit PCM.")
        audio = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    if channels > 1:
        audio = audio.reshape(-1, channels)
    sd.play(audio, sample_rate, device=device)
    sd.wait()


def run_warm_standby(args: argparse.Namespace) -> int:
    global offline_ready, is_online, offline_warmup_error

    if args.force_offline and args.lang != "es":
        print("[error] Offline translation currently supports Spanish only.")
        return 2

    sys.path.insert(0, str(CLOUD_DIR))
    sys.path.insert(0, str(EDGE_DIR))
    from online import VoiceActivityDetector, is_hallucination

    offline_ready = False
    is_online = False
    offline_warmup_error = None
    offline_warmup_done.clear()
    stop_watchdog = threading.Event()

    def warm_offline() -> None:
        global offline_ready, offline_warmup_error
        try:
            from main_translator import warmup

            print("[warmup] Loading offline translation model...", flush=True)
            warmup()
            offline_ready = True
            print("[warmup] Offline translator is ready.", flush=True)
        except Exception as exc:
            offline_warmup_error = exc
            print(f"[warmup error] Offline fallback unavailable: {exc}", file=sys.stderr, flush=True)
        finally:
            offline_warmup_done.set()

    def watch_network() -> None:
        global is_online
        while not stop_watchdog.is_set():
            check_started = time.monotonic()
            try:
                with socket.create_connection(("1.1.1.1", 53), timeout=1.0):
                    is_online = True
            except OSError:
                is_online = False
            stop_watchdog.wait(max(0.0, 2.0 - (time.monotonic() - check_started)))

    if args.lang == "es":
        threading.Thread(target=warm_offline, daemon=True).start()
    else:
        offline_warmup_done.set()
        print("[offline] Local fallback supports Spanish only.", flush=True)
    threading.Thread(target=watch_network, daemon=True).start()

    detector = VoiceActivityDetector(
        sensitivity=args.aggressiveness,
        lang=args.lang,
        input_device=args.input_device,
    )
    cloud_busy = threading.Event()
    try:
        while True:
            audio_file = detector.capture_sentence(timeout_seconds=30)
            if audio_file is None:
                continue

            audio_data = audio_file.getvalue()
            cloud_result: queue.Queue = queue.Queue(maxsize=1)

            def cloud_worker() -> None:
                try:
                    cloud_result.put(("ok", cloud_translate(audio_data, args.lang)))
                except Exception as exc:
                    cloud_result.put(("error", exc))
                finally:
                    cloud_busy.clear()

            if args.force_offline or not is_online:
                reason = "Forced offline" if args.force_offline else "Network unavailable"
                print(f"[network] {reason}; routing directly to OFFLINE.", flush=True)
            elif ONLINE_READY and not cloud_busy.is_set():
                cloud_busy.set()
                worker = threading.Thread(target=cloud_worker, daemon=True)
                worker.start()
                worker.join(CLOUD_TIMEOUT_SECONDS)
                if not worker.is_alive():
                    try:
                        status, result = cloud_result.get_nowait()
                    except queue.Empty:
                        status, result = "error", RuntimeError("Cloud request returned no result.")
                    if status == "ok":
                        source_text, translation = result
                        if is_hallucination(source_text):
                            print("[CLOUD] Speech recognition looked invalid; using offline fallback.")
                        else:
                            print(f"[CLOUD] {args.lang.upper()}: {source_text}")
                            print(f"        EN: {translation}")
                            print("[CLOUD] Translation handled by CLOUD.", flush=True)
                            from pipeline import stream_text_to_speech
                            stream_text_to_speech(translation, device=args.output_device)
                            continue
                    else:
                        print(f"[cloud error] {result}; using offline fallback.", flush=True)
                else:
                    print(
                        f"[cloud timeout] Exceeded {CLOUD_TIMEOUT_SECONDS:.1f} seconds; "
                        "using offline fallback.",
                        flush=True,
                    )
            else:
                reason = (
                    "Cloud request still running" if cloud_busy.is_set()
                    else "Cloud API keys unavailable"
                )
                print(f"[cloud unavailable] {reason}; using offline fallback.", flush=True)

            if args.lang != "es":
                print("[offline] Cannot process this language locally; skipping captured audio.", file=sys.stderr, flush=True)
                continue
            if not offline_ready:
                print("[offline] Waiting for background model warmup.", flush=True)
                offline_warmup_done.wait()
            if not offline_ready:
                print(f"[offline error] Cannot process captured audio: {offline_warmup_error}", file=sys.stderr, flush=True)
                continue

            from main_translator import run_pipeline_on_audio

            with wave.open(BytesIO(audio_data), "rb") as wav_file:
                if wav_file.getsampwidth() != 2 or wav_file.getnchannels() != 1:
                    raise RuntimeError("Offline fallback expects 16-bit mono audio.")
                sample_rate = wav_file.getframerate()
                pcm = np.frombuffer(
                    wav_file.readframes(wav_file.getnframes()), dtype="<i2"
                )
            result = run_pipeline_on_audio(pcm.astype(np.float32) / 32768.0, sample_rate)
            if result.get("output_audio"):
                print(f"[OFFLINE] ES: {result.get('transcript', '')}")
                print(f"          EN: {result.get('translation', '')}")
                print("[OFFLINE] Translation handled by OFFLINE.", flush=True)
                play_wav(result["output_audio"], device=args.output_device)
            else:
                print("[OFFLINE] No speech recognized.", flush=True)
    except KeyboardInterrupt:
        print("\n[shutdown] Stopping warm-standby translator.")
        return 0
    finally:
        stop_watchdog.set()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Route audio between cloud and offline translation in one process"
    )
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--input-device", type=int, default=None)
    parser.add_argument("--output-device", type=int, default=None)
    parser.add_argument("--lang", default="es")
    parser.add_argument("--aggressiveness", type=int, default=1, choices=[0, 1, 2, 3],
                        help="WebRTC VAD sensitivity")
    parser.add_argument("--force-online", action="store_true",
                        help="Attempt cloud processing regardless of watchdog status")
    parser.add_argument("--force-offline", action="store_true",
                        help="Always use the offline pipeline")
    parser.add_argument("--warm-standby", action="store_true",
                        help="Compatibility option; single-process routing is the default")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return 0
    if args.force_online and args.force_offline:
        parser.error("Choose only one of --force-online / --force-offline.")
    if args.warm_standby and (args.force_online or args.force_offline):
        parser.error("--warm-standby cannot be combined with --force-online/--force-offline.")
    if args.force_online and not ONLINE_READY:
        print("[error] --force-online requires OpenAI and Google Translate API keys.")
        return 2
    return run_warm_standby(args)


if __name__ == "__main__":
    raise SystemExit(main())

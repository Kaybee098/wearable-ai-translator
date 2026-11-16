#!/usr/bin/env python3
"""Desktop controls for the Spanish <-> English speech translator.

Run from the repository root with:
    python hub/cloud/bilingual_control.py

The app starts stopped in Spanish -> English mode. Offline English -> Spanish
uses the local Marian translation model and Piper Spanish voice.
"""
from __future__ import annotations

import queue
import socket
import sys
import threading
import tkinter as tk
import wave
from io import BytesIO
from pathlib import Path
from tkinter import messagebox, ttk

CLOUD_DIR = Path(__file__).resolve().parent
ROOT_DIR = CLOUD_DIR.parent.parent
EDGE_DIR = CLOUD_DIR.parent / "edge"
EN_ES_MODEL_PATH = EDGE_DIR / "Translator" / "opus-mt-en-es-int8" / "model.bin"
ES_VOICE_PATH = EDGE_DIR / "Voices" / "es_MX-ald-medium.onnx"
for path in (CLOUD_DIR, EDGE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pipeline as cloud_pipeline
from online import VoiceActivityDetector, is_hallucination

DIRECTIONS = {
    "es": ("en", "Spanish → English", "Speak Spanish."),
    "en": ("es", "English → Spanish", "Speak English."),
}
NETWORK_CHECK_HOSTS = ("1.1.1.1", "8.8.8.8")


class DirectionUnavailable(RuntimeError):
    pass


def has_internet() -> bool:
    """Check outbound network access without relying on DNS resolution."""
    for host in NETWORK_CHECK_HOSTS:
        try:
            with socket.create_connection((host, 443), timeout=1.5):
                return True
        except OSError:
            continue
    return False


def select_backend(source_lang: str, internet_available: bool,
                   google_api_key: str | None,
                   openai_api_key: str | None = None) -> str:
    """Choose cloud when configured, otherwise use the matching local models."""
    if internet_available and google_api_key and (
        source_lang != "en" or openai_api_key
    ):
        return "cloud"
    if source_lang == "es":
        return "offline"
    if source_lang == "en" and EN_ES_MODEL_PATH.is_file() and ES_VOICE_PATH.is_file():
        return "offline"
    raise DirectionUnavailable(
        "Offline English → Spanish models are missing. Run "
        "hub\\edge\\Translator\\convert_en_es.py and install the Spanish Piper voice."
    )


def transcribe_cloud(audio_file, source_lang: str) -> str:
    """Transcribe English via API; offline transcription uses local Whisper."""
    if source_lang == "en":
        if not cloud_pipeline.OPENAI_API_KEY:
            raise RuntimeError(
                "English speech recognition requires OPENAI_API_KEY in hub/cloud/.env."
            )
        from openai import OpenAI

        audio_file.seek(0)
        response = OpenAI(api_key=cloud_pipeline.OPENAI_API_KEY).audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language="en",
            response_format="text",
        )
        return response.strip()

    text, _, _ = cloud_pipeline.speech_to_text(
        audio_file=audio_file,
        lang=source_lang,
        use_api=True,
    )
    return text.strip()


def speak_spanish(text: str) -> None:
    """Synthesize Spanish speech online, then play it through the default output."""
    from gtts import gTTS
    import sounddevice as sd
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "Spanish speech playback requires soundfile. Install it with "
            "'python -m pip install soundfile'."
        ) from exc

    mp3 = BytesIO()
    gTTS(text=text, lang="es").write_to_fp(mp3)
    mp3.seek(0)
    audio, sample_rate = sf.read(mp3, dtype="int16", always_2d=True)
    if not len(audio):
        raise RuntimeError("Google TTS returned an empty audio stream.")
    sd.play(audio, sample_rate)
    sd.wait()


def speak_wav_file(path: str) -> None:
    """Play a mono or multichannel 16-bit WAV file through the default output."""
    import numpy as np
    import sounddevice as sd

    with wave.open(path, "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        raw_audio = wav_file.readframes(wav_file.getnframes())
    if sample_width != 2:
        raise RuntimeError(
            f"Offline speech output must be 16-bit PCM, got {sample_width * 8}-bit."
        )
    audio = np.frombuffer(raw_audio, dtype="<i2")
    if channels > 1:
        audio = audio.reshape(-1, channels)
    if not audio.size:
        raise RuntimeError(f"Offline speech output is empty: {path}")
    sd.play(audio, sample_rate)
    sd.wait()


class BilingualCloudApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Wearable AI Translator — Cloud")
        self.root.geometry("620x460")
        self.root.minsize(500, 380)

        self.source_lang = "es"
        self.stop_event = threading.Event()
        self.events: queue.Queue[tuple[str, str, str]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.network_check_running = False
        self.internet_available = False

        container = ttk.Frame(root, padding=20)
        container.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            container, text="Bilingual Speech Translator", font=("Segoe UI", 18, "bold")
        ).pack(anchor=tk.W)

        self.direction_label = ttk.Label(container, font=("Segoe UI", 14))
        self.direction_label.pack(anchor=tk.W, pady=(16, 4))
        self.prompt_label = ttk.Label(container)
        self.prompt_label.pack(anchor=tk.W)

        controls = ttk.Frame(container)
        controls.pack(fill=tk.X, pady=16)

        self.start_button = ttk.Button(
            controls, text="Start system", command=self.start
        )
        self.start_button.pack(side=tk.LEFT)
        self.switch_button = ttk.Button(
            controls, text="Switch language direction", command=self.switch_direction
        )
        self.switch_button.pack(side=tk.LEFT, padx=(10, 0))

        self.status_label = ttk.Label(container, text="Stopped")
        self.status_label.pack(anchor=tk.W, pady=(0, 10))
        self.network_label = ttk.Label(container, text="Network: checking...")
        self.network_label.pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(container, text="Latest translation:").pack(anchor=tk.W)
        self.result = tk.Text(container, height=10, wrap=tk.WORD, state=tk.DISABLED)
        self.result.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

        self._refresh_direction()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self._poll_events)
        self._schedule_network_check()

    def _refresh_direction(self) -> None:
        target_lang, label, prompt = DIRECTIONS[self.source_lang]
        self.direction_label.config(text=f"Direction: {label}")
        self.prompt_label.config(text=f"{prompt} Translated speech will play automatically.")
        self.switch_button.config(
            text=f"Switch to {'English → Spanish' if self.source_lang == 'es' else 'Spanish → English'}"
        )
        self.target_lang = target_lang

    def switch_direction(self) -> None:
        self.source_lang = "en" if self.source_lang == "es" else "es"
        self._refresh_direction()

    def start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.stop_event.set()
            self.start_button.config(state=tk.DISABLED, text="Stopping...")
            self.status_label.config(text="Stopping after the current recording or translation...")
            return

        self.stop_event.clear()
        self.start_button.config(text="Stop system", state=tk.NORMAL)
        self.status_label.config(text="Starting microphone...")
        self.worker = threading.Thread(target=self._run_session, daemon=True)
        self.worker.start()

    def _run_session(self) -> None:
        try:
            while not self.stop_event.is_set():
                source_lang = self.source_lang
                target_lang = DIRECTIONS[source_lang][0]
                internet_available = has_internet()
                try:
                    backend = select_backend(
                        source_lang,
                        internet_available,
                        cloud_pipeline.GOOGLE_API_KEY,
                        cloud_pipeline.OPENAI_API_KEY,
                    )
                except DirectionUnavailable as exc:
                    self.events.put(("error", str(exc), ""))
                    break

                self.events.put(
                    ("network", "online" if internet_available else "offline", "")
                )
                detector = VoiceActivityDetector(sensitivity=1, lang=source_lang)
                self.events.put(
                    ("status", f"Listening ({backend.upper()}): {source_lang.upper()}", "")
                )
                audio_file = detector.capture_sentence(timeout_seconds=30)

                if self.stop_event.is_set():
                    break
                if audio_file is None:
                    continue

                internet_available = has_internet()
                try:
                    backend = select_backend(
                        source_lang,
                        internet_available,
                        cloud_pipeline.GOOGLE_API_KEY,
                        cloud_pipeline.OPENAI_API_KEY,
                    )
                except DirectionUnavailable as exc:
                    self.events.put(("error", str(exc), ""))
                    break
                self.events.put(
                    ("network", "online" if internet_available else "offline", "")
                )
                self.events.put(
                    ("status", f"Translating {source_lang.upper()} speech ({backend})...", "")
                )
                try:
                    if backend == "cloud":
                        source_text = transcribe_cloud(audio_file, source_lang)
                        if is_hallucination(source_text):
                            self.events.put(
                                ("status", "No clear speech detected; listening again.", "")
                            )
                            continue
                        translation, _ = cloud_pipeline.translate_text(
                            source_text,
                            source_lang=source_lang,
                            target_lang=target_lang,
                        )
                    else:
                        import numpy as np
                        from main_translator import run_pipeline_on_audio

                        audio_file.seek(0)
                        with wave.open(audio_file, "rb") as wav_file:
                            if wav_file.getsampwidth() != 2 or wav_file.getnchannels() != 1:
                                raise RuntimeError(
                                    "Offline recognition expects 16-bit mono microphone audio."
                                )
                            sample_rate = wav_file.getframerate()
                            pcm = np.frombuffer(
                                wav_file.readframes(wav_file.getnframes()),
                                dtype="<i2",
                            )
                        audio = pcm.astype(np.float32) / 32768.0
                        result = run_pipeline_on_audio(
                            audio, sample_rate, source_lang=source_lang
                        )
                        source_text = result.get("transcript", "").strip()
                        translation = result.get("translation", "").strip()
                        if not translation:
                            self.events.put(
                                ("status", "No clear speech detected; listening again.", "")
                            )
                            continue

                    self.events.put(
                        ("result", f"{source_lang.upper()}: {source_text}",
                         f"{target_lang.upper()}: {translation}")
                    )

                    if self.stop_event.is_set():
                        break
                    self.events.put(("status", f"Speaking {target_lang.upper()} translation...", ""))
                    if backend == "offline":
                        output_audio = result.get("output_audio")
                        if output_audio:
                            speak_wav_file(output_audio)
                    elif target_lang == "en":
                        cloud_pipeline.stream_text_to_speech(translation)
                    else:
                        speak_spanish(translation)
                except Exception as exc:
                    self.events.put(("error", str(exc), ""))
        except Exception as exc:
            self.events.put(("error", str(exc), ""))
        finally:
            self.events.put(("stopped", "Stopped", ""))

    def _poll_events(self) -> None:
        while True:
            try:
                event, first, second = self.events.get_nowait()
            except queue.Empty:
                break

            if event == "status":
                self.status_label.config(text=first)
            elif event == "network":
                self.internet_available = first == "online"
                if (
                    self.internet_available
                    and cloud_pipeline.GOOGLE_API_KEY
                    and (self.source_lang != "en" or cloud_pipeline.OPENAI_API_KEY)
                ):
                    network_text = "Network: online — cloud available"
                elif self.internet_available:
                    network_text = "Network: online — using local translation models"
                else:
                    network_text = "Network: offline — using local translation models"
                self.network_label.config(text=network_text)
            elif event == "result":
                self.result.config(state=tk.NORMAL)
                self.result.delete("1.0", tk.END)
                self.result.insert(tk.END, f"{first}\n{second}")
                self.result.config(state=tk.DISABLED)
            elif event == "error":
                self.status_label.config(text="An error occurred; listening will continue.")
                messagebox.showerror("Translation error", first, parent=self.root)
            elif event == "stopped":
                self.status_label.config(text=first)
                self.start_button.config(text="Start system", state=tk.NORMAL)
                self.worker = None

        self.root.after(100, self._poll_events)

    def _schedule_network_check(self) -> None:
        if not self.network_check_running:
            self.network_check_running = True
            threading.Thread(target=self._check_network, daemon=True).start()
        self.root.after(5000, self._schedule_network_check)

    def _check_network(self) -> None:
        try:
            available = has_internet()
            self.events.put(("network", "online" if available else "offline", ""))
        finally:
            self.network_check_running = False

    def close(self) -> None:
        self.stop_event.set()
        if self.worker is None or not self.worker.is_alive():
            self.root.destroy()
            return
        self.status_label.config(text="Stopping before closing...")
        self.root.after(100, self._close_when_stopped)

    def _close_when_stopped(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.root.after(100, self._close_when_stopped)
            return
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    BilingualCloudApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

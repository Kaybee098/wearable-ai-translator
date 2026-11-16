"""Online cloud speech capture and translation.

Run with:
    python hub/cloud/online.py --lang es
"""
import os
import sys
import wave
import time
import struct
import argparse
import collections
from io import BytesIO

try:
    import webrtcvad
except ImportError:
    print("ERROR: webrtcvad not installed.")
    print("  Run: python -m pip install webrtcvad-wheels")
    sys.exit(1)

try:
    import pyaudio
except ImportError:
    print("ERROR: pyaudio not installed.")
    print("  Run: python -m pip install pyaudio")
    sys.exit(1)

# ── audio settings ─────────────────────────────────────────────────────────
SAMPLE_RATE    = 16000
CHANNELS       = 1
SAMPLE_WIDTH   = 2
FRAME_DURATION = 30
FRAME_SIZE     = int(SAMPLE_RATE * FRAME_DURATION / 1000)
FRAME_BYTES    = FRAME_SIZE * SAMPLE_WIDTH

# ── VAD tuning — FIXED ─────────────────────────────────────────────────────
# Raised from 5 → 8 frames (240ms) — prevents false triggers from noise/clicks
VOICED_THRESHOLD_FRAMES  = 8

# Reduced from 23 → 15 frames (450ms) — faster sentence-end detection
SILENCE_THRESHOLD_FRAMES = 15

# Padding frames before speech start
PADDING_FRAMES = 10

# Minimum recording duration to accept (filters out subtitle hallucinations)
MIN_DURATION_SECONDS = 0.5

# Energy threshold — frames below this RMS are treated as silence
# even if WebRTC VAD says speech (catches fan/keyboard noise)
ENERGY_THRESHOLD = 200   # RMS amplitude (0–32767 scale)

# ── Language folders ───────────────────────────────────────────────────────
LANG_FOLDERS = {
    "es":  "docs/captured-audio/spanish",
    "af":  "docs/captured-audio/afrikaans",
    "zu":  "docs/captured-audio/zulu",
    "xh":  "docs/captured-audio/xhosa",
    "st":  "docs/captured-audio/sesotho",
    "nso": "docs/captured-audio/sepedi",
}

# ── Whisper hallucination patterns to reject ───────────────────────────────
# These are common fake outputs when audio is silence or too short
HALLUCINATION_PATTERNS = [
    "subtitles",
    "subtitle",
    "created by",
    "transcribed by",
    "www.",
    "http",
    "amara.org",
    "dotsub",
    "caption",
    "♪",
    "[ silence ]",
    "[silence]",
    "thank you for watching",
    "please subscribe",
    "translation by",
    "sub by",
]


def is_hallucination(text):
    """Return True if Whisper output looks like a subtitle hallucination."""
    if not text or len(text.strip()) < 3:
        return True
    text_lower = text.lower().strip()
    for pattern in HALLUCINATION_PATTERNS:
        if pattern in text_lower:
            return True
    return False


def get_rms(frame_bytes):
    """Calculate RMS energy of a PCM frame."""
    count  = len(frame_bytes) // 2
    shorts = struct.unpack(f"{count}h", frame_bytes)
    if not shorts:
        return 0
    rms = (sum(s * s for s in shorts) / count) ** 0.5
    return rms


class VoiceActivityDetector:

    def __init__(self, sensitivity=1, lang="es", output_dir=None,
                 input_device=None):
        self.vad          = webrtcvad.Vad(sensitivity)
        self._sensitivity = sensitivity
        self.lang         = lang
        self.input_device = input_device
        if output_dir is None:
            self.output_dir = LANG_FOLDERS.get(lang, f"docs/captured-audio/{lang}")
        else:
            self.output_dir = output_dir
        self.is_running = False

    def _is_speech(self, frame_bytes):
        """
        Combined check: WebRTC VAD + energy threshold.
        Both must pass to count as speech — prevents false triggers.
        """
        rms = get_rms(frame_bytes)
        if rms < ENERGY_THRESHOLD:
            return False   # Too quiet — background noise, not speech
        return self.vad.is_speech(frame_bytes, SAMPLE_RATE)

    def capture_sentence(self, timeout_seconds=30):
        """
        Listen and capture one sentence.
        Returns an in-memory WAV buffer, or None on timeout or rejected clip.
        """
        audio  = pyaudio.PyAudio()
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=FRAME_SIZE,
            input_device_index=self.input_device,
        )

        print(f"\n  [VAD] Listening... (speak in {self.lang.upper()}, "
              f"timeout: {timeout_seconds}s)")
        print(f"  [VAD] Sensitivity: {self._sensitivity}  |  "
              f"Trigger: {VOICED_THRESHOLD_FRAMES*FRAME_DURATION}ms  |  "
              f"Silence cutoff: {SILENCE_THRESHOLD_FRAMES*FRAME_DURATION}ms")

        ring_buffer     = collections.deque(maxlen=PADDING_FRAMES)
        recorded_frames = []
        state           = "WAITING"
        voiced_frames   = 0
        silent_frames   = 0
        start_time      = time.time()

        try:
            while True:
                if time.time() - start_time > timeout_seconds:
                    print(f"  [VAD] Timeout — no speech detected")
                    return None

                frame     = stream.read(FRAME_SIZE, exception_on_overflow=False)
                is_speech = self._is_speech(frame)

                if state == "WAITING":
                    ring_buffer.append(frame)
                    voiced_frames = voiced_frames + 1 if is_speech else 0

                    if voiced_frames >= VOICED_THRESHOLD_FRAMES:
                        state = "SPEAKING"
                        silent_frames = 0
                        recorded_frames.extend(ring_buffer)
                        ring_buffer.clear()
                        print(f"  [VAD] 🎤 Speech detected — recording...")

                elif state == "SPEAKING":
                    recorded_frames.append(frame)
                    silent_frames = 0 if is_speech else silent_frames + 1

                    if silent_frames >= SILENCE_THRESHOLD_FRAMES:
                        duration_ms = len(recorded_frames) * FRAME_DURATION
                        print(f"  [VAD] ✓ Sentence ended ({duration_ms}ms captured)")
                        break

        finally:
            stream.stop_stream()
            stream.close()
            audio.terminate()

        if not recorded_frames:
            return None

        # ── Minimum duration check ────────────────────────────────────────
        duration_s = (len(recorded_frames) * FRAME_DURATION) / 1000.0
        if duration_s < MIN_DURATION_SECONDS:
            print(f"  [VAD] ✗ Clip too short ({duration_s:.2f}s < "
                  f"{MIN_DURATION_SECONDS}s minimum) — discarded")
            return None

        if duration_s < 1.0:
            captured_bytes = sum(map(len, recorded_frames))
            padding_bytes = SAMPLE_RATE * SAMPLE_WIDTH - captured_bytes
            if padding_bytes > 0:
                recorded_frames.append(b"\x00" * padding_bytes)

        wav_buffer = BytesIO()
        wav_buffer.name = f"{self.lang}_captured.wav"
        self._save_wav(wav_buffer, recorded_frames)
        wav_buffer.seek(0)
        print(f"  [VAD] Captured in memory ({duration_s:.1f}s)")
        return wav_buffer

    def _save_wav(self, path, frames):
        with wave.open(path, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b"".join(frames))

    def get_audio_duration(self, wav_file):
        wav_file.seek(0)
        with wave.open(wav_file, "rb") as wf:
            return wf.getnframes() / wf.getframerate()

    def listen_and_translate(self, lang="es", max_sentences=None, sensitivity=1,
                             output_device=None):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from pipeline import run_pipeline

        print("=" * 70)
        print("  WEARABLE AI AUDIO TRANSLATOR — LIVE VAD MODE")
        print("=" * 70)
        print(f"  Language: {lang.upper()}  |  Sensitivity: {sensitivity}")
        print(f"  Say something in {lang.upper()} — system detects and translates")
        print(f"  Press Ctrl+C to stop")
        print("=" * 70)

        total_sentences = 0
        results         = []
        self.is_running = True

        try:
            while self.is_running:
                if max_sentences and total_sentences >= max_sentences:
                    print(f"\n  [VAD] Reached {max_sentences} sentences — stopping")
                    break

                wav_buffer = self.capture_sentence(timeout_seconds=30)

                if wav_buffer is None:
                    continue

                duration = self.get_audio_duration(wav_buffer)
                total_sentences += 1

                print(f"\n  [VAD] Sentence {total_sentences} "
                      f"({duration:.1f}s) → pipeline...")

                result = run_pipeline(
                    audio_file=wav_buffer,
                    source_lang=lang,
                    use_whisper_api=True,
                    offline_mode=False,
                    play_audio=True,
                    output_device=output_device,
                )

                if result:
                    # ── Reject hallucinations ─────────────────────────────
                    if is_hallucination(result.get("source_text", "")):
                        print(f"  [VAD] ✗ Whisper hallucination detected — "
                              f"discarded: \"{result.get('source_text','')}\"")
                        total_sentences -= 1
                        continue

                    results.append(result)
                    print(f"\n  ──────────────────────────────────────────────")
                    print(f"  [{total_sentences}] {lang.upper()}: "
                          f"\"{result['source_text']}\"")
                    print(f"       EN:  \"{result['english_text']}\"")
                    print(f"       Time: {result['total_time']:.2f}s  "
                          f"[{result['status']}]")
                    print(f"  ──────────────────────────────────────────────")

        except KeyboardInterrupt:
            print(f"\n\n  [VAD] Stopped after {total_sentences} sentences")

        if results:
            avg_time = sum(r["total_time"] for r in results) / len(results)
            passed   = sum(1 for r in results if r["status"] == "PASS")
            print(f"\n  ═══ SESSION SUMMARY ═══════════════════════")
            print(f"  Sentences translated : {total_sentences}")
            print(f"  Average latency      : {avg_time:.2f}s")
            print(f"  Within 2.5s target   : {passed}/{total_sentences}")
            print(f"  ═══════════════════════════════════════════")

        self.is_running = False
        return results


def test_vad_only(sensitivity=1, lang="es"):
    print("=" * 60)
    print("  VAD TEST MODE — detection only, no translation")
    print("=" * 60)
    print(f"  Energy threshold: {ENERGY_THRESHOLD} RMS")
    print(f"  Trigger:          {VOICED_THRESHOLD_FRAMES*FRAME_DURATION}ms of speech")
    print(f"  Silence cutoff:   {SILENCE_THRESHOLD_FRAMES*FRAME_DURATION}ms of silence")
    print(f"  Min clip length:  {MIN_DURATION_SECONDS}s")

    detector = VoiceActivityDetector(sensitivity=sensitivity, lang=lang)
    for i in range(3):
        print(f"\n  Test {i+1}/3 — speak a sentence:")
        t0       = time.perf_counter()
        wav_buffer = detector.capture_sentence(timeout_seconds=15)
        elapsed  = time.perf_counter() - t0
        if wav_buffer:
            duration = detector.get_audio_duration(wav_buffer)
            print(f"  ✓ Captured {duration:.1f}s in {elapsed:.1f}s total")
        else:
            print(f"  ✗ Nothing captured")
    print("\n  Test complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wearable AI Audio Translator — Voice Activity Detection"
    )
    parser.add_argument("--lang", default="es",
        help="Source language ISO code (default: es)")
    parser.add_argument("--sensitivity", type=int, default=1, choices=[0,1,2,3],
        help="VAD aggressiveness 0=least 3=most (default: 1)")
    parser.add_argument("--test", action="store_true",
        help="Test VAD only — no translation")
    parser.add_argument("--sentences", type=int, default=None,
        help="Stop after N sentences")
    parser.add_argument("--energy", type=int, default=None,
        help=f"Override energy threshold (default: {ENERGY_THRESHOLD})")
    parser.add_argument("--input-device", type=int, default=None,
        help="PyAudio input device index")
    parser.add_argument("--output-device", type=int, default=None,
        help="SoundDevice output device index")

    args = parser.parse_args()

    if args.energy:
        ENERGY_THRESHOLD = args.energy
        print(f"  Energy threshold overridden: {ENERGY_THRESHOLD}")

    if args.test:
        test_vad_only(sensitivity=args.sensitivity, lang=args.lang)
    else:
        detector = VoiceActivityDetector(
            sensitivity=args.sensitivity,
            lang=args.lang,
            input_device=args.input_device,
        )
        detector.listen_and_translate(
            lang=args.lang,
            max_sentences=args.sentences,
            sensitivity=args.sensitivity,
            output_device=args.output_device,
        )

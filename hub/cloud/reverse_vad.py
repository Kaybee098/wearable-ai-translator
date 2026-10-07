import os
import sys
import wave
import time
import argparse
import collections

# check dependencies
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

# audio settings
SAMPLE_RATE              = 16000
CHANNELS                 = 1
SAMPLE_WIDTH             = 2
FRAME_DURATION           = 30
FRAME_SIZE               = int(SAMPLE_RATE * FRAME_DURATION / 1000)
FRAME_BYTES              = FRAME_SIZE * SAMPLE_WIDTH
SILENCE_THRESHOLD_FRAMES = 23
VOICED_THRESHOLD_FRAMES  = 5
PADDING_FRAMES           = 10

#  output folders 
CAPTURE_DIR = "docs/captured-audio/english"
os.makedirs(CAPTURE_DIR, exist_ok=True)

# target language names
LANG_NAMES = {
    "es":  "Spanish",
    "af":  "Afrikaans",
    "zu":  "isiZulu",
    "xh":  "isiXhosa",
    "st":  "Sesotho",
    "nso": "Sepedi",
}

# REVERSE VAD CLASS
class ReverseVoiceActivityDetector:

    def __init__(self, sensitivity=1, target_lang="es"):
        self.vad          = webrtcvad.Vad(sensitivity)
        self._sensitivity = sensitivity
        self.target_lang  = target_lang
        self.target_name  = LANG_NAMES.get(target_lang, target_lang.upper())
        self.is_running   = False
        os.makedirs(CAPTURE_DIR, exist_ok=True)

    def _is_speech(self, frame_bytes):
        return self.vad.is_speech(frame_bytes, SAMPLE_RATE)

    def capture_sentence(self, timeout_seconds=30):
        
        audio  = pyaudio.PyAudio()
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=FRAME_SIZE
        )

        print(f"\n  [VAD-EN] Listening for English speech...  "
              f"(timeout: {timeout_seconds}s)")
        print(f"  [VAD-EN] Sensitivity: {self._sensitivity}  |  "
              f"Silence threshold: {SILENCE_THRESHOLD_FRAMES * FRAME_DURATION}ms")

        ring_buffer     = collections.deque(maxlen=PADDING_FRAMES)
        recorded_frames = []
        state           = "WAITING"
        voiced_frames   = 0
        silent_frames   = 0
        start_time      = time.time()

        try:
            while True:
                if time.time() - start_time > timeout_seconds:
                    print(f"  [VAD-EN] Timeout — no speech detected")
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
                        print(f"  [VAD-EN] 🎤 English speech detected — recording...")

                elif state == "SPEAKING":
                    recorded_frames.append(frame)
                    silent_frames = 0 if is_speech else silent_frames + 1
                    if silent_frames >= SILENCE_THRESHOLD_FRAMES:
                        duration_ms = len(recorded_frames) * FRAME_DURATION
                        print(f"  [VAD-EN] ✓ Sentence ended "
                              f"({duration_ms}ms captured)")
                        break
        finally:
            stream.stop_stream()
            stream.close()
            audio.terminate()

        if not recorded_frames:
            return None

        wav_path = os.path.join(
            CAPTURE_DIR,
            f"en_captured_{int(time.time())}.wav"
        )
        self._save_wav(wav_path, recorded_frames)
        print(f"  [VAD-EN] Saved: {wav_path}")
        return wav_path

    def _save_wav(self, path, frames):
        with wave.open(path, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b"".join(frames))

    def get_audio_duration(self, wav_path):
        with wave.open(wav_path, "rb") as wf:
            return wf.getnframes() / wf.getframerate()

    def listen_and_translate(self, max_sentences=None):
        
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from reverse_pipeline import run_reverse_pipeline

        print("=" * 70)
        print("  WEARABLE AI AUDIO TRANSLATOR — REVERSE VAD MODE")
        print("=" * 70)
        print(f"  Direction: English → {self.target_name}")
        print(f"  Speak English — system translates to "
              f"{self.target_name} automatically")
        print(f"  Press Ctrl+C to stop")
        print("=" * 70)

        total_sentences = 0
        results         = []
        self.is_running = True

        try:
            while self.is_running:
                if max_sentences and total_sentences >= max_sentences:
                    print(f"\n  [VAD-EN] Reached {max_sentences} sentences — stopping")
                    break

                # Capture English sentence
                wav_path = self.capture_sentence(timeout_seconds=30)
                if wav_path is None:
                    print("  [VAD-EN] No speech — listening again...")
                    continue

                total_sentences += 1
                duration = self.get_audio_duration(wav_path)

                print(f"\n  [VAD-EN] Sentence {total_sentences} "
                      f"({duration:.1f}s) → reverse pipeline...")

                # Run reverse pipeline
                result = run_reverse_pipeline(
                    audio_path=wav_path,
                    target_lang=self.target_lang,
                    use_whisper_api=True,
                    offline_mode=False,
                    play_audio=True
                )

                if result:
                    results.append(result)
                    self._print_result(total_sentences, result)

                # Clean up temp file
                try:
                    os.remove(wav_path)
                except Exception:
                    pass

        except KeyboardInterrupt:
            print(f"\n\n  [VAD-EN] Stopped after {total_sentences} sentences")

        self._print_summary(results, total_sentences)
        self.is_running = False
        return results

    def _print_result(self, n, result):
        print(f"\n  ────────────────────────────────────────────────────")
        print(f"  [{n}] English:        \"{result['english_text']}\"")
        print(f"  [{n}] {self.target_name:<12}    \"{result['translated_text']}\"")
        print(f"  [{n}] Time: {result['total_time']:.2f}s  [{result['status']}]")
        print(f"  ────────────────────────────────────────────────────")

    def _print_summary(self, results, total):
        if not results:
            return
        avg_time = sum(r["total_time"] for r in results) / len(results)
        passed   = sum(1 for r in results if r["status"] == "PASS")
        print(f"\n  ═══ SESSION SUMMARY ═══════════════════════════════")
        print(f"  Direction:           English → {self.target_name}")
        print(f"  Sentences translated : {total}")
        print(f"  Average latency      : {avg_time:.2f}s")
        print(f"  Within 2.5s target   : {passed}/{total}")
        print(f"  ═══════════════════════════════════════════════════")

# TEST MODE — mic only, no translation

def test_mic_only(sensitivity=1):
    
    print("=" * 60)
    print("  REVERSE VAD TEST MODE — mic detection only")
    print("=" * 60)
    detector = ReverseVoiceActivityDetector(sensitivity=sensitivity)
    for i in range(3):
        print(f"\n  Test {i+1}/3 — speak a sentence in English:")
        t0 = time.perf_counter()
        wav_path = detector.capture_sentence(timeout_seconds=15)
        elapsed  = time.perf_counter() - t0
        if wav_path:
            duration = detector.get_audio_duration(wav_path)
            print(f"  ✓ Captured {duration:.1f}s of audio in {elapsed:.1f}s total")
            print(f"    Saved to: {wav_path}")
        else:
            print(f"  ✗ Nothing captured")
    print("\n  Mic test complete.")


# CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wearable AI Audio Translator — Reverse VAD (English → Target Language)"
    )
    parser.add_argument("--target", default="es",
        help="Target language ISO code (default: es). "
             "Options: es, af, zu, xh, st, nso")
    parser.add_argument("--sensitivity", type=int, default=1,
        choices=[0, 1, 2, 3],
        help="VAD sensitivity 0=low 3=high (default: 1)")
    parser.add_argument("--test", action="store_true",
        help="Test microphone only — no translation")
    parser.add_argument("--sentences", type=int, default=None,
        help="Stop after N sentences (default: run until Ctrl+C)")

    args = parser.parse_args()

    if args.test:
        test_mic_only(sensitivity=args.sensitivity)
    else:
        lang_name = LANG_NAMES.get(args.target, args.target.upper())
        print(f"\n  Starting Reverse VAD: English → {lang_name}")
        detector = ReverseVoiceActivityDetector(
            sensitivity=args.sensitivity,
            target_lang=args.target
        )
        detector.listen_and_translate(max_sentences=args.sentences)

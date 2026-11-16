"""Offline Spanish -> English speech translator.

mic -> Silero VAD (ONNX) -> utterance buffer -> Whisper -> OPUS-MT -> Piper -> speakers

Usage:
    python hub/edge/offline.py --list-devices
    python hub/edge/offline.py --input-device 1 --show-transcript
"""
from __future__ import annotations

import argparse
import math
import queue
import sys
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sounddevice as sd

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from main_translator import run_pipeline_on_audio, warmup  # noqa: E402

SAMPLE_RATE = 16_000
WINDOW = 512                              # samples per VAD frame (Silero @ 16 kHz)
FRAME_MS = 1000 * WINDOW / SAMPLE_RATE    # 32 ms
MIN_UTTERANCE_SAMPLES = SAMPLE_RATE       # discard clips shorter than one second


# --------------------------------------------------------------------------- #
# Silero VAD (ONNX)
# --------------------------------------------------------------------------- #
class SileroVAD:
    """Streaming Silero VAD. Supports the v5 model (state) and the v4 model (h/c)."""

    def __init__(self, model_path: Path):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        names = {i.name for i in self.session.get_inputs()}
        if "state" in names:
            self.v5 = True
        elif {"h", "c"} <= names:
            self.v5 = False
        else:
            raise RuntimeError(f"Unrecognised Silero VAD model inputs: {names}")
        if self.v5:
            self.model_input = np.empty((1, WINDOW + 64), dtype=np.float32)
        self.sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        if self.v5:
            self.state = np.zeros((2, 1, 128), dtype=np.float32)
            self.context = np.zeros((1, 64), dtype=np.float32)
        else:
            self.h = np.zeros((2, 1, 64), dtype=np.float32)
            self.c = np.zeros((2, 1, 64), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """frame: float32, shape (512,). Returns speech probability 0..1."""
        if self.v5:
            self.model_input[0, :64] = self.context[0]
            self.model_input[0, 64:] = frame
            out, self.state = self.session.run(
                None, {"input": self.model_input, "state": self.state, "sr": self.sr}
            )
            np.copyto(self.context[0], frame[-64:])
        else:
            out, self.h, self.c = self.session.run(
                None, {"input": frame.reshape(1, -1), "sr": self.sr, "h": self.h, "c": self.c}
            )
        return float(out[0][0])


# --------------------------------------------------------------------------- #
# Speech start/stop logic
# --------------------------------------------------------------------------- #
class UtteranceDetector:
    """Turns per-frame speech probabilities into complete utterances."""

    TAIL_KEEP_FRAMES = 6  # ~190 ms of trailing silence kept on each utterance

    def __init__(self, threshold=0.5, min_silence_ms=600, min_speech_ms=250,
                 pre_roll_ms=300, max_utterance_s=15):
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)  # hysteresis
        self.silence_needed = math.ceil(min_silence_ms / FRAME_MS)
        self.min_speech_frames = math.ceil(min_speech_ms / FRAME_MS)
        self.max_frames = int(max_utterance_s * 1000 / FRAME_MS)
        self.pre_roll = deque(maxlen=math.ceil(pre_roll_ms / FRAME_MS))
        self.reset()

    def reset(self) -> None:
        self.pre_roll.clear()
        self.frames: list[np.ndarray] = []
        self.in_speech = False
        self.silence_run = 0
        self.speech_frames = 0

    def process(self, frame: np.ndarray, prob: float):
        """Returns (event, audio): event is None | 'start' | 'end'.
        On 'end', audio is the utterance (float32) or None if it was too short."""
        if not self.in_speech:
            if prob >= self.threshold:
                self.in_speech = True
                self.frames = list(self.pre_roll) + [frame]  # keep the word onset
                self.pre_roll.clear()
                self.silence_run = 0
                self.speech_frames = 1
                return "start", None
            self.pre_roll.append(frame)
            return None, None

        self.frames.append(frame)
        if prob >= self.neg_threshold:
            self.silence_run = 0
            if prob >= self.threshold:
                self.speech_frames += 1
        else:
            self.silence_run += 1

        if self.silence_run >= self.silence_needed or len(self.frames) >= self.max_frames:
            trim = max(0, self.silence_run - self.TAIL_KEEP_FRAMES)
            frames = self.frames[: len(self.frames) - trim] if trim else self.frames
            enough = (
                self.speech_frames >= self.min_speech_frames
                and len(frames) * WINDOW >= MIN_UTTERANCE_SAMPLES
            )
            audio = np.concatenate(frames) if enough else None
            self.reset()
            return "end", audio
        return None, None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def find_vad_model(cli_path: str | None) -> Path:
    candidates = (
        [Path(cli_path)]
        if cli_path
        else [ROOT_DIR / "silero_vad.onnx", ROOT_DIR.parent / "silero_vad.onnx"]
    )
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "silero_vad.onnx not found. Tried:\n  "
        + "\n  ".join(str(p) for p in candidates)
        + "\nPass --vad-model <path>."
    )


def play_wav(path: str, device=None) -> None:
    with wave.open(path, "rb") as wf:
        sr, ch = wf.getframerate(), wf.getnchannels()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    if ch > 1:
        data = data.reshape(-1, ch)
    sd.play(data, sr, device=device)
    sd.wait()


def drain(q: queue.Queue) -> None:
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass


def parse_device(value: str | None):
    if value is None:
        return None
    return int(value) if value.isdigit() else value


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Live offline ES->EN speech translator")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--input-device", default=None, help="Mic index or name substring")
    p.add_argument("--output-device", default=None, help="Speaker index or name substring")
    p.add_argument("--vad-model", default=None, help="Path to silero_vad.onnx")
    p.add_argument("--threshold", type=float, default=0.5, help="Speech probability threshold")
    p.add_argument("--min-silence-ms", type=int, default=600, help="Silence that ends an utterance")
    p.add_argument("--min-speech-ms", type=int, default=250, help="Ignore bursts shorter than this")
    p.add_argument("--cooldown", type=float, default=0.3, help="Seconds to keep mic muted after playback")
    p.add_argument("--show-transcript", action="store_true", help="Print the Spanish transcript")
    args = p.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    in_dev = parse_device(args.input_device)
    out_dev = parse_device(args.output_device)

    vad = SileroVAD(find_vad_model(args.vad_model))
    detector = UtteranceDetector(
        threshold=args.threshold,
        min_silence_ms=args.min_silence_ms,
        min_speech_ms=args.min_speech_ms,
    )

    print("Loading translation model...")
    warmup()

    mic_q: queue.Queue = queue.Queue()
    work_q: queue.Queue = queue.Queue()
    playing = threading.Event()  # set while TTS is playing -> mic input is ignored

    def on_audio(indata, frames, time_info, status):
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        mic_q.put(indata[:, 0].copy())

    def worker() -> None:
        while True:
            audio = work_q.get()
            if audio is None:
                return
            try:
                res = run_pipeline_on_audio(audio, SAMPLE_RATE)
                m = res["metrics"]
                if not res["output_audio"]:
                    print("  [no speech recognised]")
                    continue
                if args.show_transcript:
                    print(f"  ES: {res['transcript']}")
                print(
                    f"  EN: {res['translation']}\n"
                    f"      (STT {m['stt_latency']:.2f}s | NMT {m['nmt_latency']:.2f}s | "
                    f"TTS {m['tts_latency']:.2f}s | total {m['total_latency']:.2f}s)"
                )
                playing.set()  # mute mic so the headset doesn't re-hear our own TTS
                try:
                    play_wav(res["output_audio"], device=out_dev)
                finally:
                    time.sleep(args.cooldown)
                    playing.clear()
            except Exception as exc:  # keep the loop alive on any pipeline error
                print(f"  [pipeline error] {exc}", file=sys.stderr)

    threading.Thread(target=worker, daemon=True).start()

    was_playing = False

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=WINDOW, device=in_dev, callback=on_audio,
        ):
            print("Listening... speak Spanish (Ctrl+C to quit)")
            while True:
                chunk = mic_q.get()

                if playing.is_set():          # discard audio while TTS is playing
                    was_playing = True
                    continue
                if was_playing:               # playback just ended: start clean
                    was_playing = False
                    drain(mic_q)
                    vad.reset()
                    detector.reset()
                    continue

                if chunk.shape != (WINDOW,):
                    print(
                        f"[audio] Expected a {WINDOW}-sample frame, got {chunk.shape}.",
                        file=sys.stderr,
                    )
                    vad.reset()
                    detector.reset()
                    continue

                event, audio = detector.process(chunk, vad(chunk))
                if event == "start":
                    print("[speech...]")
                elif event == "end":
                    vad.reset()
                    if audio is None:
                        print("  [too short, ignored]")
                    else:
                        print(f"  [captured {len(audio) / SAMPLE_RATE:.1f}s -> translating]")
                        work_q.put(audio)
    except KeyboardInterrupt:
        print("\nStopping...")
    except sd.PortAudioError as exc:
        print(f"Audio device error: {exc}\nTry --list-devices and pick another --input-device.")
    finally:
        work_q.put(None)


if __name__ == "__main__":
    main()
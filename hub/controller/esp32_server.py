#!/usr/bin/env python3
"""TCP bridge: ESP32 wearable <-> offline Spanish -> English translator (run on the Pi).

The ESP32 streams speech-only microphone audio to this server and plays the
translated audio the server sends back. Everything else happens here:

    ESP32 --(TCP, 16 kHz s16 mono, 20 ms frames)--> utterance detection (offline.py's
    SileroVAD + UtteranceDetector) -> main_translator.run_pipeline_on_audio
    (Whisper -> OPUS-MT -> Piper) --> ESP32

Wire format (matches firmware net_stream.c): each frame is a uint32 little-endian
byte length followed by that many bytes of PCM.
    ESP32 -> Pi : 640-byte speech frames (20 ms); the firmware omits silence.
    Pi -> ESP32 : 640-byte frames, then a frame with length 0 as end marker.

Detection modes:
    --detect timeout  (default) for this firmware: speech-only frames end after
                      --utterance-gap-ms with no frames.
    --detect silero   for a continuous audio stream that includes silence.

Usage:
    python hub/controller/esp32_server.py
    python hub/controller/esp32_server.py --save-input
"""
from __future__ import annotations

import argparse
import select
import signal
import socket
import struct
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

CONTROLLER_DIR = Path(__file__).resolve().parent
EDGE_DIR = CONTROLLER_DIR.parent / "edge"
if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

SAMPLE_RATE = 16_000
FRAME_BYTES = 640            # 320 samples = 20 ms, what the firmware plays per frame
MAX_FRAME_BYTES = 64_000     # sanity limit for an incoming length prefix
STOP_EVENT = threading.Event()


# --------------------------------------------------------------------------- #
# Framing helpers
# --------------------------------------------------------------------------- #
def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        if STOP_EVENT.is_set():
            raise ConnectionError("server stopping")
        try:
            chunk = conn.recv(n - len(buf))
        except socket.timeout:
            continue
        if not chunk:
            raise ConnectionError("ESP32 closed the connection")
        buf += chunk
    return bytes(buf)


def recv_frame(conn: socket.socket) -> bytes:
    n = struct.unpack("<I", recv_exact(conn, 4))[0]
    if n > MAX_FRAME_BYTES:
        raise ConnectionError(f"bad frame length {n}")
    return recv_exact(conn, n) if n else b""


def read_wav_as_pcm16k(path: str) -> bytes:
    """Read a WAV file and return 16 kHz, 16-bit, mono PCM bytes."""
    with wave.open(path, "rb") as wf:
        rate, ch, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit WAV, got {8 * width}-bit: {path}")
    data = np.frombuffer(raw, dtype="<i2")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if rate != SAMPLE_RATE and len(data):
        n = int(round(len(data) * SAMPLE_RATE / rate))
        data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data)
    return np.clip(data, -32768, 32767).astype("<i2").tobytes()


def send_audio(conn: socket.socket, pcm: bytes) -> int:
    """Send PCM as 640-byte frames plus the empty end-of-utterance frame.
    The last frame is zero-padded because the firmware plays whole frames only."""
    if len(pcm) % FRAME_BYTES:
        pcm += b"\x00" * (FRAME_BYTES - len(pcm) % FRAME_BYTES)
    header = struct.pack("<I", FRAME_BYTES)
    out = bytearray()
    for i in range(0, len(pcm), FRAME_BYTES):
        out += header + pcm[i:i + FRAME_BYTES]
    out += struct.pack("<I", 0)
    conn.sendall(out)
    return len(pcm) // FRAME_BYTES


def save_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)


# --------------------------------------------------------------------------- #
# Translation of one utterance
# --------------------------------------------------------------------------- #
def translate_and_reply(conn, audio: np.ndarray, args, run_pipeline) -> None:
    print(f"  [utterance {len(audio) / SAMPLE_RATE:.1f}s -> translating]", flush=True)
    if args.save_input:
        save_wav(EDGE_DIR / "audio_output" / "esp32_input.wav", audio)

    t0 = time.perf_counter()
    res = run_pipeline(audio, SAMPLE_RATE)
    if not res.get("output_audio"):
        print("  [no speech recognised]", flush=True)
        return

    m = res.get("metrics", {})
    print(f"  ES: {res.get('transcript', '')}")
    print(f"  EN: {res.get('translation', '')}")
    if m:
        print(f"      (STT {m.get('stt_latency', 0):.2f}s | NMT {m.get('nmt_latency', 0):.2f}s | "
              f"TTS {m.get('tts_latency', 0):.2f}s | total {m.get('total_latency', 0):.2f}s)")

    frames = send_audio(conn, read_wav_as_pcm16k(res["output_audio"]))
    print(f"  [sent {frames} frames, {time.perf_counter() - t0:.2f}s after the utterance ended]",
          flush=True)


# --------------------------------------------------------------------------- #
# Utterance detection
# --------------------------------------------------------------------------- #
class SileroSegmenter:
    """Finds utterances in the continuous stream with offline.py's detector."""

    def __init__(self, args):
        from offline import SileroVAD, UtteranceDetector, find_vad_model, WINDOW
        self.window = WINDOW
        self.vad = SileroVAD(find_vad_model(args.vad_model))
        self.det = UtteranceDetector(threshold=args.threshold,
                                     min_silence_ms=args.min_silence_ms,
                                     min_speech_ms=args.min_speech_ms)
        self.buf = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        self.buf = self.buf[:0]
        self.vad.reset()
        self.det.reset()

    def feed(self, pcm: bytes):
        """Yield each finished utterance (float32) found in this chunk."""
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        self.buf = np.concatenate([self.buf, x])
        while len(self.buf) >= self.window:
            frame, self.buf = self.buf[:self.window], self.buf[self.window:]
            event, audio = self.det.process(frame, self.vad(frame))
            if event == "start":
                print("[speech...]", flush=True)
            elif event == "end":
                self.vad.reset()
                if audio is None:
                    print("  [too short, ignored]", flush=True)
                else:
                    yield audio


def serve_silero(conn, args, run_pipeline) -> None:
    seg = SileroSegmenter(args)
    busy = threading.Event()   # set while an utterance is being translated and played

    def worker(audio):
        try:
            translate_and_reply(conn, audio, args, run_pipeline)
        except Exception as exc:  # keep the link alive on any pipeline error
            print(f"  [pipeline error] {exc}", file=sys.stderr, flush=True)
        finally:
            seg.reset()        # start clean after our own reply, like offline.py
            busy.clear()

    while not STOP_EVENT.is_set():
        pcm = recv_frame(conn)
        if busy.is_set() or not pcm:
            continue           # keep reading so the ESP32's send never stalls
        for audio in seg.feed(pcm):
            busy.set()
            threading.Thread(target=worker, args=(audio,), daemon=True).start()
            break


def serve_timeout(conn, args, run_pipeline) -> None:
    pcm = bytearray()
    busy = threading.Event()
    last_frame_at = 0.0
    gap_seconds = args.utterance_gap_ms / 1000.0

    def worker(audio):
        try:
            translate_and_reply(conn, audio, args, run_pipeline)
        except Exception as exc:
            print(f"  [pipeline error] {exc}", file=sys.stderr, flush=True)
        finally:
            busy.clear()

    while not STOP_EVENT.is_set():
        timeout = 0.5
        if pcm:
            timeout = min(timeout, max(0.0, gap_seconds - (time.monotonic() - last_frame_at)))
        ready, _, _ = select.select([conn], [], [], timeout)
        if not ready:
            if not pcm or time.monotonic() - last_frame_at < gap_seconds:
                continue
            data, pcm = bytes(pcm), bytearray()
            if len(data) / 2 / SAMPLE_RATE < args.min_seconds:
                print("  [too short, ignored]", flush=True)
                continue
            audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            busy.set()
            threading.Thread(target=worker, args=(audio,), daemon=True).start()
            continue
        frame = recv_frame(conn)
        if frame and not busy.is_set():
            pcm += frame
            last_frame_at = time.monotonic()


def request_shutdown(signum, frame) -> None:
    STOP_EVENT.set()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    p = argparse.ArgumentParser(description="ESP32 <-> offline ES->EN translation bridge")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5005, help="must match SERVER_PORT in config.h")
    p.add_argument("--detect", choices=["silero", "timeout"], default="timeout",
                   help="timeout for this speech-only firmware; silero for continuous audio")
    p.add_argument("--vad-model", default=None, help="path to silero_vad.onnx")
    p.add_argument("--threshold", type=float, default=0.5, help="Silero speech probability threshold")
    p.add_argument("--min-silence-ms", type=int, default=600, help="silence that ends an utterance")
    p.add_argument("--min-speech-ms", type=int, default=250, help="ignore bursts shorter than this")
    p.add_argument("--utterance-gap-ms", type=int, default=800,
                   help="timeout mode only: gap with no frames that ends an utterance")
    p.add_argument("--min-seconds", type=float, default=0.4, help="timeout mode only")
    p.add_argument("--save-input", action="store_true",
                   help="save each received utterance to edge/audio_output/esp32_input.wav")
    args = p.parse_args()

    print("Loading translation models...")
    from main_translator import run_pipeline_on_audio, warmup  # noqa: E402
    warmup()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    srv.settimeout(0.5)
    serve = serve_silero if args.detect == "silero" else serve_timeout
    print(f"Waiting for the ESP32 on port {args.port} ({args.detect} detection, Ctrl+C to quit)")

    previous_sigint_handler = signal.signal(signal.SIGINT, request_shutdown)
    try:
        while not STOP_EVENT.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                if STOP_EVENT.is_set():
                    break
                raise
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            conn.settimeout(0.5)
            print(f"ESP32 connected from {addr[0]}")
            try:
                serve(conn, args, run_pipeline_on_audio)
            except (ConnectionError, OSError) as exc:
                if not STOP_EVENT.is_set():
                    print(f"ESP32 link closed: {exc}")
            finally:
                conn.close()
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)
        print("\nStopping...")
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
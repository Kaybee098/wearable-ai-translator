import subprocess
from pathlib import Path
import re
import os
import tempfile
import wave

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXE_PATH = SCRIPT_DIR / "Whisper" / "whisper-cli.exe"
MODEL_PATH = SCRIPT_DIR / "ggml-base-q5_1.bin"


def clean_text(raw_text: str) -> str:
    """Removes bracketed timestamps, metadata lines, and excess whitespace."""
    # Strip bracketed timestamp formats like [00:00:00,000 --> 00:00:05,480] or [00:00:00.000 --> ...]
    cleaned = re.sub(
        r"\[\d{2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,\.]\d{3}\]\s*",
        "",
        raw_text,
    )
    # Remove any extra empty lines or trailing spaces
    return cleaned.strip()


def transcribe_audio(file_path: str, lang: str = "es") -> str:
    input_path = Path(file_path)
    if not input_path.is_absolute():
        input_path = SCRIPT_DIR / input_path
    input_path = input_path.resolve()

    if not EXE_PATH.exists():
        raise FileNotFoundError(f"Executable not found: {EXE_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")


    # Pass a targeted prompt that primes domain entities, names, and regional context
    command = [
        str(EXE_PATH),
        "-m", str(MODEL_PATH),
        "-bs", "1",
        "-nfa",
        "-t", "4",
        "--no-prints",
        "-l", lang,
    ]
    if lang == "es":
        command.extend([
            "--prompt",
            "Emily Temple-Wood, Chicago, Wikipedia, wikipedista.",
        ])
    command.extend(["-nt", "-f", str(input_path)])

    result = subprocess.run(
        command,
        cwd=SCRIPT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    if result.returncode != 0:
        details = result.stderr.strip() or result.stdout.strip() or "no diagnostic output"
        raise RuntimeError(f"Whisper failed with exit code {result.returncode}: {details}")

    # Pass the captured stdout through the regex cleaner
    return clean_text(result.stdout)

def transcribe_array(
    audio: np.ndarray, sample_rate: int = 16_000, lang: str = "es"
) -> str:
    """Transcribe an in-memory mono float32 array (range -1..1).

    whisper-cli only accepts files, so the array is written to a temporary
    16-bit WAV, transcribed, then deleted.
    """
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    fd, tmp_name = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        with wave.open(tmp_name, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        return transcribe_audio(tmp_name, lang=lang)
    finally:
        try:
            os.remove(tmp_name)
        except OSError:
            pass

if __name__ == "__main__":
    print(transcribe_audio("test_audio1.wav"))
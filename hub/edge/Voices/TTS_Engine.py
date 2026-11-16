import subprocess
from pathlib import Path
from typing import Optional

# Paths configuration relative to TTS_Engine.py
BASE_DIR = Path(__file__).resolve().parent
PIPER_EXE = BASE_DIR / "piper" / "piper.exe"
VOICE_MODEL = BASE_DIR / "en_US-ryan-low.onnx"
SPANISH_VOICE_MODEL = BASE_DIR / "es_MX-ald-medium.onnx"
OUTPUT_DIR = BASE_DIR.parent / "audio_output"


def text_to_speech(
    text: str,
    output_name: str = "translated_speech.wav",
    voice_model: Optional[Path] = None,
) -> str:
    """Synthesizes speech from input text using the offline Piper TTS binary.

    Returns the absolute path to the generated WAV file as a string.
    """
    if not PIPER_EXE.exists():
        raise FileNotFoundError(f"Piper executable not found at: {PIPER_EXE}")
    selected_voice = voice_model or VOICE_MODEL
    if not selected_voice.exists():
        raise FileNotFoundError(f"Voice model (.onnx) not found at: {selected_voice}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_wav = OUTPUT_DIR / output_name

    cmd = [
        str(PIPER_EXE),
        "--model",
        str(selected_voice),
        "--output_file",
        str(output_wav),
    ]

    # Feed text into Piper stdin
    subprocess.run(
        cmd,
        input=text,
        text=True,
        capture_output=True,
        check=True,
    )

    return str(output_wav)


if __name__ == "__main__":
    test_text = "The offline Piper text to speech engine is working properly."
    out = text_to_speech(test_text)
    print(f"Generated audio successfully at: {out}")
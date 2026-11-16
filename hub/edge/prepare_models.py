"""Download local runtime assets and build the CTranslate2 translation models.

Run from the repository root with:
    python hub/edge/prepare_models.py
"""
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

EDGE_DIR = Path(__file__).resolve().parent
TRANSCRIBER_DIR = EDGE_DIR / "Transcriber"
WHISPER_DIR = TRANSCRIBER_DIR / "Whisper"
TRANSLATOR_DIR = EDGE_DIR / "Translator"
VOICES_DIR = EDGE_DIR / "Voices"
PIPER_DIR = VOICES_DIR / "piper"

WHISPER_ARCHIVE_URL = (
    "https://github.com/ggml-org/whisper.cpp/releases/download/"
    "v1.7.6/whisper-bin-x64.zip"
)
PIPER_ARCHIVE_URL = (
    "https://github.com/rhasspy/piper/releases/download/"
    "2023.11.14-2/piper_windows_amd64.zip"
)

DOWNLOADS = (
    (
        "Whisper base model",
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"
        "ggml-base-q5_1.bin",
        TRANSCRIBER_DIR / "ggml-base-q5_1.bin",
    ),
    (
        "Silero VAD model",
        "https://raw.githubusercontent.com/snakers4/silero-vad/master/"
        "src/silero_vad/data/silero_vad.onnx",
        EDGE_DIR / "silero_vad.onnx",
    ),
    (
        "English Piper voice",
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
        "en/en_US/ryan/low/en_US-ryan-low.onnx",
        VOICES_DIR / "en_US-ryan-low.onnx",
    ),
    (
        "English Piper voice configuration",
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
        "en/en_US/ryan/low/en_US-ryan-low.onnx.json",
        VOICES_DIR / "en_US-ryan-low.onnx.json",
    ),
    (
        "Spanish Piper voice",
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
        "es/es_MX/ald/medium/es_MX-ald-medium.onnx",
        VOICES_DIR / "es_MX-ald-medium.onnx",
    ),
    (
        "Spanish Piper voice configuration",
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
        "es/es_MX/ald/medium/es_MX-ald-medium.onnx.json",
        VOICES_DIR / "es_MX-ald-medium.onnx.json",
    ),
)

CONVERSIONS = (
    (
        TRANSLATOR_DIR / "convert_mach_trans.py",
        TRANSLATOR_DIR / "opus-mt-es-en-int8",
    ),
    (
        TRANSLATOR_DIR / "convert_en_es.py",
        TRANSLATOR_DIR / "opus-mt-en-es-int8",
    ),
)


def download_file(label: str, url: str, destination: Path, force: bool) -> None:
    if destination.is_file() and destination.stat().st_size and not force:
        print(f"Already present: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_path = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "wearable-ai-translator-model-setup"},
    )
    print(f"Downloading {label}...")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with partial_path.open("wb") as output:
                shutil.copyfileobj(response, output)
        if not partial_path.stat().st_size:
            raise RuntimeError(f"Download produced an empty file: {url}")
        partial_path.replace(destination)
    except Exception:
        partial_path.unlink(missing_ok=True)
        raise


def extract_bundle(
    url: str, destination: Path, required_executable: str, force: bool
) -> None:
    executable = destination / required_executable
    if executable.is_file() and not force:
        print(f"Already present: {executable}")
        return

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wearable-translator-") as temp_dir:
        temp_path = Path(temp_dir)
        archive_path = temp_path / "bundle.zip"
        download_file("runtime bundle", url, archive_path, force=True)
        unpacked_path = temp_path / "unpacked"
        unpacked_path.mkdir()
        unpacked_root = unpacked_path.resolve()

        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                member_path = (unpacked_path / member.filename).resolve()
                if not member_path.is_relative_to(unpacked_root):
                    raise RuntimeError(f"Unsafe path in downloaded archive: {member.filename}")
            archive.extractall(unpacked_path)

        matches = list(unpacked_path.rglob(required_executable))
        if not matches:
            raise FileNotFoundError(
                f"{required_executable} was not found in downloaded bundle {url}"
            )
        shutil.copytree(matches[0].parent, destination, dirs_exist_ok=True)


def model_is_converted(model_dir: Path) -> bool:
    return all(
        (model_dir / name).is_file()
        for name in ("model.bin", "source.spm", "target.spm", "tokenizer_config.json")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download local models and Whisper/Piper runtime files."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="redownload asset files and rebuild both translation models",
    )
    args = parser.parse_args()

    if platform.system() != "Windows" or platform.machine().lower() not in {
        "amd64",
        "x86_64",
    }:
        raise SystemExit("Model setup currently supports 64-bit Windows only.")

    extract_bundle(WHISPER_ARCHIVE_URL, WHISPER_DIR, "whisper-cli.exe", args.force)
    extract_bundle(PIPER_ARCHIVE_URL, PIPER_DIR, "piper.exe", args.force)

    for label, url, destination in DOWNLOADS:
        download_file(label, url, destination, force=args.force)

    for script, model_dir in CONVERSIONS:
        if model_is_converted(model_dir) and not args.force:
            print(f"Already converted: {model_dir}")
            continue
        print(f"Converting translation model into {model_dir}...")
        subprocess.run([sys.executable, str(script)], check=True)

    print("All local models and runtime files are ready.")


if __name__ == "__main__":
    main()

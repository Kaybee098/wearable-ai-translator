# wearable-ai-translator
AI-powered wearable translation device


# Step 1 Download and install Python 3.11 or 3.12
Do NOT use Python 3.14 — it has SSL issues with Google APIs

Go to python.org/downloads → download Python 3.12 and install
Confirm it installed correctly:
python --version

# Step 2 Install everything with one command
- python -m pip install openai requests gtts pyttsx3 python-dotenv sacrebleu openai-whisper


• openai — Whisper API for speech-to-text
• requests — Google Translate REST API calls
• gtts — Google Text-to-Speech
• pyttsx3 — offline TTS fallback
• python-dotenv — reads API keys from .env file
• sacrebleu — BLEU scoring for accuracy tests
• openai-whisper — local Whisper model fallback

# Step 3 Confirm both keys are being read
- python -c "from dotenv import load_dotenv; import os; load_dotenv('hub/cloud/.env'); print('OpenAI:', 'FOUND' if os.getenv('OPENAI_API_KEY') else 'MISSING'); print('Google:', 'FOUND' if os.getenv('GOOGLE_TRANSLATE_API_KEY') else 'MISSING')"


Expected output: OpenAI: FOUND · Google: FOUND

# Step 4 Point the pipeline at one of the test audio clips
For Spanish clips:
- python hub/cloud/pipeline.py docs/test-audio/spanish/01_Speaker.wav --lang es


For Afrikaans clips:
- python hub/cloud/pipeline.py docs/test-audio/afrikaans/afr_01_However.wav --lang af


# Current project guide

The instructions above are kept for compatibility with the original project
setup. For the live translator and the current code under `hub`, use the
installation steps and commands below. The hybrid controller's offline
fallback is Spanish-to-English. The bilingual desktop app supports offline
English-to-Spanish as well, using its own local translation and Spanish voice
models. The Step 4 `docs/test-audio` examples refer to an older layout and may
not exist in this checkout; current sample audio is located under
`hub\edge\Transcriber`.

## What the project does

This repository contains speech detection, speech recognition, translation and
speech output components for a wearable translator prototype. Its main live
runtime is `hub\controller\hybrid.py`, which routes captured speech between
cloud and offline processing in one process:

| Network and configuration | Processing path |
| --- | --- | --- |
| Internet and both API keys are available | WebRTC VAD captures speech; OpenAI Whisper and Google Translate process it; Piper speaks the English translation |
| Internet is unavailable or cloud processing fails | The captured sentence is passed to the local Spanish-to-English Whisper, CTranslate2/OPUS-MT, and Piper pipeline |

The microphone capture loop stays in the same process while routing changes.
Press Ctrl+C in the terminal running `hybrid.py` to stop it.

To keep the local Spanish-to-English model warm and fall back per sentence
instead of switching child processes, run:

```powershell
python hub\controller\hybrid.py --warm-standby
```

The controller warms the offline translator at startup, gives cloud
transcription and translation up to 3.8 seconds per captured sentence, and
sends the same audio to the local translator if cloud processing fails or
exceeds that limit. Its offline fallback supports Spanish-to-English.

Internet connectivity alone is not enough to use the online program: both the
OpenAI and Google Translate API keys must also be configured. If either key is
missing, `hybrid.py` starts in offline mode. The offline live translator is
Spanish-to-English.

## Main files and folders

```text
hub\cloud\
|-- online.py                 Online live capture and speech detection
|-- pipeline.py               File-based cloud pipeline used by online.py
|-- dashboard.py              Performance dashboard
|-- latency_profiler.py       Pipeline latency/benchmark utility
|-- reverse_pipeline.py       Reverse translation pipeline utilities
|-- reverse_vad.py            Reverse-direction voice activity pipeline
`-- test_*.py                 API, transcription and scoring utilities

hub\controller\
`-- hybrid.py                 Connectivity supervisor; launches cloud or edge

hub\edge\
|-- offline.py                Offline live capture and translation
|-- main_translator.py        Offline pipeline used by offline.py
|-- prepare_models.py         Downloads local runtime files and converts models
|-- silero_vad.onnx           Downloaded offline speech-detection model
|-- Transcriber\
|   |-- transcribe_engine.py  Python wrapper around local whisper.cpp
|   |-- Whisper\              Downloaded whisper-cli.exe and required DLLs
|   `-- ggml-base-q5_1.bin    Downloaded local Whisper speech-recognition model
|   |-- test_audio1.wav
|   `-- test_audio2.wav
|-- Translator\
|   |-- translate_engine.py  Local Spanish-to-English OPUS-MT wrapper
|   |-- translate_engine_en_es.py  Local English-to-Spanish OPUS-MT wrapper
|   |-- opus-mt-es-en-int8\   Downloaded Spanish-to-English model and tokenizer
|   `-- opus-mt-en-es-int8\   Downloaded English-to-Spanish model and tokenizer
`-- Voices\
    |-- TTS_Engine.py         Piper wrapper for generated WAV files
    |-- piper\                Downloaded Piper executable and runtime libraries
    |-- en_US-ryan-low.onnx  Downloaded English speech voice
    `-- es_MX-ald-medium.onnx  Downloaded Mexican-Spanish speech voice
```

Model weights, Whisper/Piper runtime files, API keys, and audio files are not
stored in Git. From the repository root, install the Python dependencies and
run the setup script to download the local assets and build both translation
models:

```powershell
python -m pip install -r requirements.txt
python hub\edge\prepare_models.py
```

The setup script currently supports 64-bit Windows. It downloads the Whisper
and Piper runtime bundles, the Whisper, Silero VAD, and Piper voice models, and
converts the two OPUS-MT models to INT8. It does not use or include API keys.
Use `--force` to redownload the files and rebuild the translation models.
The bilingual desktop app also supports offline English-to-Spanish speech
translation using Helsinki-NLP OPUS-MT and the local Piper Spanish voice. To
rebuild that quantized translation model, run
`python hub\edge\Translator\convert_en_es.py` from the repository root.
## Installation on Windows

Use Python 3.11 or 3.12 as described in the original setup section. From the
repository root, create and activate a virtual environment, then install the
declared dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, either allow activation for your
user according to your organization's policy or run the virtual environment's
Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` includes the current live and offline runtime packages, plus
dependencies used by the older reverse pipeline and evaluation scripts. The
original one-line `pip install` command above does not install every package
needed by `hybrid.py`, `online.py`, and `offline.py`; prefer the requirements-file
installation here.

Audio devices must be available to Windows and supported by PortAudio/PyAudio.
Some machines may need to install a compatible PyAudio wheel if the PyAudio
installation step reports an error.

## Configure API keys for online mode

Create `hub\cloud\.env` (or put the file in the repository root) with your own
keys:

```dotenv
OPENAI_API_KEY=your_openai_api_key
GOOGLE_TRANSLATE_API_KEY=your_google_translate_api_key
```

`GOOGLE_API_KEY` is also accepted in place of `GOOGLE_TRANSLATE_API_KEY`.
Ensure the Google Cloud project has the Cloud Translation API enabled and that
your OpenAI account can access audio transcription. Do not commit `.env` or
share its contents.

## Run the live translator

From the repository root:

```powershell
python hub\controller\hybrid.py
```

The supervisor prints whether it is starting its online or offline child, and
prints a message when it switches modes. Press Ctrl+C once in the supervisor
terminal to stop the session.

Useful options:

```powershell
# Show audio devices
python hub\controller\hybrid.py --list-devices

# Select audio devices by numeric device index
python hub\controller\hybrid.py --input-device 1 --output-device 2

# Always use the local offline application; no internet/API keys required
python hub\controller\hybrid.py --force-offline

# Always use the online application (requires both API keys)
python hub\controller\hybrid.py --force-online

# Print recognized Spanish text as well as the English translation
python hub\controller\hybrid.py --show-transcript
```

You can also launch either application directly:

```powershell
# Directly run the offline translator
python hub\edge\offline.py

# Directly run online capture and pipeline (requires internet and API keys)
python hub\cloud\online.py --lang es
```

Use `python hub\controller\hybrid.py --help`, `python hub\edge\offline.py --help`,
or `python hub\cloud\online.py --help` to see all options. `--force-online`
selects the online program; it does not provide offline translation if the
online APIs fail. Run the default hybrid mode for connectivity-based selection.

## Run the ESP32 wearable

The ESP32 uses the same offline Spanish-to-English pipeline, but connects over
Wi-Fi instead of using the PC microphone. Configure `WIFI_SSID`, `WIFI_PASS`,
and `SERVER_IP` in the
[firmware `config.h`](./hub/firmware/AI-Audio-Translator/main/config.h) for
your 2.4 GHz Wi-Fi network and the PC's IPv4 address. The ESP32 and PC must be
on that same network.

Start the bridge from the repository root and keep it running:

```powershell
.\.venv\Scripts\python.exe hub\controller\hybrid.py --esp32
```

Then build and flash the firmware with ESP-IDF 6.1. Detailed setup and commands
are in the [firmware guide](./hub/firmware/AI-Audio-Translator/README.md).
The bridge's default timeout detector matches the firmware, which transmits
speech-only audio. Start a session by touching GPIO4 to GND. This ESP32 path is
offline Spanish-to-English; it does not use the cloud mode selected by regular
`hybrid.py`.

## Run a file-based pipeline

The cloud pipeline can process an audio file or a built-in demo sentence:

```powershell
python hub\cloud\pipeline.py --demo --lang es
$audioFile = (Resolve-Path .\hub\edge\Transcriber\test_audio1.wav).Path
python hub\cloud\pipeline.py $audioFile --lang es
```

This file-based pipeline is not the live connectivity supervisor. Its speech
recognition can use the OpenAI API or local Whisper, but translation uses the
Google Translate API. For a fully offline live session, use
`hybrid.py --force-offline` or `offline.py`.

The local batch pipeline in `hub\edge\main_translator.py` uses the local Whisper,
translation and Piper components:

```powershell
python hub\edge\main_translator.py
```

It uses the default test clip under `hub\edge\Transcriber` unless a different
audio path is supplied. The local translation model is Spanish-to-English.

## Dependencies at a glance

The packages in `requirements.txt` cover these parts of the project:

- **Online APIs and configuration:** `openai`, `requests`, `python-dotenv`.
- **Microphone capture and VAD:** `sounddevice`, `webrtcvad-wheels`, and
  `PyAudio` (used by `online.py`).
- **Offline speech recognition and translation:** `numpy`, `onnxruntime`,
  `ctranslate2`, `transformers`, `sentencepiece`, `sacremoses`, and `torch`.
- **Legacy reverse pipeline and evaluation:** `gtts`, `pyttsx3`,
  `openai-whisper`, and `sacrebleu`.

Piper and whisper.cpp are provided as executable/model assets under
`hub\edge`; they are not installed by pip. The actual runtime model assets
also need to remain at the paths expected by their scripts.

## Troubleshooting

- **It starts offline despite having internet:** check that both keys are
  present in `hub\cloud\.env` or the repository-root `.env`. The supervisor
  also needs outbound connections to its connectivity probes on port 443.
- **It switches modes but the child fails to start:** run the selected child
  directly (`offline.py` or `online.py`) to read its startup error. Check Python
  dependencies, microphone permissions and the local model/executable paths.
- **Offline startup reports a missing model:** verify the required Whisper,
  OPUS-MT, Piper and Silero files listed above; pip installation does not
  provide these model assets.
- **No microphone or speaker is selected:** list devices with
  `python hub\controller\hybrid.py --list-devices`, then pass the appropriate
  numeric indices using `--input-device` and `--output-device`.
- **The online translation fails:** check API keys, network access, API
  enablement/billing and the terminal error from `pipeline.py`.
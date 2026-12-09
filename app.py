#!/usr/bin/env python3
"""Bilingual Speech Translator — Mobile Web & PWA Backend.

Serves the mobile-friendly Progressive Web App (PWA) with client-side
offline model downloads (Transformers.js) and cloud APIs (OpenAI Whisper &
Google Translate).

Can be run locally:
    python app.py
Or deployed via Uvicorn / Docker / Render / Railway:
    uvicorn app:app --host 0.0.0.0 --port $PORT
"""
from __future__ import annotations

import html
import io
import json
import mimetypes
import os
import re
import socket
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingMixIn

# ── Load environment variables ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ENV_CANDIDATES = [
    BASE_DIR / ".env",
    BASE_DIR / "hub" / "cloud" / ".env",
]

for env_path in ENV_CANDIDATES:
    if env_path.is_file():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path)
            break
        except ImportError:
            # Fallback dotenv parser if python-dotenv is not installed
            with env_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
            break

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GOOGLE_API_KEY = (
    os.getenv("GOOGLE_TRANSLATE_API_KEY", "").strip()
    or os.getenv("GOOGLE_API_KEY", "").strip()
)
PORT = int(os.getenv("PORT", "8000"))
GOOGLE_TRANSLATE_URL = "https://translation.googleapis.com/language/translate/v2"


# ── Translation Logic ───────────────────────────────────────────────────────
def cloud_translate(text: str, source_lang: str, target_lang: str) -> dict:
    """Translate text using the Google Translate v2 REST API."""
    if not text or not text.strip():
        return {"translation": "", "elapsed": 0.0}

    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_TRANSLATE_API_KEY is not configured on the server.")

    t0 = time.perf_counter()
    params = urllib.parse.urlencode({"key": GOOGLE_API_KEY})
    url = f"{GOOGLE_TRANSLATE_URL}?{params}"
    payload = json.dumps({
        "q": text.strip(),
        "source": source_lang,
        "target": target_lang,
        "format": "text",
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    if "data" not in data or not data["data"].get("translations"):
        raise RuntimeError(f"Google Translate API error: {data}")

    translation = html.unescape(data["data"]["translations"][0]["translatedText"])
    elapsed = time.perf_counter() - t0
    return {"translation": translation, "elapsed": round(elapsed, 3), "backend": "google-translate"}


def cloud_transcribe(audio_bytes: bytes, filename: str, lang: str) -> dict:
    """Transcribe audio bytes using OpenAI's Whisper API."""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not configured on the server.")

    t0 = time.perf_counter()
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)

    # Determine audio extension/mime
    ext = ".webm"
    if "wav" in filename.lower():
        ext = ".wav"
    elif "mp4" in filename.lower() or "m4a" in filename.lower():
        ext = ".mp4"
    elif "ogg" in filename.lower():
        ext = ".ogg"

    buf = io.BytesIO(audio_bytes)
    buf.name = f"audio{ext}"

    response = client.audio.transcriptions.create(
        model="whisper-1",
        file=buf,
        language=lang,
        response_format="text",
    )
    transcript = response.strip()
    elapsed = time.perf_counter() - t0
    return {"transcript": transcript, "elapsed": round(elapsed, 3), "backend": "openai-whisper"}


def cloud_tts(text: str, lang: str) -> bytes:
    """Synthesize speech using gTTS and return MP3 bytes."""
    from gtts import gTTS
    mp3_buf = io.BytesIO()
    # es for Spanish, en for English
    tts_lang = "es" if lang.startswith("es") else "en"
    tts = gTTS(text=text, lang=tts_lang)
    tts.write_to_fp(mp3_buf)
    mp3_buf.seek(0)
    return mp3_buf.read()


def get_status() -> dict:
    """Return backend capabilities and API configuration status."""
    return {
        "status": "ok",
        "cloud_available": bool(OPENAI_API_KEY and GOOGLE_API_KEY),
        "openai_available": bool(OPENAI_API_KEY),
        "google_translate_available": bool(GOOGLE_API_KEY),
        "directions": [
            {"source": "es", "target": "en", "label": "Spanish → English"},
            {"source": "en", "target": "es", "label": "English → Spanish"},
        ],
        "offline_models": {
            "translation_es_en": "Xenova/opus-mt-es-en",
            "translation_en_es": "Xenova/opus-mt-en-es",
            "transcription": "onnx-community/whisper-tiny",
        },
    }


# ── Built-in Standard HTTP Handler ──────────────────────────────────────────
class BilingualHandler(SimpleHTTPRequestHandler):
    """Threaded HTTP handler that serves PWA static files and handles API calls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def end_headers(self) -> None:
        # Enable CORS and PWA service-worker headers
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        if self.path.endswith("sw.js"):
            self.send_header("Service-Worker-Allowed", "/")
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(get_status()).encode("utf-8"))
            return

        # Redirect root or serve static files
        if parsed.path in ("", "/"):
            self.path = "/index.html"

        super().do_GET()

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", 0))

        if parsed.path == "/api/translate":
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body.decode("utf-8"))
                text = data.get("text", "")
                src = data.get("source_lang", "es")
                tgt = data.get("target_lang", "en")
                result = cloud_translate(text, src, tgt)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(result).encode("utf-8"))
            except Exception as exc:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            return

        if parsed.path == "/api/tts":
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body.decode("utf-8"))
                text = data.get("text", "")
                lang = data.get("lang", "en")
                audio_bytes = cloud_tts(text, lang)
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Content-Length", str(len(audio_bytes)))
                self.end_headers()
                self.wfile.write(audio_bytes)
            except Exception as exc:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            return

        if parsed.path == "/api/transcribe":
            content_type = self.headers.get("Content-Type", "")
            query_params = urllib.parse.parse_qs(parsed.query)
            lang = query_params.get("lang", ["es"])[0]

            try:
                # Handle multipart/form-data or raw audio payload
                if "multipart/form-data" in content_type:
                    boundary_match = re.search(r"boundary=(.+)", content_type)
                    boundary = boundary_match.group(1).encode("utf-8") if boundary_match else None
                    raw_data = self.rfile.read(content_length)

                    if boundary:
                        # Extract first file part
                        parts = raw_data.split(b"--" + boundary)
                        file_bytes = b""
                        filename = "audio.webm"
                        for part in parts:
                            if b'filename="' in part:
                                fn_match = re.search(rb'filename="([^"]+)"', part)
                                if fn_match:
                                    filename = fn_match.group(1).decode("utf-8", "ignore")
                                headers_body = part.split(b"\r\n\r\n", 1)
                                if len(headers_body) == 2:
                                    file_bytes = headers_body[1].rstrip(b"\r\n")
                                    break
                                elif b"\n\n" in part:
                                    file_bytes = part.split(b"\n\n", 1)[1].rstrip(b"\r\n")
                                    break
                    else:
                        file_bytes = raw_data
                        filename = "audio.webm"
                else:
                    file_bytes = self.rfile.read(content_length)
                    filename = "audio.webm"

                result = cloud_transcribe(file_bytes, filename=filename, lang=lang)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(result).encode("utf-8"))
            except Exception as exc:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Multi-threaded HTTP Server for handling concurrent requests."""
    daemon_threads = True


# ── Optional FastAPI App (for Uvicorn / ASGI Deployment) ─────────────────────
try:
    from fastapi import FastAPI, File, Form, UploadFile, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(
        title="Bilingual Speech Translator",
        description="Mobile & PWA Bilingual Translator with Cloud & Offline Support",
        version="2.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/status")
    async def api_status():
        return get_status()

    @app.post("/api/translate")
    async def api_translate(payload: dict):
        text = payload.get("text", "")
        src = payload.get("source_lang", "es")
        tgt = payload.get("target_lang", "en")
        try:
            return cloud_translate(text, src, tgt)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/transcribe")
    async def api_transcribe(file: UploadFile = File(...), lang: str = "es"):
        try:
            audio_data = await file.read()
            return cloud_transcribe(audio_data, file.filename or "audio.webm", lang=lang)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/tts")
    async def api_tts(payload: dict):
        text = payload.get("text", "")
        lang = payload.get("lang", "en")
        try:
            audio = cloud_tts(text, lang)
            return Response(content=audio, media_type="audio/mpeg")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/sw.js")
    async def serve_sw():
        return FileResponse(
            STATIC_DIR / "sw.js",
            media_type="application/javascript",
            headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
        )

    # Mount static assets
    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

except ImportError:
    # FastAPI not installed in current environment; fallback to built-in HTTP server
    app = None


# ── Standalone CLI Runner ───────────────────────────────────────────────────
def run_server(port: int = PORT) -> None:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    server_address = ("0.0.0.0", port)
    httpd = ThreadedHTTPServer(server_address, BilingualHandler)

    # Try to find local LAN IP for phone connection
    lan_ip = "localhost"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        lan_ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass

    print("=" * 65)
    print("  🌍 BILINGUAL AI TRANSLATOR — MOBILE APP SERVER")
    print("=" * 65)
    print(f"  • Local Computer:   http://localhost:{port}")
    print(f"  • Phone (Same WiFi): http://{lan_ip}:{port}")
    print(f"  • Cloud Keys:       OpenAI: {'✓ Configured' if OPENAI_API_KEY else '✗ Missing'} | Google: {'✓ Configured' if GOOGLE_API_KEY else '✗ Missing'}")
    print("  • PWA Support:      Enabled (Installable on Android / Huawei / iOS)")
    print("  • Offline Engine:   Transformers.js ONNX (Downloadable to phone)")
    print("=" * 65)
    print("Press Ctrl+C to stop the server.\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()


if __name__ == "__main__":
    run_server()

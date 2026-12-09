# Bilingual AI Speech Translator 🌐📱

A modern Spanish ⇄ English speech-to-speech translator Progressive Web App (PWA) designed for mobile phones (including Huawei, Android, and iOS). It seamlessly switches between **Cloud APIs** when online and **On-Device AI Models** downloaded directly to your phone storage for 100% offline translation.

---

## ✨ Features

- **Mobile-First Progressive Web App (PWA)**:
  - Install directly to your phone home screen via **"Add to Home Screen"** / **"Install App"**.
  - Works on Huawei (EMUI/HarmonyOS), Android (Chrome, Edge, Samsung Browser), and iOS (Safari).
  - Instant bi-directional language switching (🇪🇸 Spanish ⇄ 🇺🇸 English).
  - Push-to-talk microphone recording and optional direct text input.

- **🌐 Online Mode (Cloud Acceleration)**:
  - **Speech-to-Text**: OpenAI Whisper API (`whisper-1`) for high accuracy.
  - **Translation**: Google Translate v2 REST API.
  - **Text-to-Speech**: Streaming high-fidelity audio (gTTS) or native mobile speech synthesis.

- **📴 Offline Mode (Downloadable On-Phone AI)**:
  - **Model Download Manager**: Download quantized ONNX models directly into your phone browser storage (`IndexedDB` / `CacheStorage`).
    - *Spanish ⇄ English Speech Recognition*: Whisper-tiny ONNX (~39 MB)
    - *Spanish → English Translation*: OPUS-MT es-en ONNX (~31 MB)
    - *English → Spanish Translation*: OPUS-MT en-es ONNX (~31 MB)
  - **In-Browser Inference**: Powered by `@huggingface/transformers` (Transformers.js v3) running client-side WebAssembly (WASM) / WebGPU on your phone's processor.
  - **Zero-Latency Offline TTS**: Native mobile `window.speechSynthesis` supporting natural Spanish (`es-MX` / `es-ES`) and English (`en-US` / `en-GB`) voices without extra downloads.
  - Works anywhere without internet, cellular data, or Wi-Fi (flights, subway, remote travel).

---

## 📁 Repository Structure

```text
wearable-ai-translator/
├── app.py                   # FastAPI / HTTP backend server
├── requirements.txt         # Production cloud deployment dependencies
├── requirements-edge.txt    # Optional desktop CLI dependencies
├── Dockerfile               # Container deployment for Render, Railway, HF Spaces
├── render.yaml              # 1-click Render blueprint
├── Procfile                 # Cloud process launcher
├── .env.example             # Environment variables template
├── static/                  # Mobile PWA Frontend
│   ├── index.html           # Touch-friendly bilingual translation interface
│   ├── app.js               # Cloud API client & Transformers.js offline manager
│   ├── style.css            # Responsive mobile dark/slate styling
│   ├── sw.js                # Service Worker for offline PWA caching
│   ├── manifest.json        # PWA manifest for home screen install
│   └── icons/               # High-resolution vector & PWA app icons
└── hub/                     # Translation & recognition modules
    ├── cloud/               # Cloud pipeline & online utilities
    ├── controller/          # Hybrid routing logic
    └── edge/                # Edge pipeline & offline model conversion utilities
```

*(ESP32 firmware and bridge servers have been removed to keep the deployment lightweight and focused on mobile phone usage).*

---

## 🚀 Quick Start: Testing on Your Phone Locally

### 1. Configure API Keys
Create a `.env` file in the project root (or inside `hub/cloud/.env`):
```env
OPENAI_API_KEY=your_openai_api_key_here
GOOGLE_TRANSLATE_API_KEY=your_google_translate_api_key_here
```

### 2. Start the Server
From the repository root:
```bash
python app.py
```
*(Or with Uvicorn: `uvicorn app:app --host 0.0.0.0 --port 8000`)*

The server will display your computer's local network IP address, for example:
```text
=================================================================
  🌍 BILINGUAL AI TRANSLATOR — MOBILE APP SERVER
=================================================================
  • Local Computer:    http://localhost:8000
  • Phone (Same WiFi): http://192.168.1.50:8000
  • Cloud Keys:        OpenAI: ✓ Configured | Google: ✓ Configured
  • PWA Support:       Enabled (Installable on Android / Huawei / iOS)
  • Offline Engine:    Transformers.js ONNX (Downloadable to phone)
=================================================================
```

### 3. Open on Your Phone
1. Connect your phone (e.g. Huawei) to the same Wi-Fi network as your computer.
2. Open Chrome, Edge, or Huawei Browser and visit the URL shown in your terminal (e.g. `http://192.168.1.50:8000`).
3. **Install the App**: Tap your browser's menu (three dots) and tap **"Add to Home screen"** or **"Install app"**. The app will appear on your phone as a standalone application.
4. **Download Offline Models**:
   - Scroll down to the **"Offline Models on Phone"** section.
   - Tap **"Download All Models to Phone"**.
   - Watch the progress bar as the models are downloaded and permanently stored in your phone's browser cache.
5. **Test Offline**: Turn on Airplane Mode or turn off Wi-Fi on your phone and speak or type in Spanish or English — the app translates directly on your phone!

---

## ☁️ Cloud Deployment (Public HTTPS URL)

To access your translator from anywhere without needing your PC on the same Wi-Fi:

### Option A: Render (Recommended — Free Tier)
1. Push your repository to GitHub.
2. Log in to [render.com](https://render.com) and click **New + > Web Service**.
3. Select your repository.
4. Render will automatically detect `render.yaml` or you can configure:
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. In **Environment Variables**, add:
   - `OPENAI_API_KEY` = your OpenAI key
   - `GOOGLE_TRANSLATE_API_KEY` = your Google Translate key
6. Click **Deploy**. Render will provide a live HTTPS URL (e.g. `https://bilingual-translator.onrender.com`).

### Option B: Railway
1. Go to [railway.app](https://railway.app) and click **New Project > Deploy from GitHub repo**.
2. Add your environment variables (`OPENAI_API_KEY`, `GOOGLE_TRANSLATE_API_KEY`).
3. Railway automatically detects the `Dockerfile` and deploys your service.
4. Generate a public domain under service settings.

### Option C: Hugging Face Spaces
1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) with **Docker** SDK.
2. Push this repository.
3. In **Settings > Repository secrets**, add `OPENAI_API_KEY` and `GOOGLE_TRANSLATE_API_KEY`.
4. Your Space is live instantly with an HTTPS web address.

---

## 🔒 Privacy & Local Storage
- Downloaded models are saved locally inside your browser's isolated `CacheStorage` and `IndexedDB`.
- You can clear cached models at any time using the **"Clear Cached Models"** button in the app to free up phone storage.
- When running in Offline mode, no audio, speech, or text ever leaves your phone.

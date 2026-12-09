/**
 * Bilingual AI Translator — Mobile PWA Client Application.
 * Supports online Cloud APIs (OpenAI Whisper + Google Translate)
 * and offline on-device AI (Transformers.js OPUS-MT & Whisper in browser).
 */

// ── App State ───────────────────────────────────────────────────────────────
const state = {
  sourceLang: 'es', // 'es' or 'en'
  targetLang: 'en',
  mode: 'auto', // 'auto', 'cloud', 'offline'
  isRecording: false,
  autoSpeak: true,
  mediaRecorder: null,
  audioChunks: [],
  online: navigator.onLine,
  serverStatus: null,
  lastTranslation: '',
  deferredInstallPrompt: null,
  // Offline Pipelines
  translatorEsEn: null,
  translatorEnEs: null,
  asrPipeline: null,
  modelsDownloaded: {
    stt: false,
    es_en: false,
    en_es: false,
  },
};

// ── DOM Elements ───────────────────────────────────────────────────────────
const elements = {
  networkBadge: document.getElementById('network-badge'),
  networkText: document.getElementById('network-text'),
  pwaInstallBtn: document.getElementById('pwa-install-btn'),
  sourcePill: document.getElementById('source-pill'),
  targetPill: document.getElementById('target-pill'),
  sourceFlag: document.getElementById('source-flag'),
  targetFlag: document.getElementById('target-flag'),
  sourceName: document.getElementById('source-name'),
  targetName: document.getElementById('target-name'),
  swapBtn: document.getElementById('swap-lang-btn'),
  backendMode: document.getElementById('backend-mode'),
  autoSpeak: document.getElementById('auto-speak'),
  promptBanner: document.getElementById('prompt-banner'),
  inputTag: document.getElementById('input-tag'),
  outputTag: document.getElementById('output-tag'),
  transcriptDisplay: document.getElementById('transcript-display'),
  translationDisplay: document.getElementById('translation-display'),
  backendIndicator: document.getElementById('backend-indicator'),
  textInput: document.getElementById('text-input'),
  clearBtn: document.getElementById('clear-btn'),
  speakBtn: document.getElementById('speak-btn'),
  copyBtn: document.getElementById('copy-btn'),
  tabVoice: document.getElementById('tab-voice'),
  tabText: document.getElementById('tab-text'),
  micBtn: document.getElementById('mic-btn'),
  recordingStatus: document.getElementById('recording-status'),
  translateTextBtn: document.getElementById('translate-text-btn'),
  offlineToggle: document.getElementById('offline-toggle'),
  offlineBody: document.getElementById('offline-body'),
  modelsReadyCount: document.getElementById('models-ready-count'),
  statusStt: document.getElementById('status-stt'),
  statusEsEn: document.getElementById('status-es-en'),
  statusEnEs: document.getElementById('status-en-es'),
  progressBox: document.getElementById('progress-box'),
  progressLabel: document.getElementById('progress-label'),
  progressPercent: document.getElementById('progress-percent'),
  progressFill: document.getElementById('progress-fill'),
  downloadAllBtn: document.getElementById('download-all-btn'),
  clearModelsBtn: document.getElementById('clear-models-btn'),
};

// ── PWA & Service Worker Registration ──────────────────────────────────────
if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js').catch((err) => {
      console.warn('Service worker registration failed:', err);
    });
  });
}

window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  state.deferredInstallPrompt = e;
  if (elements.pwaInstallBtn) {
    elements.pwaInstallBtn.style.display = 'inline-flex';
  }
});

elements.pwaInstallBtn?.addEventListener('click', async () => {
  if (state.deferredInstallPrompt) {
    state.deferredInstallPrompt.prompt();
    const { outcome } = await state.deferredInstallPrompt.userChoice;
    if (outcome === 'accepted') {
      elements.pwaInstallBtn.style.display = 'none';
    }
    state.deferredInstallPrompt = null;
  }
});

// ── Network & Server Status ────────────────────────────────────────────────
function updateNetworkStatus() {
  state.online = navigator.onLine;
  if (state.online) {
    elements.networkBadge.className = 'badge badge-online';
    elements.networkText.textContent = 'Online';
  } else {
    elements.networkBadge.className = 'badge badge-offline';
    elements.networkText.textContent = 'Offline';
  }
}

window.addEventListener('online', () => {
  updateNetworkStatus();
  checkServerHealth();
});
window.addEventListener('offline', updateNetworkStatus);

async function checkServerHealth() {
  try {
    const res = await fetch('/api/status', { cache: 'no-store' });
    if (res.ok) {
      state.serverStatus = await res.json();
    }
  } catch (err) {
    state.serverStatus = null;
  }
}

// ── Language Direction Switching ───────────────────────────────────────────
function setLanguageDirection(src, tgt) {
  state.sourceLang = src;
  state.targetLang = tgt;

  const isEs = src === 'es';
  elements.sourceFlag.textContent = isEs ? '🇪🇸' : '🇺🇸';
  elements.sourceName.textContent = isEs ? 'Spanish' : 'English';
  elements.targetFlag.textContent = isEs ? '🇺🇸' : '🇪🇸';
  elements.targetName.textContent = isEs ? 'English' : 'Spanish';

  elements.inputTag.textContent = `Heard (${isEs ? 'Spanish' : 'English'})`;
  elements.outputTag.textContent = `Translation (${isEs ? 'English' : 'Spanish'})`;

  elements.promptBanner.textContent = isEs
    ? 'Speak in Spanish. Translation will play in English.'
    : 'Speak in English. Translation will play in Spanish.';

  elements.textInput.placeholder = isEs ? 'Escribe aquí...' : 'Type here...';
}

elements.swapBtn.addEventListener('click', () => {
  const newSrc = state.sourceLang === 'es' ? 'en' : 'es';
  const newTgt = state.targetLang === 'en' ? 'es' : 'en';
  setLanguageDirection(newSrc, newTgt);
});

// ── Input Mode Tabs (Voice vs Text) ────────────────────────────────────────
elements.tabVoice.addEventListener('click', () => {
  elements.tabVoice.classList.add('active');
  elements.tabText.classList.remove('active');
  elements.transcriptDisplay.style.display = 'block';
  elements.textInput.style.display = 'none';
  elements.micBtn.parentElement.style.display = 'flex';
  elements.translateTextBtn.style.display = 'none';
});

elements.tabText.addEventListener('click', () => {
  elements.tabText.classList.add('active');
  elements.tabVoice.classList.remove('active');
  elements.transcriptDisplay.style.display = 'none';
  elements.textInput.style.display = 'block';
  elements.micBtn.parentElement.style.display = 'none';
  elements.translateTextBtn.style.display = 'block';
  elements.textInput.focus();
});

// ── Mode & Settings Handlers ───────────────────────────────────────────────
elements.backendMode.addEventListener('change', (e) => {
  state.mode = e.target.value;
});

elements.autoSpeak.addEventListener('change', (e) => {
  state.autoSpeak = e.target.checked;
});

elements.clearBtn.addEventListener('click', () => {
  elements.transcriptDisplay.textContent = 'Tap microphone and start speaking...';
  elements.transcriptDisplay.classList.add('placeholder-text');
  elements.textInput.value = '';
  elements.translationDisplay.textContent = 'Translation will appear here...';
  elements.translationDisplay.classList.add('placeholder-text');
  elements.backendIndicator.textContent = 'Ready';
  state.lastTranslation = '';
});

elements.copyBtn.addEventListener('click', async () => {
  if (state.lastTranslation) {
    try {
      await navigator.clipboard.writeText(state.lastTranslation);
      const original = elements.backendIndicator.textContent;
      elements.backendIndicator.textContent = 'Copied!';
      setTimeout(() => {
        elements.backendIndicator.textContent = original;
      }, 1500);
    } catch (err) {}
  }
});

elements.speakBtn.addEventListener('click', () => {
  if (state.lastTranslation) {
    speakText(state.lastTranslation, state.targetLang);
  }
});

// ── Speech Synthesis (TTS) ─────────────────────────────────────────────────
function speakText(text, lang) {
  if (!text || !text.trim()) return;

  // Use browser SpeechSynthesis (works offline on phones, zero latency)
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = lang === 'es' ? 'es-MX' : 'en-US';
    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    // Pick appropriate voice if available
    const voices = window.speechSynthesis.getVoices();
    const matchingVoice = voices.find((v) =>
      v.lang.toLowerCase().startsWith(lang)
    );
    if (matchingVoice) {
      utterance.voice = matchingVoice;
    }

    window.speechSynthesis.speak(utterance);
    return;
  }

  // Cloud TTS fallback if browser synthesis is unavailable
  if (state.online) {
    fetch('/api/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, lang }),
    })
      .then((res) => res.blob())
      .then((blob) => {
        const audioUrl = URL.createObjectURL(blob);
        const audio = new Audio(audioUrl);
        audio.play();
      })
      .catch((err) => console.warn('Cloud TTS error:', err));
  }
}

// ── Translation Dispatcher (Cloud vs Offline) ──────────────────────────────
async function performTranslation(text) {
  if (!text || !text.trim()) return;

  const shouldTryCloud =
    (state.mode === 'auto' && state.online) || state.mode === 'cloud';

  elements.backendIndicator.textContent = 'Translating...';

  // 1. Try Cloud
  if (shouldTryCloud) {
    try {
      const res = await fetch('/api/translate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: text.trim(),
          source_lang: state.sourceLang,
          target_lang: state.targetLang,
        }),
      });

      if (res.ok) {
        const data = await res.json();
        const translation = data.translation;
        displayTranslation(translation, `⚡ Cloud (${data.elapsed}s)`);
        if (state.autoSpeak) speakText(translation, state.targetLang);
        return;
      }
    } catch (err) {
      console.warn('Cloud translation failed, checking offline fallback...', err);
      if (state.mode === 'cloud') {
        elements.backendIndicator.textContent = 'Cloud Error';
        alert('Cloud translation failed: ' + err.message);
        return;
      }
    }
  }

  // 2. Offline On-Device Translation
  elements.backendIndicator.textContent = '📱 On-Device...';
  try {
    const translation = await translateOffline(
      text,
      state.sourceLang,
      state.targetLang
    );
    displayTranslation(translation, '📱 Offline (On-Device)');
    if (state.autoSpeak) speakText(translation, state.targetLang);
  } catch (err) {
    elements.backendIndicator.textContent = 'Offline Error';
    alert(
      'Offline translation model not loaded. Please open "Offline Models on Phone" below and download the models.'
    );
  }
}

function displayTranslation(text, indicator) {
  state.lastTranslation = text;
  elements.translationDisplay.textContent = text;
  elements.translationDisplay.classList.remove('placeholder-text');
  elements.backendIndicator.textContent = indicator;
}

// ── Text Submit Handler ────────────────────────────────────────────────────
elements.translateTextBtn.addEventListener('click', () => {
  const text = elements.textInput.value.trim();
  if (text) {
    elements.transcriptDisplay.textContent = text;
    elements.transcriptDisplay.classList.remove('placeholder-text');
    performTranslation(text);
  }
});

// ── Voice Recording & STT ──────────────────────────────────────────────────
elements.micBtn.addEventListener('click', toggleRecording);

async function toggleRecording() {
  if (state.isRecording) {
    stopRecording();
  } else {
    startRecording();
  }
}

async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.audioChunks = [];

    // Select supported mime type
    let mimeType = 'audio/webm';
    if (MediaRecorder.isTypeSupported('audio/webm;codecs=opus')) {
      mimeType = 'audio/webm;codecs=opus';
    } else if (MediaRecorder.isTypeSupported('audio/mp4')) {
      mimeType = 'audio/mp4';
    }

    state.mediaRecorder = new MediaRecorder(stream, { mimeType });

    state.mediaRecorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        state.audioChunks.push(event.data);
      }
    };

    state.mediaRecorder.onstop = async () => {
      const audioBlob = new Blob(state.audioChunks, { type: mimeType });
      stream.getTracks().forEach((track) => track.stop());
      await processRecordedAudio(audioBlob);
    };

    state.mediaRecorder.start(250);
    state.isRecording = true;
    elements.micBtn.classList.add('recording');
    elements.recordingStatus.textContent = 'Listening... Tap to Stop';
    elements.backendIndicator.textContent = 'Listening';
  } catch (err) {
    console.error('Microphone access denied:', err);
    alert('Microphone access required for speech translation: ' + err.message);
  }
}

function stopRecording() {
  if (state.mediaRecorder && state.isRecording) {
    state.mediaRecorder.stop();
    state.isRecording = false;
    elements.micBtn.classList.remove('recording');
    elements.recordingStatus.textContent = 'Processing audio...';
  }
}

async function processRecordedAudio(audioBlob) {
  elements.recordingStatus.textContent = 'Transcribing...';
  elements.backendIndicator.textContent = 'Transcribing...';

  const shouldTryCloud =
    (state.mode === 'auto' && state.online) || state.mode === 'cloud';

  // 1. Try Cloud Transcription
  if (shouldTryCloud) {
    try {
      const formData = new FormData();
      formData.append('file', audioBlob, 'speech.webm');

      const res = await fetch(`/api/transcribe?lang=${state.sourceLang}`, {
        method: 'POST',
        body: formData,
      });

      if (res.ok) {
        const data = await res.json();
        const transcript = data.transcript;
        if (transcript) {
          elements.transcriptDisplay.textContent = transcript;
          elements.transcriptDisplay.classList.remove('placeholder-text');
          elements.recordingStatus.textContent = 'Tap to Speak';
          await performTranslation(transcript);
          return;
        }
      }
    } catch (err) {
      console.warn('Cloud STT failed, falling back to offline...', err);
      if (state.mode === 'cloud') {
        elements.recordingStatus.textContent = 'Transcription Error';
        alert('Cloud transcription failed: ' + err.message);
        return;
      }
    }
  }

  // 2. Offline On-Device Transcription
  try {
    elements.recordingStatus.textContent = 'Transcribing on device...';
    const transcript = await transcribeOffline(audioBlob, state.sourceLang);
    if (transcript) {
      elements.transcriptDisplay.textContent = transcript;
      elements.transcriptDisplay.classList.remove('placeholder-text');
      elements.recordingStatus.textContent = 'Tap to Speak';
      await performTranslation(transcript);
    } else {
      elements.recordingStatus.textContent = 'No speech detected';
    }
  } catch (err) {
    elements.recordingStatus.textContent = 'Offline STT unready';
    alert(
      'Offline speech recognition model not downloaded. Tap "Offline Models on Phone" below to download.'
    );
  }
}

// ── Offline Transformers.js Model Manager ──────────────────────────────────
let transformersModule = null;

async function getTransformers() {
  if (!transformersModule) {
    // Dynamic import of Transformers.js v3
    transformersModule = await import(
      'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.3.3'
    );
    transformersModule.env.allowLocalModels = false;
    transformersModule.env.useBrowserCache = true;
  }
  return transformersModule;
}

async function translateOffline(text, src, tgt) {
  const { pipeline } = await getTransformers();
  const modelName =
    src === 'es' ? 'Xenova/opus-mt-es-en' : 'Xenova/opus-mt-en-es';

  let pipe = src === 'es' ? state.translatorEsEn : state.translatorEnEs;
  if (!pipe) {
    pipe = await pipeline('translation', modelName, {
      progress_callback: updateProgress,
    });
    if (src === 'es') state.translatorEsEn = pipe;
    else state.translatorEnEs = pipe;
  }

  const output = await pipe(text);
  return output[0]?.translation_text || '';
}

async function transcribeOffline(audioBlob, lang) {
  const { pipeline } = await getTransformers();
  if (!state.asrPipeline) {
    state.asrPipeline = await pipeline(
      'automatic-speech-recognition',
      'onnx-community/whisper-tiny',
      { progress_callback: updateProgress }
    );
  }

  // Convert blob to Float32Array 16kHz audio buffer
  const audioContext = new (window.AudioContext || window.webkitAudioContext)({
    sampleRate: 16000,
  });
  const arrayBuffer = await audioBlob.arrayBuffer();
  const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
  const audioData = audioBuffer.getChannelData(0);

  const output = await state.asrPipeline(audioData, {
    language: lang,
    task: 'transcribe',
  });
  return output.text || '';
}

function updateProgress(data) {
  if (data.status === 'progress' && data.total) {
    elements.progressBox.style.display = 'block';
    const percent = Math.round((data.loaded / data.total) * 100);
    elements.progressLabel.textContent = `Downloading ${data.file || 'model'}...`;
    elements.progressPercent.textContent = `${percent}%`;
    elements.progressFill.style.width = `${percent}%`;
  } else if (data.status === 'done') {
    elements.progressPercent.textContent = '100%';
    elements.progressFill.style.width = '100%';
  }
}

// ── Model Downloader & Storage Management ──────────────────────────────────
elements.offlineToggle.addEventListener('click', () => {
  const isHidden = elements.offlineBody.style.display === 'none';
  elements.offlineBody.style.display = isHidden ? 'flex' : 'none';
  elements.offlineToggle.querySelector('.chevron').classList.toggle('open', isHidden);
});

elements.downloadAllBtn.addEventListener('click', async () => {
  elements.downloadAllBtn.disabled = true;
  elements.downloadAllBtn.textContent = 'Downloading Models to Phone...';
  elements.progressBox.style.display = 'block';

  try {
    const { pipeline } = await getTransformers();

    // 1. Spanish -> English
    elements.progressLabel.textContent = 'Downloading Spanish → English Model...';
    elements.statusEsEn.textContent = 'Downloading...';
    elements.statusEsEn.className = 'model-status downloading';
    state.translatorEsEn = await pipeline('translation', 'Xenova/opus-mt-es-en', {
      progress_callback: updateProgress,
    });
    elements.statusEsEn.textContent = 'Ready on Phone';
    elements.statusEsEn.className = 'model-status ready';
    state.modelsDownloaded.es_en = true;

    // 2. English -> Spanish
    elements.progressLabel.textContent = 'Downloading English → Spanish Model...';
    elements.statusEnEs.textContent = 'Downloading...';
    elements.statusEnEs.className = 'model-status downloading';
    state.translatorEnEs = await pipeline('translation', 'Xenova/opus-mt-en-es', {
      progress_callback: updateProgress,
    });
    elements.statusEnEs.textContent = 'Ready on Phone';
    elements.statusEnEs.className = 'model-status ready';
    state.modelsDownloaded.en_es = true;

    // 3. Speech Recognition (Whisper)
    elements.progressLabel.textContent = 'Downloading Speech Recognition Model...';
    elements.statusStt.textContent = 'Downloading...';
    elements.statusStt.className = 'model-status downloading';
    state.asrPipeline = await pipeline(
      'automatic-speech-recognition',
      'onnx-community/whisper-tiny',
      { progress_callback: updateProgress }
    );
    elements.statusStt.textContent = 'Ready on Phone';
    elements.statusStt.className = 'model-status ready';
    state.modelsDownloaded.stt = true;

    elements.modelsReadyCount.textContent = '3/3 Ready';
    elements.modelsReadyCount.className = 'badge badge-online';
    elements.progressLabel.textContent = 'All models stored on phone storage!';
    elements.downloadAllBtn.textContent = '✓ Models Downloaded to Phone';
  } catch (err) {
    console.error('Download error:', err);
    alert('Error downloading models: ' + err.message);
    elements.downloadAllBtn.disabled = false;
    elements.downloadAllBtn.textContent = 'Retry Download';
  }
});

elements.clearModelsBtn.addEventListener('click', async () => {
  if (confirm('Clear all downloaded models from phone storage?')) {
    if ('caches' in window) {
      const keys = await caches.keys();
      for (const k of keys) {
        if (k.includes('transformers') || k.includes('onnx')) {
          await caches.delete(k);
        }
      }
    }
    state.translatorEsEn = null;
    state.translatorEnEs = null;
    state.asrPipeline = null;
    elements.statusStt.textContent = 'Not Downloaded';
    elements.statusStt.className = 'model-status';
    elements.statusEsEn.textContent = 'Not Downloaded';
    elements.statusEsEn.className = 'model-status';
    elements.statusEnEs.textContent = 'Not Downloaded';
    elements.statusEnEs.className = 'model-status';
    elements.modelsReadyCount.textContent = '0/3 Ready';
    elements.modelsReadyCount.className = 'badge';
    elements.progressBox.style.display = 'none';
    elements.downloadAllBtn.disabled = false;
    elements.downloadAllBtn.textContent = 'Download All Models to Phone';
  }
});

// ── App Startup ────────────────────────────────────────────────────────────
updateNetworkStatus();
checkServerHealth();
elements.modelsReadyCount.textContent = '0/3 Ready';

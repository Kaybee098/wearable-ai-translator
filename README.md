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
# Bilingual AI Speech Translator - Container Deployment
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and static assets
COPY app.py .
COPY static/ ./static/
COPY hub/ ./hub/

# Default port
EXPOSE 8000

# Start server using Uvicorn (or python app.py fallback)
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]

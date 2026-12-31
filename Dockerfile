# Slim production Dockerfile for Render Free Tier (< 512 MB RAM)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production

WORKDIR /app

# Install runtime dependencies only (no PyTorch, TensorFlow, or Streamlit)
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy backend source, single-file WebGL frontend, architecture page, and read-only SQLite database
COPY src/ ./src/
COPY index.html ./index.html
COPY architecture.html ./architecture.html
COPY data/financials.db ./data/financials.db

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Single worker keeps memory footprint well under Render's 512 MB RAM limit
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]

# ShopSmart Retail Backend — Production Container (FastAPI on port 8000)
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=8000

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-deploy.txt

COPY scripts/fetch_encoder.py scripts/fetch_encoder.py
COPY src/ src/
COPY backend/ backend/
COPY models/production_pipeline.joblib models/production_pipeline.joblib
COPY models/model_metadata.json models/model_metadata.json
COPY models/model_card.md models/model_card.md
COPY models/results.csv models/results.csv
COPY outputs/metrics/ outputs/metrics/

# Pre-download the frozen BAAI/bge-small-en-v1.5 encoder (~127 MB) into the image
# so runtime inference runs fully offline without cold-start Hub downloads.
RUN python scripts/fetch_encoder.py \
    && useradd --create-home appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

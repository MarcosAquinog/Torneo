FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Python deps (no torch GPU — swap image for CUDA if needed)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App source
COPY app.py .

# Trained model files (copy after running train_fast.py)
COPY model_fast/ ./model_fast/

EXPOSE 8000

ENV MODEL_DIR=/app/model_fast

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

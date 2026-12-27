# FinBase AI Customer Support Assistant — Backend Dockerfile
# Ready for Hugging Face Spaces (Docker SDK, 2 vCPU / 16 GB RAM free tier)

FROM python:3.11-slim

# Prevent Python from writing .pyc files and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/home/user/.cache/huggingface

# Create non-root user with UID 1000 (standard for Hugging Face Spaces)
RUN useradd -m -u 1000 user

# System dependencies needed by PyMuPDF / bcrypt / psycopg
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install Python dependencies first for better Docker layer caching
COPY backend/requirements.txt /app/backend/requirements.txt

# Install CPU-only PyTorch first to avoid ~1.5 GB+ CUDA packages
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r /app/backend/requirements.txt

# Copy backend source code, prebuilt embeddings, and data
COPY --chown=user:user backend /app/backend

# Ensure runtime directories exist and are writable by the non-root user
RUN mkdir -p /app/backend/vector_store /app/backend/data/uploads /home/user/.cache/huggingface \
    && chown -R user:user /app /home/user/.cache

USER user

# Pre-build persistent ChromaDB from backend/embeddings/embeddings.jsonl
RUN python /app/backend/scripts/ingest_vector_store.py

# Pre-download the embedding model into the image cache for fast startup
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Hugging Face Spaces expects the server on port 7860
EXPOSE 7860

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860"]

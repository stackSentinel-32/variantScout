FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install lean CPU-only PyTorch first to avoid multi-GB CUDA wheels in container images
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch>=2.2.0

COPY requirements.txt pyproject.toml ./
RUN pip install -r requirements.txt

# Copy source, app, and lightweight JSON model weights (data/ is excluded via .dockerignore)
COPY src ./src
COPY app ./app
COPY models ./models
COPY results ./results
COPY README.md LICENSE ./
RUN pip install --no-deps --no-build-isolation -e .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]

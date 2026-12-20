
# ==========================================
# RAGNEXUS AI - Production Dockerfile
# ==========================================

FROM python:3.12-slim

# ==========================================
# Python and uv configuration
# ==========================================
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    HF_HOME=/home/appuser/.cache/huggingface \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1

WORKDIR /app

# ==========================================
# Install system dependencies
# ==========================================
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ==========================================
# Install uv
# ==========================================
RUN pip install --no-cache-dir uv

# ==========================================
# Copy dependency definitions
# ==========================================
COPY pyproject.toml uv.lock README.md ./

# ==========================================
# Install production dependencies
# ==========================================
RUN uv sync --frozen --no-dev --no-install-project \
    && uv cache clean

# ==========================================
# Copy application source
# ==========================================
COPY app.py main.py ./
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY assets/ ./assets/
COPY .streamlit/ ./.streamlit/

# ==========================================
# Create non-root application user
# ==========================================
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/.data/sessions \
    && mkdir -p /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser

USER appuser

# ==========================================
# Streamlit configuration
# ==========================================
EXPOSE 8501

# ==========================================
# Health check
# ==========================================
HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=120s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)" || exit 1

# ==========================================
# Start RAGNEXUS AI
# ==========================================
CMD ["uv", "run", "--frozen", "--no-sync", "streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]

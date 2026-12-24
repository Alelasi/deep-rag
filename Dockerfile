# Multi-stage build for smaller image size
FROM python:3.11-slim AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy dependency files and source for editable install
COPY pyproject.toml ./
COPY src/ ./src/
COPY api.py app.py ./

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[llm,api,ui,qdrant]" && \
    pip install --no-cache-dir langchain-openai langchain-ollama psutil

# Final stage
FROM python:3.11-slim

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 appuser

# Set working directory
WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY --chown=appuser:appuser . .

# Ensure /app itself and runtime dirs excluded by .dockerignore are writable by appuser
# (COPY --chown does not change the ownership of the pre-existing WORKDIR /app)
RUN mkdir -p /app/data/cache /app/logs && \
    chown appuser:appuser /app /app/data /app/data/cache /app/logs

# Switch to non-root user
USER appuser

# Default port (8000 locally; Hugging Face Spaces / Render / Railway may inject PORT=7860 or similar)
ENV PORT=8000
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT:-8000}/health || exit 1

# Run FastAPI (serves both REST/SSE API and unified frontend/ SPA at /)
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]

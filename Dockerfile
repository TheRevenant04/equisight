# syntax=docker/dockerfile:1
FROM python:3.13-slim

WORKDIR /app

# System dependencies (build tools for some Python packages).
# apt-get upgrade patches known CVEs in the base image (e.g. OpenSSL, libexpat).
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies.
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e ".[dashboard]"

# Copy application source.
COPY src/ ./src/
COPY dashboard/ ./dashboard/
COPY docs/ ./docs/

# Data and outputs are NOT committed; they are created at runtime.
ENV EQUISIGHT_DATA_DIR=/app/data
ENV EQUISIGHT_MODELS_DIR=/app/models
ENV EQUISIGHT_PREDICTIONS_DIR=/app/data/predictions

# Default command: run the full pipeline.
ENTRYPOINT ["python", "-m", "src.pipeline"]
CMD ["run"]

# Base Python image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Configure Python environment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy Python dependencies
COPY requirements.txt .

# Install CPU-based PyTorch
RUN python -m pip install --upgrade pip && \
    python -m pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
RUN python -m pip install -r requirements.txt

# Create non-root user and model cache directories
RUN useradd --create-home appuser && \
    mkdir -p /home/appuser/.cache/torch \
             /home/appuser/.EasyOCR && \
    chown -R appuser:appuser /home/appuser

# Copy application source code
COPY --chown=appuser:appuser app ./app

# Switch to non-root user
USER appuser

# Expose API port
EXPOSE 8000

# Start FastAPI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
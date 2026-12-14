FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install system ffmpeg, DejaVu fonts for captions, and minimal OpenCV runtime lib
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy backend dependencies first for Docker layer caching
COPY requirements.api.txt .
RUN pip install --no-cache-dir -r requirements.api.txt

# Copy backend code and ensure output/ exists
COPY app/ ./app/
RUN mkdir -p /app/output

EXPOSE 8000

# Bind to 0.0.0.0 and dynamic $PORT (Render sets $PORT automatically)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

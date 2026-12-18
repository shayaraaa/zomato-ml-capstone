# FoodDash ML API: delivery-time, cancellation-risk and support-assistant endpoints.
# Build:  docker build -t fooddash-api .
# Run:    docker run --rm -p 8000:8000 fooddash-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so this layer is cached when only the code changes.
# requirements.txt already points pip at the CPU-only PyTorch index; it is repeated here to keep the image small
# even if that line is removed.
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Code, models and the data files the pipelines and assistant read at start-up.
COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY prompts/ prompts/
COPY models/ models/
COPY data/restaurants.csv data/help_center.json data/

# Optional: build the search index at image build time (downloads the MiniLM model).
# Without it /support/ask refuses with the reason shown in /info; the prediction endpoints work either way.
# COPY scripts/partD_build_index.py scripts/
# RUN python scripts/partD_build_index.py

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

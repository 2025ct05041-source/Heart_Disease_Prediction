# Model serving image for the heart disease classifier
#
# Build (from the project root, after train_final_model.py has run):
#   docker build -t heart-disease-api .
#
# Run:
#   docker run --rm -p 8000:8000 heart-disease-api

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    MODEL_PATH=/app/models/final/heart_disease_pipeline.joblib \
    DECISION_THRESHOLD=0.5

WORKDIR /app

# Dependencies first, so this layer stays cached while the code changes
COPY requirements-serve.txt ./
RUN python -m pip install -r requirements-serve.txt

# Application code and the trained pipeline only (see .dockerignore)
COPY heart_pipeline.py ./
COPY serving/ ./serving/
COPY models/final/ ./models/final/

# Run as an unprivileged user
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

# --factory calls create_app(), which loads the model at startup
CMD ["uvicorn", "serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

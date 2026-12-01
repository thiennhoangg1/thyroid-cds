# Local-only image for the Arm 2 risk API.
# The image contains CODE ONLY. The trained model is derived from MIMIC (PhysioNet DUA) and is
# mounted read-only at runtime; never COPY data/ or model files into an image, and do not push
# this image to a public registry.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    THYROID_MODEL_DIR=/models
# libgomp is required by xgboost's OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt
COPY service/ service/

RUN useradd --create-home --uid 10001 api
USER api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health').status != 200)"
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.14-slim

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY  pyproject.toml .
COPY src ./src
RUN  pip install --no-cache-dir --no-deps .

COPY models/augmented ./models/augmented

ENV DETECTOR_RUN=augmented \
    DETECTOR_MODEL_DIR=/app/models

EXPOSE 8000
CMD ["uvicorn", "detector.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
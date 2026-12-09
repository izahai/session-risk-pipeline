FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY src/ ./src/
COPY artifacts/ ./artifacts/

ENV PYTHONPATH=src

CMD ["python", "-m", "risk_pipeline.cli", "stream"]

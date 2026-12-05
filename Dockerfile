FROM python:3.12-slim

# make: `docker compose exec app make test|train`; curl: container healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends make curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY Makefile ./
COPY src ./src
COPY tests ./tests

ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 GIT_PYTHON_REFRESH=quiet
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s CMD curl -fs localhost:8000/health || exit 1
CMD ["python", "-m", "uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]

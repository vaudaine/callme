# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dépendances d'abord (cache Docker)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

# Le serveur VoIP écoute sur 8080
EXPOSE 8080

# Utilisateur non-root
RUN useradd --create-home appuser
USER appuser

CMD ["uvicorn", "callme.voip.server:app", "--host", "0.0.0.0", "--port", "8080"]

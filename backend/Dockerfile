FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml ./
COPY app ./app
RUN pip install --upgrade pip && pip install .

COPY alembic.ini ./
COPY alembic ./alembic
COPY seed ./seed

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
# --no-proxy-headers: uvicorn would believe X-Forwarded-For from some callers by itself. The API
# decides whom to believe (TRUSTED_PROXIES, app/demo/client_ip.py).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]

# Build from the repo root: docker build -f mcp_server/Dockerfile .
# The server imports the SQLAlchemy models and settings from the backend package.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY backend/pyproject.toml backend/
COPY backend/app backend/app
COPY mcp_server/pyproject.toml mcp_server/
COPY mcp_server/ticketpilot_mcp mcp_server/ticketpilot_mcp
RUN pip install --upgrade pip && pip install ./backend ./mcp_server

RUN useradd --create-home appuser
USER appuser

EXPOSE 8001
CMD ["ticketpilot-mcp"]

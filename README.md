# TicketPilot

Multi-agent customer support system. See `docs/PLAN.md` for the design and build plan.

## Local development

```bash
cp .env.example .env   # then set POSTGRES_PASSWORD and DATABASE_URL
docker compose up --build
curl http://localhost:8000/health
```

Backend only:

```bash
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Try the agent on demo tickets with a real model (needs Ollama, Postgres and the MCP server).
This clears and reseeds the local database before every ticket:

```bash
backend/.venv/bin/python scripts/try_tickets.py
```

Check the reviewer agent against fixed good and bad answers (needs only Ollama):

```bash
backend/.venv/bin/python evals/run_reviewer.py
```

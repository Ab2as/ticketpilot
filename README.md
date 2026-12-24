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

Use the demo API as a visitor. `/demo/start` sets a session cookie and returns your own copies of
the 8 demo customers; every other call reaches only that data. Calling it again starts over:

```bash
curl -c jar -X POST http://localhost:8000/demo/start
curl -b jar -X POST http://localhost:8000/tickets -H 'Content-Type: application/json' \
  -d '{"customer_id": "<an id from above>", "subject": "Charged twice", "body": "Please check"}'
curl -b jar http://localhost:8000/tickets
```

Delete visitors whose 24 hours are over, with all their data (exits with 1 if one failed):

```bash
docker compose exec api python -m app.demo.cleanup
```

Try the agent on demo tickets with a real model (needs Ollama, Postgres with seeded data and the
MCP server). Every ticket starts its own demo; nothing is cleared:

```bash
backend/.venv/bin/python scripts/try_tickets.py
```

Check the reviewer agent against fixed good and bad answers (needs only Ollama):

```bash
backend/.venv/bin/python evals/run_reviewer.py
```

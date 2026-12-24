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
the 8 demo customers for 4 hours; every other call reaches only that data. Calling it again starts
over, but does not reset any limit. Requests that change something need an `Origin` header from
`ALLOWED_ORIGINS`, which browsers send by themselves; without it the answer is 403:

```bash
curl -c jar -X POST http://localhost:8000/demo/start -H 'Origin: http://localhost:8000'
curl -b jar -X POST http://localhost:8000/tickets -H 'Origin: http://localhost:8000' \
  -H 'Content-Type: application/json' \
  -d '{"customer_id": "<an id from above>", "subject": "Charged twice", "body": "Please check"}'
curl -b jar http://localhost:8000/tickets
```

Over a limit the answer is 429 with `Retry-After` (seconds) and a body the page can use:
`{"detail": "<message to show>", "reason": "<one of the below>"}`.

| `reason` | Limit (default) |
| --- | --- |
| `visitor_limit` | 10 tickets per visitor per hour, or 3 open streams per visitor |
| `ip_limit` | 5 demo starts per IP per hour and 10 per day; 20 tickets per hour and 40 per day; 1 agent run at a time |
| `run_in_progress` | 1 agent run at a time per visitor |
| `demo_busy` | 2 agent runs at a time and 200 active visitors, for everyone together |
| `daily_limit` | 200 tickets per day, for everyone together |

All limits are settings, see `.env.example`. **Behind CloudFront or another proxy, `TRUSTED_PROXIES`
must be set, or all visitors share the same limits per IP.** Run uvicorn with `--no-proxy-headers`
(the Docker image does), or it may believe a faked `X-Forwarded-For` header.

An agent run ends after 5 minutes at the next step, and a person takes the ticket. A run that was
cut off by a restart is marked `failed` within a few minutes, and its ticket `escalated`.

The API deletes expired visitors with all their data every hour. To do it now (exits with 1 if one
failed):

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

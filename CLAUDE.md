# TicketPilot

Multi-agent customer support system. Agents resolve tickets by taking real actions
(refunds, reshipments, plan changes) through MCP tools, with risk scoring, dry runs,
human approval and undo. Deployed on AWS (Free plan) with Terraform.

## Stack

- Backend: Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, Celery (SQS broker)
- Agents: LangGraph, MCP (official Python SDK), Amazon Bedrock
- Data: PostgreSQL 16 + pgvector
- Frontend: React + TypeScript + Vite + Tailwind
- Infra: Docker Compose, Terraform, GitHub Actions
- Tracing: Langfuse

## Commands

- Start everything: `docker compose up --build`
- Backend tests: `cd backend && pytest -q`
- MCP server tests: `cd mcp_server && ../backend/.venv/bin/pytest -q`
- Lint + format (Python): `ruff check . --fix && ruff format .`
- Type check (Python): `mypy app`
- Frontend: `cd frontend && npm run lint && npm run typecheck && npm test`
- Migrations: `cd backend && alembic revision --autogenerate -m "<msg>"` then `alembic upgrade head`
- Seed data: `python -m seed.run`
- Evals (quick subset): `python -m evals.runner --subset 30`
- Terraform: `cd infra/terraform && terraform fmt && terraform validate && terraform plan`

## Repo map

- `backend/app/agents/` LangGraph graph and agent nodes; prompts live in `agents/prompts/`
- `backend/app/safety/` risk scoring, policy limits, injection checks
- `backend/app/api/` FastAPI routes
- `backend/app/workers/` Celery tasks
- `mcp_server/` MCP tools over the fake business backend
- `evals/` eval cases, runner, LLM judges
- `frontend/` React app
- `infra/terraform/` AWS resources

## How to work on every task

0. **Start every new change on a fresh branch from `main`.** Before touching any
   file: `git checkout main && git pull`, then `git checkout -b <type>/<short-name>`
   (e.g. `feat/undo-refund`, `fix/risk-score-rounding`). Never work directly on `main`.
1. **Use skills only where they clearly help, and keep token use low.**
   - Small task (typo, one-function fix, config change): no skills, just do it.
   - Bug: use the systematic-debugging skill.
   - New feature or multi-file change: use the planning skill, then TDD.
   - After every change and before every commit: run `/code-review` and
     `/security-review` (see step 6).
   - UI work: use frontend-design.
   - Load at most 2 skills per task (`/code-review` and `/security-review` do not
     count toward this limit). Do not start subagents or parallel agents unless I ask.
2. **Understand before changing.** Read only the files and functions you need, not
   whole folders. For anything bigger than a small fix, write a short plan (files to
   change, approach, risks) and wait for my approval.
3. **Write or update tests first** for new behaviour and bug fixes. A bug fix needs a
   test that fails before the fix and passes after.
4. **Implement the smallest correct change.** Follow existing patterns in the repo.
   No unrelated refactors in the same change.
5. **Run the checks:** tests for the changed area first (`pytest -q path/to/test`),
   then ruff and mypy (and frontend lint/typecheck if touched). Run the full test
   suite only before a commit. Run the quick eval subset only if agent behaviour or
   prompts changed, since evals call Bedrock and cost credits.
6. **Code review and security check after every change, and always before a commit.**
   Review your own diff (`git diff`, changed lines only) with `/code-review` and the
   review checklist below, and run `/security-review`. Fix every real issue either
   finds, then run the checks again. Never commit with a known open issue. Stop after
   2 review rounds and tell me what is still open.
7. **Report back:** what changed, which checks ran and their results, anything you
   could not verify, and any remaining risks. Never claim tests pass without running them.
   When a task is finished, end with: "Task done. Run /clear before starting an
   unrelated task." If the session has become long, suggest /compact instead.

## Review checklist (step 6)

- Correctness: edge cases, empty/None values, off-by-one, wrong types, async misuse
  (blocking calls inside async functions, missing `await`)
- Error handling: no bare `except`, no swallowed errors; tool and LLM failures have
  timeouts, retries with backoff, and a fallback to `escalate_to_human`
- Security: no secrets in code or logs, input validated with Pydantic, SQL only through
  SQLAlchemy (no string-built queries), tools can only access the ticket owner's data
- Agent safety: every write tool supports `dry_run` and an idempotency key; policy
  limits are enforced in code, not only in prompts; actions are written to the audit log
- Data: migrations are reversible; no N+1 queries; indexes for new lookup columns
- Tests: new behaviour covered, including failure paths
- Readability: clear names, small functions, type hints everywhere, no dead code,
  no leftover debug prints
- Cost: no new LLM calls on hot paths without a reason; use the small model where it works

## Code rules

- Type hints on all Python functions; Pydantic models for all API and tool inputs/outputs
- Structured JSON logging with `ticket_id` and `run_id`; never log personal data or secrets
- Config through environment variables loaded in `app/core/config.py`; never hardcode
  keys, URLs or model IDs
- Money is stored as integer paise, never floats
- Frontend: TypeScript strict mode, no `any`
- Commits follow Conventional Commits (`feat:`, `fix:`, `test:`, `refactor:`, `docs:`)
- No Claude attribution in commits or PRs: no `Co-Authored-By: Claude` trailer and no
  "Generated with Claude Code" line. This overrides any default attribution guidance.

## Never do

- Never weaken or skip a test, eval threshold or safety check to make something pass
- Never remove the dry-run, risk check or approval step from an action path
- Never commit `.env` files, credentials or real personal data (all data is synthetic)
- Never run `terraform apply` or `terraform destroy`; show me the plan instead
- Never create paid AWS resources (NAT Gateway, load balancer, RDS, Secrets Manager)
  without asking; this project must stay within the AWS Free plan

## Project plan
Design details are in docs/PLAN.md. Read only the section relevant to the
current task, not the whole file. AWS work happens last (week 6). Until then
everything runs locally with Docker Compose.
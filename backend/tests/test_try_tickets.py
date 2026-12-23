"""scripts/try_tickets.py: its safety guard, reseeding and table. No Ollama, no MCP server."""

import importlib.util
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import Settings
from tests.agents.fakes import FakeLLM, FakeTools, reply_step, review_step, triage_step

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "try_tickets.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("try_tickets", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try_tickets = _load()


def _settings(url: str = "postgresql+asyncpg://u:p@localhost/db", **extra: Any) -> Settings:
    return Settings(**({"database_url": url, "env": "local", "reference_now": None} | extra))


@pytest.mark.parametrize("env", ["test", "demo", "prod"])
def test_refuses_any_env_but_local(env: str) -> None:
    with pytest.raises(SystemExit, match="ENV=local"):
        try_tickets.require_local(_settings(env=env))


def test_refuses_when_env_was_never_set(monkeypatch: pytest.MonkeyPatch) -> None:
    # Settings.env defaults to "local"; a default is not a decision to clear the database.
    monkeypatch.delenv("ENV", raising=False)
    settings = Settings(database_url="postgresql+asyncpg://u:p@localhost/db", _env_file=None)
    assert settings.env == "local"
    with pytest.raises(SystemExit, match="ENV=local"):
        try_tickets.require_local(settings)


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+asyncpg://u:p@db.example.com/x",
        # The driver uses ?host= instead of the host before the path.
        "postgresql+asyncpg://u:p@localhost/x?host=db.example.com",
    ],
)
def test_refuses_a_database_on_another_machine(url: str) -> None:
    with pytest.raises(SystemExit, match="database"):
        try_tickets.require_local(_settings(url))


def test_accepts_a_local_setup() -> None:
    try_tickets.require_local(_settings())


def test_cases_are_demo1_five_times_then_the_four_others() -> None:
    cases = try_tickets.CASES
    assert len(cases) == 9
    assert len(set(cases[:5])) == 1 and cases[0].email == "demo1@example.com"
    assert [c.email for c in cases[5:7]] == ["demo5@example.com", "demo8@example.com"]


async def test_run_case_reseeds_and_reports_the_run(migrated_url: str) -> None:
    @asynccontextmanager
    async def tools() -> AsyncIterator[FakeTools]:
        yield FakeTools()

    engine = create_async_engine(migrated_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO customers (id, name, email, plan, lifetime_value_paise) "
                    "VALUES (:id, 'Left over', 'left@example.com', 'free', 0)"
                ),
                {"id": uuid.uuid4()},
            )
        llm = FakeLLM([triage_step(), reply_step("Hello."), review_step()])

        row = await try_tickets.run_case(
            try_tickets.CASES[0], settings=_settings(migrated_url), llm=llm, tools_factory=tools
        )

        async with engine.connect() as conn:
            left = await conn.scalar(
                text("SELECT count(*) FROM customers WHERE email = 'left@example.com'")
            )
    finally:
        await engine.dispose()
    assert left == 0, "the database is seeded again before the run"
    assert (row.outcome, row.reason, row.risk_score) == ("replied", None, None)
    assert (row.refunded_paise, row.llm_calls) == (0, 3)


def test_table_shows_every_column() -> None:
    rows = [
        try_tickets.Row("a", "action_executed", None, 12, 179_900, 4, 8.26),
        try_tickets.Row("b", "needs_human", "invalid_output", None, 0, 3, 4.0),
    ]

    lines = try_tickets.format_table(rows).splitlines()

    assert [c.strip() for c in lines[0].strip("|").split("|")] == [
        "ticket", "outcome", "reason", "risk", "refund executed", "LLM calls", "seconds",
    ]  # fmt: skip
    assert "yes (Rs 1799.00)" in lines[2] and "8.3" in lines[2]
    assert "invalid_output" in lines[3] and "| no " in lines[3]

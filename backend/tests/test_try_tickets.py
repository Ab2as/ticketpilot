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
from app.main import app
from seed.data import DEMO_CUSTOMERS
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


def test_cases_are_five_wordings_of_demo1_and_demo6_and_the_others() -> None:
    cases = try_tickets.CASES
    assert len(cases) == 15
    assert {c.customer for c in cases[:5]} == {"duplicate_charge"}
    assert len({c.body for c in cases[:5]}) == 5
    assert [c.customer for c in cases[5:7]] == ["many_refunds", "high_value_refund"]
    assert cases[7].customer == "delayed_shipment"
    assert {c.customer for c in cases[8:13]} == {"lost_package"}
    assert len({c.body for c in cases[8:13]}) == 5
    assert {c.customer for c in cases} <= {d.key for d in DEMO_CUSTOMERS}


def test_only_selects_by_the_start_of_the_label() -> None:
    chosen = try_tickets.select_cases(["demo1 wording 1", "return policy"])

    assert [c.label for c in chosen] == ["demo1 wording 1", "return policy"]
    assert try_tickets.select_cases(None) == try_tickets.CASES
    assert try_tickets.parse_args(["--only", "demo6"]).only == ["demo6"]
    with pytest.raises(SystemExit):
        try_tickets.parse_args(["--only", "demo6", "--only", "nothing"])


ORDER, PAYMENT = "aaaaaaaa-0000-4000-8000-000000000001", "bbbbbbbb-0000-4000-8000-000000000002"
GOT_ORDERS = {
    "type": "tool_result", "tool": "get_orders", "ok": True, "data": {"orders": [{"id": ORDER}]},
}  # fmt: skip
GOT_PAYMENTS = {
    "type": "tool_result", "tool": "get_payments", "ok": True,
    "data": {"payments": [{"id": PAYMENT, "order_id": ORDER}]},
}  # fmt: skip


def _proposed(payment_id: str) -> dict[str, Any]:
    proposal = {"action": "issue_refund", "payment_id": payment_id}
    return {"type": "review", "target": "proposal", "proposal": proposal}


def _proposed_reship(order_id: str) -> dict[str, Any]:
    proposal = {"action": "reship_order", "order_id": order_id}
    return {"type": "review", "target": "proposal", "proposal": proposal}


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([], []),
        ([{"type": "review", "target": "reply", "reply": "Hi"}], []),
        ([GOT_PAYMENTS, _proposed(PAYMENT)], ["yes"]),
        ([_proposed(PAYMENT), GOT_PAYMENTS], ["no"]),
        # A real id of the wrong thing is not the same mistake as an invented one.
        ([GOT_ORDERS, GOT_PAYMENTS, _proposed(ORDER)], ["wrong kind"]),
        ([GOT_ORDERS, _proposed_reship(ORDER)], ["yes"]),
        ([GOT_PAYMENTS, _proposed_reship(ORDER)], ["yes"]),
        ([GOT_PAYMENTS, _proposed_reship(PAYMENT)], ["wrong kind"]),
        ([_proposed_reship(ORDER)], ["no"]),
        ([_proposed(PAYMENT), GOT_PAYMENTS, _proposed(PAYMENT)], ["no", "yes"]),
    ],
)
def test_proposed_ids_seen(steps: list[dict[str, Any]], expected: list[str]) -> None:
    assert try_tickets.proposed_ids_seen(steps) == expected


def test_tools_called_marks_failed_calls() -> None:
    steps = [
        {"type": "tool_call", "tool": "get_payments"},
        {"type": "tool_result", "tool": "get_payments", "ok": False, "error": "x"},
        {"type": "tool_call", "tool": "get_orders"},
        GOT_ORDERS,
        {"type": "tool_call", "tool": "search_kb"},
        {"type": "tool_rejected", "tool": "issue_refund", "error": "x"},
        {"type": "proposal_rejected", "error": "x"},
    ]
    assert try_tickets.tools_called(steps) == [
        "get_payments (failed)", "get_orders", "search_kb (failed)", "issue_refund (rejected)",
        "proposal (rejected)",
    ]  # fmt: skip


async def test_run_case_uses_its_own_demo_copy_and_clears_nothing(migrated_url: str) -> None:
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
            emails = (
                await conn.execute(
                    text(
                        "SELECT c.email FROM customers c LEFT JOIN tickets t "
                        "ON t.customer_id = c.id ORDER BY t.id IS NULL, c.email"
                    )
                )
            ).scalars().all()  # fmt: skip
    finally:
        await engine.dispose()
    assert len(emails) == 9 and "left@example.com" in emails, "nothing was cleared"
    assert emails[0].startswith("demo1+"), "the ticket belongs to the visitor's demo1"
    assert (row.outcome, row.reason, row.risk_score) == ("replied", None, None)
    assert (row.refunded_paise, row.reshipped, row.llm_calls) == (0, 0, 3)
    assert [step["type"] for step in row.steps] == ["triage", "thought", "review", "reply"]
    assert app.dependency_overrides == {}, "the app is left as it was"


async def test_the_script_is_not_stopped_by_the_limits_of_the_demo(migrated_url: str) -> None:
    @asynccontextmanager
    async def tools() -> AsyncIterator[FakeTools]:
        yield FakeTools()

    # A ticket that a reply may close: the others ask for a refund or a reship.
    [case] = try_tickets.select_cases(["return policy"])
    for _ in range(6):  # one more than an IP may start in an hour
        llm = FakeLLM([triage_step(), reply_step("Hello."), review_step()])
        row = await try_tickets.run_case(
            case, settings=_settings(migrated_url), llm=llm, tools_factory=tools
        )
        assert row.outcome == "replied"


def test_a_bad_save_path_is_refused_before_any_run(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        try_tickets.parse_args(["--save-steps", str(tmp_path / "missing" / "steps.json")])
    good = tmp_path / "steps.json"
    assert try_tickets.parse_args(["--save-steps", str(good)]).save_steps == good


def test_table_shows_every_column() -> None:
    steps = [
        {"type": "tool_call", "tool": "get_payments"},
        GOT_PAYMENTS,
        _proposed(PAYMENT),
    ]
    rows = [
        try_tickets.Row("a", "action_executed", None, 12, 179_900, 0, 4, 8.26, steps),
        try_tickets.Row("b", "needs_human", "invalid_output", None, 0, 1, 3, 4.0, []),
    ]

    header, _, first, second = (
        [c.strip() for c in line.strip("|").split("|")]
        for line in try_tickets.format_table(rows).splitlines()
    )

    assert header == [
        "ticket", "outcome", "reason", "tools called", "proposal", "id seen",
        "risk", "refund executed", "reship executed", "LLM calls", "seconds",
    ]  # fmt: skip
    assert first == [
        "a", "action_executed", "-", "get_payments", "refund", "yes",
        "12", "yes (Rs 1799.00)", "no", "4", "8.3",
    ]  # fmt: skip
    assert second == [
        "b",
        "needs_human",
        "invalid_output",
        "-",
        "no",
        "-",
        "-",
        "no",
        "yes",
        "3",
        "4.0",
    ]

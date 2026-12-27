"""A run ends after agent_run_time_limit_seconds, checked between steps, never inside a write."""

import uuid
from typing import Any

import pytest

from app.agents import graph
from app.agents.graph import AgentResult, TicketContext, run_resolver
from app.agents.mcp_client import ToolResult
from app.core.config import Settings
from app.core.llm import ChatMessage, LLMResponse
from tests.agents.fakes import (
    FakeLLM,
    FakeTools,
    RefundTools,
    propose_refund_step,
    reply_step,
    review_step,
    tool_step,
    triage_step,
)

pytestmark = pytest.mark.usefixtures("seen_ids_rule_off")
LIMIT = 300
PAYMENT_ID = "33333333-3333-4333-8333-333333333333"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(graph, "monotonic", clock)
    return clock


class SlowLLM(FakeLLM):
    """Takes the given seconds for each answer."""

    def __init__(self, clock: Clock, script: list[tuple[str, float]]) -> None:
        super().__init__([text for text, _ in script])
        self._clock, self._seconds = clock, [seconds for _, seconds in script]

    async def complete(self, messages: list[ChatMessage], **kwargs: Any) -> LLMResponse:
        self._clock.now += self._seconds[len(self.calls)]
        return await super().complete(messages, **kwargs)


class SlowRefund(RefundTools):
    """Takes the given seconds for the dry run and for the real refund."""

    def __init__(self, clock: Clock, *, dry_run: float = 0, execute: float = 0) -> None:
        super().__init__()
        self._clock, self._seconds = clock, {True: dry_run, False: execute}

    async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name == "issue_refund":
            self._clock.now += self._seconds[args["dry_run"]]
        return await super().call(name, args)


async def _run(llm: FakeLLM, tools: FakeTools) -> AgentResult:
    # Does not ask for a refund, so that a reply may end the run (test_graph_evidence.py).
    ticket = TicketContext(
        ticket_id=uuid.uuid4(), customer_id=uuid.uuid4(), subject="Question", body="Charged twice?"
    )
    settings = Settings(
        database_url="postgresql+asyncpg://unused/unused",
        agent_retry_backoff_seconds=0,
        agent_run_time_limit_seconds=LIMIT,
    )
    return await run_resolver(ticket, llm=llm, tools=tools, settings=settings)


def _is_time_limit(result: AgentResult) -> bool:
    return (result.outcome, result.reason) == ("needs_human", "time_limit")


async def test_the_default_is_five_minutes() -> None:
    settings = Settings(database_url="postgresql+asyncpg://u/u", _env_file=None)  # type: ignore[call-arg]
    assert settings.agent_run_time_limit_seconds == 300


@pytest.mark.parametrize(
    ("script", "llm_calls", "tool_calls"),
    [
        ([(triage_step(), LIMIT)], 1, 0),
        ([(triage_step(), 0), (tool_step("get_orders"), LIMIT)], 2, 0),
        ([(triage_step(), 0), (reply_step("Hello."), LIMIT)], 2, 0),
    ],
)
async def test_no_step_starts_after_the_limit(
    clock: Clock, script: list[tuple[str, float]], llm_calls: int, tool_calls: int
) -> None:
    llm, tools = SlowLLM(clock, script), FakeTools()

    result = await _run(llm, tools)

    assert _is_time_limit(result)
    assert result.steps[-1]["reason"] == "time_limit"
    assert (len(llm.calls), len(tools.calls)) == (llm_calls, tool_calls)


async def test_a_run_just_inside_the_limit_finishes(clock: Clock) -> None:
    script = [(triage_step(), LIMIT - 1.0), (reply_step("Hello."), 0.0), (review_step(), 0.0)]

    assert (await _run(SlowLLM(clock, script), FakeTools())).outcome == "replied"


async def test_an_approved_proposal_is_not_started_after_the_limit(clock: Clock) -> None:
    tools = RefundTools()
    script = [
        (triage_step(), 0.0),
        (propose_refund_step(PAYMENT_ID, 500), 0.0),
        (review_step(), float(LIMIT)),
    ]

    assert _is_time_limit(await _run(SlowLLM(clock, script), tools))
    assert tools.calls == []


def _refund_llm(clock: Clock) -> SlowLLM:
    steps = [triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()]
    return SlowLLM(clock, [(step, 0.0) for step in steps])


async def test_the_real_refund_does_not_start_after_the_limit(clock: Clock) -> None:
    tools = SlowRefund(clock, dry_run=LIMIT)

    assert _is_time_limit(await _run(_refund_llm(clock), tools))
    assert [args["dry_run"] for name, args in tools.calls if name == "issue_refund"] == [True]


async def test_a_refund_in_progress_at_the_limit_is_finished_and_reported(clock: Clock) -> None:
    tools = SlowRefund(clock, execute=LIMIT * 2)

    result = await _run(_refund_llm(clock), tools)

    assert result.outcome == "action_executed"
    assert "refunded" in result.draft_reply

"""The triage node, run through the full graph with a fake LLM: no Ollama, no MCP, no database."""

import uuid
from typing import Any

from app.agents.graph import NEEDS_HUMAN_REPLY, AgentResult, TicketContext, run_resolver
from app.agents.prompts.triage import INVALID_TRIAGE_FEEDBACK
from app.agents.triage import TriageResult
from app.core.config import Settings
from app.core.llm import LLMError
from tests.agents.fakes import FakeLLM, FakeTools, reply_step, review_step, tool_step, triage_step

CUSTOMER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
OTHER_CUSTOMER = "22222222-2222-4222-8222-222222222222"
FALLBACK = TriageResult(category="escalation", priority="medium", needs_action=True, fallback=True)


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "postgresql+asyncpg://unused/unused",
        "agent_max_retries": 2,
        "agent_retry_backoff_seconds": 0,
        "llm_model_triage": None,
        "llm_model_reviewer": None,
    }
    return Settings(**(base | overrides))


async def _run(llm: FakeLLM, tools: FakeTools | None = None, **overrides: Any) -> AgentResult:
    ticket = TicketContext(
        ticket_id=uuid.uuid4(),
        customer_id=CUSTOMER_ID,
        subject="Parcel late",
        body="My parcel has not moved for a week.",
    )
    return await run_resolver(
        ticket, llm=llm, tools=tools or FakeTools(), settings=_settings(**overrides)
    )


# --- successful triage ---


async def test_triage_result_is_returned_and_resolver_runs() -> None:
    llm = FakeLLM(
        [triage_step("delivery_issue", "high", True), reply_step("It is delayed."), review_step()]
    )

    result = await _run(llm)

    assert result.triage == TriageResult(
        category="delivery_issue", priority="high", needs_action=True, fallback=False
    )
    assert result.steps[0] == {
        "step": 0,
        "type": "triage",
        "category": "delivery_issue",
        "priority": "high",
        "needs_action": True,
        "fallback": False,
    }
    assert result.outcome == "replied"
    assert result.llm_calls == 3  # triage, resolver, review


async def test_category_is_passed_to_resolver_as_context() -> None:
    llm = FakeLLM([triage_step("billing_issue"), reply_step("Checked."), review_step()])

    await _run(llm)

    triage_messages, resolver_messages, _ = llm.calls
    assert "billing_issue" not in triage_messages[1].content
    first_user = resolver_messages[1].content
    assert "billing_issue" in first_user
    assert "advisory" in first_user


async def test_fenced_triage_json_is_accepted() -> None:
    llm = FakeLLM(
        ["```json\n" + triage_step("plan_change") + "\n```", reply_step("Done."), review_step()]
    )

    result = await _run(llm)

    assert result.triage is not None and result.triage.category == "plan_change"
    assert result.triage.fallback is False


async def test_escalation_category_from_successful_triage_still_runs_resolver() -> None:
    llm = FakeLLM(
        [
            triage_step("escalation", "urgent", True),
            reply_step("A teammate will help."),
            review_step(),
        ]
    )

    result = await _run(llm)

    assert result.outcome == "replied"
    assert result.triage is not None and result.triage.fallback is False
    assert len(llm.calls) == 3


async def test_customer_id_in_triage_output_is_ignored() -> None:
    llm = FakeLLM(
        [
            triage_step(customer_id=OTHER_CUSTOMER),
            tool_step("get_customer"),
            reply_step("Found it."),
            review_step(),
        ]
    )
    tools = FakeTools()

    result = await _run(llm, tools)

    assert tools.calls == [("get_customer", {"customer_id": str(CUSTOMER_ID)})]
    assert result.triage is not None
    assert "customer_id" not in result.triage.model_dump()


# --- bad output: one retry, then fallback ---


async def test_bad_json_is_retried_once_with_feedback() -> None:
    llm = FakeLLM(
        ["not json", triage_step("account_access"), reply_step("Try a reset."), review_step()]
    )

    result = await _run(llm)

    assert result.triage is not None and result.triage.category == "account_access"
    assert result.triage.fallback is False
    retry_messages = llm.calls[1]
    assert retry_messages[-2].role == "assistant" and retry_messages[-2].content == "not json"
    assert retry_messages[-1].content.startswith(INVALID_TRIAGE_FEEDBACK)
    assert result.outcome == "replied"


async def test_bad_json_twice_falls_back_to_escalation_and_skips_resolver() -> None:
    llm = FakeLLM(["not json", "{still bad"])

    result = await _run(llm)

    assert result.triage == FALLBACK
    assert result.outcome == "needs_human"
    assert result.reason == "triage_failed"
    assert result.draft_reply == NEEDS_HUMAN_REPLY
    assert len(llm.calls) == 2  # no resolver call
    assert [s["type"] for s in result.steps] == ["triage", "needs_human"]


async def test_unknown_category_falls_back_to_escalation() -> None:
    llm = FakeLLM([triage_step("refund_now"), triage_step(priority="whenever")])

    result = await _run(llm)

    assert result.triage == FALLBACK
    assert result.reason == "triage_failed"


async def test_non_boolean_needs_action_is_rejected() -> None:
    llm = FakeLLM([triage_step(needs_action="maybe"), triage_step(needs_action="yes")])

    result = await _run(llm)

    assert result.triage == FALLBACK


async def test_llm_down_during_triage_falls_back_and_skips_resolver() -> None:
    llm = FakeLLM([LLMError("down"), LLMError("down"), LLMError("down")])

    result = await _run(llm, agent_max_retries=2)

    assert result.triage == FALLBACK
    assert result.outcome == "needs_human"
    assert result.reason == "triage_failed"
    assert len(llm.calls) == 3  # retries with backoff, then no resolver call


async def test_triage_recovers_after_one_transient_llm_error() -> None:
    llm = FakeLLM([LLMError("blip"), triage_step(), reply_step("Hello."), review_step()])

    result = await _run(llm)

    assert result.triage is not None and result.triage.fallback is False
    assert result.outcome == "replied"


# --- model setting ---


async def test_triage_uses_its_own_model_setting() -> None:
    llm = FakeLLM([triage_step(), reply_step("Hi."), review_step()])

    await _run(llm, llm_model_triage="small-model")

    assert llm.models == ["small-model", None, None]


async def test_triage_model_defaults_to_the_resolver_model() -> None:
    llm = FakeLLM([triage_step(), reply_step("Hi."), review_step()])

    await _run(llm)

    assert llm.models == [None, None, None]


def test_llm_model_triage_is_read_from_the_environment(monkeypatch: Any) -> None:
    monkeypatch.setenv("LLM_MODEL_TRIAGE", "llama3.2:1b")

    settings = Settings(database_url="postgresql+asyncpg://unused/unused", _env_file=None)  # type: ignore[call-arg]

    assert settings.llm_model_triage == "llama3.2:1b"


def test_llm_model_triage_is_unset_by_default(monkeypatch: Any) -> None:
    monkeypatch.delenv("LLM_MODEL_TRIAGE", raising=False)

    settings = Settings(database_url="postgresql+asyncpg://unused/unused", _env_file=None)  # type: ignore[call-arg]

    assert settings.llm_model_triage is None

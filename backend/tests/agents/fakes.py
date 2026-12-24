"""Test doubles for the agent: a scripted LLM and an in-memory tool client."""

import asyncio
import json
from typing import Any

from app.agents.mcp_client import ToolResult, ToolUnavailableError
from app.core.llm import ChatMessage, LLMError, LLMProvider, LLMResponse


def decision(**fields: Any) -> str:
    return json.dumps(fields)


def tool_step(tool: str, thought: str = "checking", **args: Any) -> str:
    return decision(thought=thought, action="tool", tool=tool, args=args)


def reply_step(reply: str, thought: str = "done") -> str:
    return decision(thought=thought, action="reply", reply=reply)


def propose_refund_step(
    payment_id: str, amount_paise: int, reason: str = "Duplicate charge", **extra: Any
) -> str:
    proposal = {
        "action": "issue_refund",
        "payment_id": payment_id,
        "amount_paise": amount_paise,
        "reason": reason,
        **extra,
    }
    return decision(thought="refund it", action="propose", proposal=proposal)


def propose_reship_step(order_id: str, reason: str = "Lost by the carrier", **extra: Any) -> str:
    proposal = {"action": "reship_order", "order_id": order_id, "reason": reason, **extra}
    return decision(thought="send it again", action="propose", proposal=proposal)


def triage_step(
    category: str = "account_access",
    priority: str = "medium",
    needs_action: bool = False,
    **extra: Any,
) -> str:
    """A triage answer. The graph's first LLM call is always triage.

    The default category needs no evidence before a reply (test_graph_evidence.py tests that).
    """
    return json.dumps(
        {"category": category, "priority": priority, "needs_action": needs_action, **extra}
    )


def review_step(verdict: str = "approve", feedback: str = "", **extra: Any) -> str:
    """A reviewer answer. Every proposal and every reply is followed by one review call."""
    return json.dumps({"verdict": verdict, "feedback": feedback, **extra})


class FakeLLM(LLMProvider):
    """Returns scripted replies in order. An Exception in the script is raised instead.

    It records response_schema but does not enforce it, like a provider that cannot.
    """

    def __init__(self, script: list[str | Exception]) -> None:
        self._script = list(script)
        self.calls: list[list[ChatMessage]] = []
        self.models: list[str | None] = []
        self.schemas: list[dict[str, Any] | None] = []

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        self.models.append(model)
        self.schemas.append(response_schema)
        if not self._script:
            raise AssertionError("FakeLLM script exhausted")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(text=item, model="fake", input_tokens=10, output_tokens=5)


class FakeTools:
    """Answers tool calls from a dict. "hang" sleeps forever, "down" is a transport failure."""

    def __init__(self, responses: dict[str, ToolResult | str] | None = None) -> None:
        self._responses = responses or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        self.calls.append((name, dict(args)))
        response = self._responses.get(name, ToolResult(ok=True, data={"tool": name}))
        if response == "hang":
            await asyncio.sleep(3600)
        if response == "down":
            raise ToolUnavailableError("connection refused")
        assert isinstance(response, ToolResult)
        return response


def always_failing_llm(times: int) -> FakeLLM:
    return FakeLLM([LLMError("boom") for _ in range(times)])


def customer(
    plan: str = "pro",
    lifetime_value_paise: int = 10_000_000,
    refunds_last_30_days: int = 0,
    reships_last_30_days: int = 0,
) -> ToolResult:
    """A get_customer result; the default profile scores low risk."""
    return ToolResult(
        ok=True,
        data={
            "id": "11111111-1111-4111-8111-111111111111",
            "name": "Test",
            "email": "t@example.com",
            "plan": plan,
            "lifetime_value_paise": lifetime_value_paise,
            "created_at": "2026-01-01T00:00:00Z",
            "refund_history": {
                "refunded_payments_count": refunds_last_30_days,
                "total_refunded_paise": 0,
                "refunds_last_30_days": refunds_last_30_days,
                "reships_last_30_days": reships_last_30_days,
            },
        },
    )


class RefundTools(FakeTools):
    """Write tools and get_customer for the act node. down: the write tool is unreachable."""

    def __init__(
        self,
        dry_run: ToolResult | None = None,
        execute: ToolResult | None = None,
        down: bool = False,
        profile: ToolResult | str | None = None,
        record: ToolResult | None = None,
        write_tool: str = "issue_refund",
    ) -> None:
        super().__init__({"get_customer": profile or customer()})
        self._dry = dry_run or ToolResult(
            ok=True,
            data={
                "ok": True,
                "status": "proposed",
                "previously_refunded_paise": 0,
                "confirmed_duplicate": True,
            },
        )
        self._exec = execute or ToolResult(
            ok=True,
            data={
                "ok": True,
                "status": "executed",
                "amount_paise": 500,
                "refundable_after_paise": 0,
            },
        )
        self._record = record
        self._write_tool = write_tool
        self._down = down

    async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name == "record_risk":
            self.calls.append((name, dict(args)))
            return self._record or ToolResult(ok=True, data={"status": "proposed"})
        if name != self._write_tool:
            return await super().call(name, args)
        self.calls.append((name, dict(args)))
        if self._down:
            raise ToolUnavailableError("connection refused")
        return self._dry if args["dry_run"] else self._exec


def reship_tools(
    dry: dict[str, Any] | None = None, execute: dict[str, Any] | None = None, **kwargs: Any
) -> RefundTools:
    """Like RefundTools, for reship_order: by default a lost order of 500 paise."""
    dry_run = {
        "ok": True,
        "amount_paise": 500,
        "confirmed_lost": True,
        "has_other_orders": False,
        **(dry or {}),
    }
    executed = {"ok": True, "reshipment_id": "66666666-6666-4666-8666-666666666666"}
    return RefundTools(
        dry_run=ToolResult(ok=True, data=dry_run),
        execute=ToolResult(ok=True, data=executed if execute is None else execute),
        write_tool="reship_order",
        **kwargs,
    )

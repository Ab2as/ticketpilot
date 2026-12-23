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


def triage_step(
    category: str = "delivery_issue",
    priority: str = "medium",
    needs_action: bool = False,
    **extra: Any,
) -> str:
    """A triage answer. The graph's first LLM call is always triage."""
    return json.dumps(
        {"category": category, "priority": priority, "needs_action": needs_action, **extra}
    )


class FakeLLM(LLMProvider):
    """Returns scripted replies in order. An Exception in the script is raised instead."""

    def __init__(self, script: list[str | Exception]) -> None:
        self._script = list(script)
        self.calls: list[list[ChatMessage]] = []
        self.models: list[str | None] = []

    async def complete(
        self, messages: list[ChatMessage], *, model: str | None = None, temperature: float = 0.0
    ) -> LLMResponse:
        self.calls.append(list(messages))
        self.models.append(model)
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

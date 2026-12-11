r"""The agent graph: triage -> read ticket -> read-only tools -> draft reply.

    triage -> start -> agent -> tools -> agent -> ... -> END
       \-> END (needs human) when triage failed and fell back

Safety in code, not only in the prompt:
- triage output is advisory only (see app/agents/triage.py): it is context for the resolver,
  never used for authorization, for customer_id or alone to allow an action;
- only the read tools in READ_TOOLS can be called, with validated arguments;
- customer_id comes from the ticket record and is injected into every tool call;
- a step limit, per-call timeouts and retries with backoff; any failure ends the run
  with a safe "needs human" result instead of a guess;
- a reply that says or promises an action is rejected (no write tools exist yet).
"""

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Literal, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ValidationError, model_validator

from app.agents.llm_calls import complete_with_retries, load_json_answer
from app.agents.mcp_client import ToolClient, ToolResult, ToolUnavailableError
from app.agents.prompts.resolver import (
    ACTION_CLAIM_FEEDBACK,
    INVALID_OUTPUT_FEEDBACK,
    SYSTEM_PROMPT,
    ticket_message,
    tool_result_message,
)
from app.agents.tools import ToolArgsError, build_tool_args
from app.agents.triage import TriageResult, run_triage
from app.core.config import Settings
from app.core.llm import ChatMessage, LLMProvider
from app.safety.reply_checks import claims_action

NEEDS_HUMAN_REPLY = (
    "Thanks for reaching out. A member of our support team will look into this and get "
    "back to you soon."
)
# Format or policy corrections the model gets per run before the run is handed to a human.
MAX_CORRECTIONS = 1
# Tool results are cut to this many characters before they go into the prompt.
MAX_TOOL_RESULT_CHARS = 6000

Outcome = Literal["replied", "needs_human"]
EmitFn = Callable[[dict[str, Any]], Awaitable[None]]


class TicketContext(BaseModel):
    """The ticket as loaded from the database. customer_id is the only trusted owner id."""

    ticket_id: uuid.UUID
    customer_id: uuid.UUID
    subject: str
    body: str


class AgentDecision(BaseModel):
    thought: str = ""
    action: Literal["tool", "reply"]
    tool: str | None = None
    args: dict[str, Any] = {}
    reply: str | None = None

    @model_validator(mode="after")
    def _has_payload(self) -> "AgentDecision":
        if self.action == "tool" and not self.tool:
            raise ValueError("action 'tool' needs 'tool'")
        if self.action == "reply" and not (self.reply and self.reply.strip()):
            raise ValueError("action 'reply' needs a non-empty 'reply'")
        return self


class AgentResult(BaseModel):
    outcome: Outcome
    draft_reply: str
    reason: str | None = None
    steps: list[dict[str, Any]]
    tokens_in: int
    tokens_out: int
    llm_calls: int
    # None only when the run ended before triage (e.g. a crash or the MCP server was down).
    triage: TriageResult | None = None


class _State(TypedDict):
    messages: list[ChatMessage]
    steps: list[dict[str, Any]]
    # Resolver LLM calls; agent_max_steps applies to these only.
    llm_calls: int
    triage: TriageResult | None
    triage_llm_calls: int
    corrections: int
    tokens_in: int
    tokens_out: int
    pending: dict[str, Any] | None
    next: Literal["start", "agent", "tools", "end"]
    outcome: Outcome | None
    draft_reply: str | None
    reason: str | None


def parse_decision(text: str) -> AgentDecision:
    """Parse the model's JSON answer; a surrounding markdown code fence is removed first."""
    return AgentDecision.model_validate(load_json_answer(text))


async def _no_emit(event: dict[str, Any]) -> None:
    return None


def _build_graph(
    ticket: TicketContext,
    llm: LLMProvider,
    tools: ToolClient,
    settings: Settings,
    emit: EmitFn,
) -> Any:
    retries = settings.agent_max_retries
    backoff = settings.agent_retry_backoff_seconds

    async def record(state: _State, event: dict[str, Any]) -> list[dict[str, Any]]:
        event = {"step": state["llm_calls"], **event}
        await emit(event)
        return [*state["steps"], event]

    async def needs_human(state: _State, reason: str) -> dict[str, Any]:
        steps = await record(state, {"type": "needs_human", "reason": reason})
        return {
            "steps": steps,
            "next": "end",
            "outcome": "needs_human",
            "draft_reply": NEEDS_HUMAN_REPLY,
            "reason": reason,
        }

    async def correct(
        state: _State, update: dict[str, Any], event: str, feedback: str, reason: str
    ) -> dict[str, Any]:
        """Give the model one more try after a format or policy error, then hand over."""
        merged: _State = {**state, **update}  # type: ignore[typeddict-item]
        merged["steps"] = await record(merged, {"type": event})
        if merged["corrections"] >= MAX_CORRECTIONS:
            return {**update, "steps": merged["steps"], **(await needs_human(merged, reason))}
        messages = [*merged["messages"], ChatMessage(role="user", content=feedback)]
        return {
            **update,
            "steps": merged["steps"],
            "messages": messages,
            "corrections": merged["corrections"] + 1,
            "next": "agent",
        }

    async def triage(state: _State) -> dict[str, Any]:
        run = await run_triage(ticket.subject, ticket.body, llm=llm, settings=settings)
        # Advisory only: the result labels the ticket and gives the resolver context. It never
        # picks customer_id, authorizes anything or alone decides whether an action is allowed.
        result = run.result
        update: dict[str, Any] = {
            "triage": result,
            "triage_llm_calls": run.llm_calls,
            "tokens_in": state["tokens_in"] + run.tokens_in,
            "tokens_out": state["tokens_out"] + run.tokens_out,
            "next": "start",
        }
        merged: _State = {**state, **update}  # type: ignore[typeddict-item]
        merged["steps"] = await record(merged, {"type": "triage", **result.model_dump(mode="json")})
        if result.fallback:
            # The LLM is down or confused; the resolver would only waste calls.
            return {**update, **(await needs_human(merged, "triage_failed"))}
        return {**update, "steps": merged["steps"]}

    async def start(state: _State) -> dict[str, Any]:
        category = state["triage"].category if state["triage"] else None
        return {
            "messages": [
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(
                    role="user", content=ticket_message(ticket.subject, ticket.body, category)
                ),
            ]
        }

    async def agent(state: _State) -> dict[str, Any]:
        if state["llm_calls"] >= settings.agent_max_steps:
            return await needs_human(state, "max_steps")

        response = await complete_with_retries(llm, state["messages"], settings)
        if response is None:
            return await needs_human(state, "llm_unavailable")

        update: dict[str, Any] = {
            "llm_calls": state["llm_calls"] + 1,
            "tokens_in": state["tokens_in"] + (response.input_tokens or 0),
            "tokens_out": state["tokens_out"] + (response.output_tokens or 0),
            "messages": [*state["messages"], ChatMessage(role="assistant", content=response.text)],
        }
        merged: _State = {**state, **update}  # type: ignore[typeddict-item]

        try:
            decision = parse_decision(response.text)
        except (ValueError, ValidationError):
            return await correct(
                state, update, "invalid_output", INVALID_OUTPUT_FEEDBACK, "invalid_output"
            )

        steps = await record(merged, {"type": "thought", "text": decision.thought})
        update["steps"] = steps
        merged["steps"] = steps

        if decision.action == "reply":
            reply = (decision.reply or "").strip()
            if claims_action(reply):
                return await correct(
                    state, update, "reply_rejected", ACTION_CLAIM_FEEDBACK, "reply_claims_action"
                )
            steps = await record(merged, {"type": "reply", "text": reply})
            return {
                **update,
                "steps": steps,
                "next": "end",
                "outcome": "replied",
                "draft_reply": reply,
            }

        tool = decision.tool or ""
        try:
            args = build_tool_args(tool, decision.args, ticket.customer_id)
        except ToolArgsError as exc:
            steps = await record(merged, {"type": "tool_rejected", "tool": tool, "error": str(exc)})
            feedback = ChatMessage(role="user", content=f"Tool call rejected: {exc}")
            return {
                **update,
                "steps": steps,
                "messages": [*merged["messages"], feedback],
                "next": "agent",
            }
        return {**update, "pending": {"tool": tool, "args": args}, "next": "tools"}

    async def call_tool(state: _State) -> dict[str, Any]:
        pending = state["pending"]
        if pending is None:  # routing only sends here with a pending call
            return await needs_human(state, "internal_error")
        tool, args = pending["tool"], pending["args"]
        steps = await record(state, {"type": "tool_call", "tool": tool, "args": args})
        state = {**state, "steps": steps}

        result: ToolResult | None = None
        for attempt in range(retries + 1):
            try:
                async with asyncio.timeout(settings.mcp_tool_timeout_seconds):
                    result = await tools.call(tool, args)
                break
            except (ToolUnavailableError, TimeoutError):
                if attempt < retries:
                    await asyncio.sleep(backoff * 2**attempt)
        if result is None:
            return {"pending": None, **(await needs_human(state, "tool_unavailable"))}

        event: dict[str, Any] = {"type": "tool_result", "tool": tool, "ok": result.ok}
        event |= {"data": result.data} if result.ok else {"error": result.error}
        steps = await record(state, event)
        payload = json.dumps(result.data if result.ok else {"error": result.error}, default=str)
        message = ChatMessage(
            role="user", content=tool_result_message(tool, payload[:MAX_TOOL_RESULT_CHARS])
        )
        return {
            "steps": steps,
            "messages": [*state["messages"], message],
            "pending": None,
            "next": "agent",
        }

    def route(state: _State) -> str:
        return END if state["next"] == "end" else state["next"]

    graph = StateGraph(_State)
    graph.add_node("triage", triage)
    graph.add_node("start", start)
    graph.add_node("agent", agent)
    graph.add_node("tools", call_tool)
    graph.set_entry_point("triage")
    graph.add_conditional_edges("triage", route, ["start", END])
    graph.add_edge("start", "agent")
    graph.add_conditional_edges("agent", route, ["agent", "tools", END])
    graph.add_conditional_edges("tools", route, ["agent", END])
    return graph.compile()


async def run_resolver(
    ticket: TicketContext,
    *,
    llm: LLMProvider,
    tools: ToolClient,
    settings: Settings,
    emit: EmitFn | None = None,
) -> AgentResult:
    """Run the resolver on one ticket. Never raises for LLM/tool failures: it hands over."""
    graph = _build_graph(ticket, llm, tools, settings, emit or _no_emit)
    initial: _State = {
        "messages": [],
        "steps": [],
        "llm_calls": 0,
        "triage": None,
        "triage_llm_calls": 0,
        "corrections": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "pending": None,
        "next": "agent",
        "outcome": None,
        "draft_reply": None,
        "reason": None,
    }
    # Backstop only: the agent node enforces agent_max_steps itself.
    config = {"recursion_limit": 4 * settings.agent_max_steps + 10}
    try:
        final: _State = await graph.ainvoke(initial, config=config)
    except GraphRecursionError:
        return AgentResult(
            outcome="needs_human",
            draft_reply=NEEDS_HUMAN_REPLY,
            reason="max_steps",
            steps=[],
            tokens_in=0,
            tokens_out=0,
            llm_calls=0,
        )
    return AgentResult(
        outcome=final["outcome"] or "needs_human",
        draft_reply=final["draft_reply"] or NEEDS_HUMAN_REPLY,
        reason=final["reason"],
        steps=final["steps"],
        tokens_in=final["tokens_in"],
        tokens_out=final["tokens_out"],
        llm_calls=final["llm_calls"] + final["triage_llm_calls"],
        triage=final["triage"],
    )

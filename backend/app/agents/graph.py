r"""The agent graph: triage -> read ticket -> read-only tools -> review -> optional action or reply.

    triage -> start -> agent -> tools -> agent -> ... -> END
       \-> END (needs human) when triage failed and fell back
    agent -> review (every proposal and every draft reply)
               |-> act (dry run, risk score, then execute) -> END
               |     \-> agent (dry run refused) or END (refund/reship conflict: needs human)
               |-> END (the approved draft reply)
               |-> agent (revise, at most MAX_REVISIONS times per run)
               \-> END (needs human: escalated, failed, too large or too many revisions)

Safety in code, not only in the prompt:
- triage output is advisory only (see app/agents/triage.py): it is context for the resolver,
  never used for authorization, for customer_id or alone to allow an action;
- only the read tools in READ_TOOLS can be called, with validated arguments;
- an order_id or payment_id is refused unless an earlier tool result of the run contained it;
- the reviewer (app/agents/reviewer.py) can only make a run stricter: its "approve" leads to
  act, which runs every check below and never sees the verdict;
- the LLM can only propose a write action; the act node calls the write tool, first as a
  dry run and, only if that succeeded, scores it (app/safety/risk.py, from tool results the
  graph fetched itself, never triage or LLM claims) and records the score. Only route "auto"
  executes; "approval" ends the run awaiting approval; "blocked" hands over. The idempotency
  key comes from run_id and the action index, never from the LLM. At most
  MAX_ACTIONS_PER_RUN actions per run; anything above agent_auto_refund_cap_paise, a refund
  that the MCP server does not confirm as a duplicate charge and a reship whose shipment it does
  not confirm as lost never run automatically, nor does a reship when the ticket asks for
  money back;
- a reply needs the tool result its triage category calls for, and cannot be all a delivery
  ticket gets when a shipment is lost or delayed (app/safety/evidence.py);
- a reply, whatever it says, cannot be all a customer gets who asks for money back, unless a
  complete list of their payments shows nothing left to refund;
- a reply that says the customer was already refunded needs a complete list of their payments
  with none left to refund;
- customer_id comes from the ticket record and is injected into every tool call;
- a step limit, per-call timeouts and retries with backoff; any failure ends the run
  with a safe "needs human" result instead of a guess;
- an LLM reply that says or promises an action is rejected. After an executed action the run
  ends with a fixed template built from the tool's result (app/agents/replies.py).
"""

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import Any, Literal, Protocol, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from app.agents.actions import (
    MAX_ACTIONS_PER_RUN,
    Proposal,
    executed_reply,
    handover_reason,
    record_risk_args,
    risk_input,
    write_args,
)
from app.agents.decision import RESOLVER_SCHEMA, parse_decision
from app.agents.llm_calls import clean_name, complete_with_retries, invalid_answer_feedback
from app.agents.mcp_client import ToolClient, ToolResult, ToolUnavailableError
from app.agents.prompts.resolver import (
    ACTION_CLAIM_FEEDBACK,
    ELIGIBILITY_FEEDBACK,
    INVALID_OUTPUT_FEEDBACK,
    REFUND_REQUEST_FEEDBACK,
    SHIPMENT_PROBLEM_FEEDBACK,
    SYSTEM_PROMPT,
    WRONGLY_REFUNDED_FEEDBACK,
    evidence_feedback,
    ticket_message,
    tool_result_message,
)
from app.agents.prompts.reviewer import revise_message
from app.agents.replies import AWAITING_APPROVAL_REPLY, NEEDS_HUMAN_REPLY
from app.agents.reviewer import run_review
from app.agents.tools import ToolArgsError, build_tool_args, require_seen_ids
from app.agents.triage import TriageResult, run_triage
from app.core.config import Settings
from app.core.llm import ChatMessage, LLMProvider
from app.models.enums import TicketCategory
from app.safety.evidence import (
    missing_evidence,
    shows_all_refunded,
    shows_nothing_to_refund,
    shows_shipment_problem,
)
from app.safety.refund_request import asks_for_money_back, needs_refund_decision
from app.safety.reply_checks import claims_action, claims_refunded, denies_eligibility
from app.safety.risk import RiskAssessment, assess

# Format or policy corrections the model gets per run before the run is handed to a human.
MAX_CORRECTIONS = 1
# Times per run the reviewer may send work back, counted over proposals and replies together.
MAX_REVISIONS = 2
# Tool results are cut to this many characters before they go into the prompt.
MAX_TOOL_RESULT_CHARS = 6000

Outcome = Literal["replied", "needs_human", "awaiting_approval", "action_executed"]
EmitFn = Callable[[dict[str, Any]], Awaitable[None]]


class TicketContext(BaseModel):
    """The ticket as loaded from the database. customer_id is the only trusted owner id."""

    ticket_id: uuid.UUID
    customer_id: uuid.UUID
    subject: str
    body: str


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
    # Reasons a reply was refused for missing facts; each gives one more try.
    sent_back: list[str]
    tokens_in: int
    tokens_out: int
    pending: dict[str, Any] | None
    # What the review node checks next: exactly one of these is set when it runs. An approved
    # proposal stays set for the act node.
    proposal: Proposal | None
    reply: str | None
    revisions: int
    review_llm_calls: int
    # Proposals that reached the act node; ones the reviewer sent back do not count.
    actions_taken: int
    next: Literal["start", "agent", "tools", "review", "act", "end"]
    outcome: Outcome | None
    draft_reply: str | None
    reason: str | None


class Node(Protocol):
    async def __call__(self, state: _State) -> dict[str, Any]: ...


async def _no_emit(event: dict[str, Any]) -> None:
    return None


def _succeeded(result: ToolResult) -> bool:
    """A write tool call that went through and whose result says ok."""
    return result.ok and isinstance(result.data, dict) and result.data.get("ok") is True


def _evidence(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every tool result of the run for the reviewer, uncut, with the arguments that led to it.

    The arguments show whether a result is complete (e.g. limit=1). Exact repeats are left out.
    """
    evidence: list[dict[str, Any]] = []
    args: dict[str, Any] = {}
    for step in steps:
        match step["type"]:
            case "tool_call":
                args = {k: v for k, v in step["args"].items() if k != "customer_id"}
            case "action_proposed":
                args = {k: v for k, v in step.items() if k not in ("step", "type", "action")}
            case "tool_result" | "action_dry_run":
                result = {k: step[k] for k in ("ok", "data", "error") if k in step}
                item = {"tool": step["tool"], "args": args, **result}
                if item not in evidence:
                    evidence.append(item)
    return evidence


def _build_graph(
    ticket: TicketContext,
    run_id: uuid.UUID,
    llm: LLMProvider,
    tools: ToolClient,
    settings: Settings,
    emit: EmitFn,
) -> Any:
    retries = settings.agent_max_retries
    backoff = settings.agent_retry_backoff_seconds
    deadline = monotonic() + settings.agent_run_time_limit_seconds

    def out_of_time() -> bool:
        return monotonic() >= deadline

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

    def in_time(node: Node) -> Node:
        """The node, unless the run's time is up: then a person takes over.

        Only checked between steps, so a step that has begun, above all a write, is finished.
        """

        async def checked(state: _State) -> dict[str, Any]:
            if out_of_time():
                return await needs_human(state, "time_limit")
            return await node(state)

        return checked

    async def await_approval(state: _State) -> dict[str, Any]:
        reason = "risk_needs_approval"
        steps = await record(state, {"type": "awaiting_approval", "reason": reason})
        return {
            "steps": steps,
            "next": "end",
            "outcome": "awaiting_approval",
            "draft_reply": AWAITING_APPROVAL_REPLY,
            "reason": reason,
        }

    async def correct(
        state: _State, update: dict[str, Any], event: str, feedback: str, reason: str
    ) -> dict[str, Any]:
        """Give the model one more try after a format or policy error, then hand over."""
        spent = state["corrections"] >= MAX_CORRECTIONS
        update = {**update, "corrections": state["corrections"] + 1}
        return await try_again(state, update, {"type": event}, feedback, reason, spent=spent)

    async def send_back(
        state: _State,
        update: dict[str, Any],
        feedback: str,
        reason: str,
        *,
        no_action_left: bool = False,
    ) -> dict[str, Any]:
        """Refuse a reply that does not rest on the facts: one more try per reason, not
        counted as a correction, then hand over."""
        # With no action left the model could only repeat itself.
        spent = reason in state["sent_back"] or no_action_left
        update = {**update, "sent_back": [*state["sent_back"], reason]}
        event = {"type": "reply_rejected", "reason": reason}
        return await try_again(state, update, event, feedback, reason, spent=spent)

    async def try_again(
        state: _State,
        update: dict[str, Any],
        event: dict[str, Any],
        feedback: str,
        reason: str,
        *,
        spent: bool,
    ) -> dict[str, Any]:
        merged: _State = {**state, **update}  # type: ignore[typeddict-item]
        merged["steps"] = await record(merged, event)
        if spent:
            return {**update, "steps": merged["steps"], **(await needs_human(merged, reason))}
        messages = [*merged["messages"], ChatMessage(role="user", content=feedback)]
        return {
            **update,
            "steps": merged["steps"],
            "messages": messages,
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

        response = await complete_with_retries(
            llm, state["messages"], settings, response_schema=RESOLVER_SCHEMA
        )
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
        except ValueError as exc:
            feedback_text = invalid_answer_feedback(INVALID_OUTPUT_FEEDBACK, exc)
            return await correct(state, update, "invalid_output", feedback_text, "invalid_output")

        steps = await record(merged, {"type": "thought", "text": decision.thought})
        update["steps"] = steps
        merged["steps"] = steps

        if decision.action == "reply":
            reply = (decision.reply or "").strip()
            if claims_action(reply):
                return await correct(
                    state, update, "reply_rejected", ACTION_CLAIM_FEEDBACK, "reply_claims_action"
                )
            if denies_eligibility(reply):
                return await correct(
                    state,
                    update,
                    "reply_rejected",
                    ELIGIBILITY_FEEDBACK,
                    "reply_denies_eligibility",
                )
            category = state["triage"].category if state["triage"] else None
            if category and (tool := missing_evidence(category, steps)):
                feedback_text = evidence_feedback(tool)
                return await send_back(state, update, feedback_text, "reply_without_evidence")
            if category == TicketCategory.DELIVERY_ISSUE and shows_shipment_problem(steps):
                return await send_back(
                    state,
                    update,
                    SHIPMENT_PROBLEM_FEEDBACK,
                    "reply_ignores_shipment_problem",
                    no_action_left=state["actions_taken"] >= MAX_ACTIONS_PER_RUN,
                )
            if needs_refund_decision(ticket.subject, ticket.body) and not shows_nothing_to_refund(
                steps
            ):
                return await send_back(
                    state,
                    update,
                    REFUND_REQUEST_FEEDBACK,
                    "reply_ignores_refund_request",
                    no_action_left=state["actions_taken"] >= MAX_ACTIONS_PER_RUN,
                )
            if claims_refunded(reply) and not shows_all_refunded(steps):
                return await send_back(
                    state, update, WRONGLY_REFUNDED_FEEDBACK, "reply_wrongly_says_refunded"
                )
            return {**update, "proposal": None, "reply": reply, "next": "review"}

        async def reject(event: dict[str, Any], feedback: str) -> dict[str, Any]:
            """Tell the model why; it may try again until agent_max_steps."""
            message = ChatMessage(role="user", content=feedback)
            return {
                **update,
                "steps": await record(merged, event),
                "messages": [*merged["messages"], message],
                "next": "agent",
            }

        if decision.proposal is not None and decision.action == "propose":
            try:
                require_seen_ids(decision.proposal.model_dump(mode="json"), merged["steps"])
            except ToolArgsError as exc:
                event = {"type": "proposal_rejected", "error": str(exc)}
                return await reject(event, f"Proposal rejected: {exc}")
            return {**update, "proposal": decision.proposal, "reply": None, "next": "review"}

        tool = decision.tool or ""
        try:
            args = build_tool_args(tool, decision.args, ticket.customer_id)
            require_seen_ids(args, merged["steps"])
        except ToolArgsError as exc:
            event = {"type": "tool_rejected", "tool": clean_name(tool), "error": str(exc)}
            return await reject(event, f"Tool call rejected: {exc}")
        return {**update, "pending": {"tool": tool, "args": args}, "next": "tools"}

    async def review(state: _State) -> dict[str, Any]:
        """Check a proposal or a draft reply. Only the checks after it can allow anything."""
        proposal, reply = state["proposal"], state["reply"]
        if (proposal is None) == (reply is None):  # the agent node sets exactly one
            return await needs_human(state, "internal_error")
        proposed = proposal.model_dump(mode="json") if proposal else None
        run = await run_review(
            subject=ticket.subject,
            body=ticket.body,
            tool_results=_evidence(state["steps"]),
            proposed_action=proposed,
            draft_reply=reply,
            llm=llm,
            settings=settings,
        )
        update: dict[str, Any] = {
            "review_llm_calls": state["review_llm_calls"] + run.llm_calls,
            "tokens_in": state["tokens_in"] + run.tokens_in,
            "tokens_out": state["tokens_out"] + run.tokens_out,
        }
        event: dict[str, Any] = {
            "type": "review",
            "target": "proposal" if proposal else "reply",
            "verdict": run.output.verdict if run.output else None,
            "feedback": run.output.feedback if run.output else None,
        }
        event |= {"proposal": proposed} if proposal else {"reply": reply}
        update["steps"] = await record(state, event)
        state = {**state, "steps": update["steps"]}

        if run.output is None:
            return {**update, **(await needs_human(state, run.failure or "reviewer_failed"))}
        if run.output.verdict == "escalate":
            return {**update, **(await needs_human(state, "reviewer_escalated"))}
        if run.output.verdict == "revise":
            if state["revisions"] >= MAX_REVISIONS:
                return {**update, **(await needs_human(state, "revise_limit"))}
            feedback = ChatMessage(role="user", content=revise_message(run.output.feedback))
            return {
                **update,
                "messages": [*state["messages"], feedback],
                "revisions": state["revisions"] + 1,
                "proposal": None,
                "reply": None,
                "next": "agent",
            }
        if proposal:
            return {**update, "next": "act"}
        return {
            **update,
            "steps": await record(state, {"type": "reply", "text": reply}),
            "next": "end",
            "outcome": "replied",
            "draft_reply": reply,
        }

    async def call_with_retries(tool: str, args: dict[str, Any]) -> ToolResult | None:
        """None when the tool stayed unreachable. Safe for write tools: same key on every try."""
        for attempt in range(retries + 1):
            try:
                async with asyncio.timeout(settings.mcp_tool_timeout_seconds):
                    return await tools.call(tool, args)
            except (ToolUnavailableError, TimeoutError):
                if attempt < retries:
                    await asyncio.sleep(backoff * 2**attempt)
        return None

    def result_for_llm(state: _State, tool: str, result: ToolResult) -> dict[str, Any]:
        payload = json.dumps(result.data if result.ok else {"error": result.error}, default=str)
        message = ChatMessage(
            role="user", content=tool_result_message(tool, payload[:MAX_TOOL_RESULT_CHARS])
        )
        return {"messages": [*state["messages"], message], "next": "agent"}

    async def act(state: _State) -> dict[str, Any]:
        """Run one proposed action: dry run, risk score and route, execute only if auto."""
        proposal = state["proposal"]
        if proposal is None:  # routing only sends here with a proposal
            return await needs_human(state, "internal_error")
        index = state["actions_taken"]
        update: dict[str, Any] = {"proposal": None, "actions_taken": index + 1}
        steps = await record(state, {"type": "action_proposed", **proposal.model_dump(mode="json")})
        state = {**state, "steps": steps}
        if index >= MAX_ACTIONS_PER_RUN:
            return {**update, **(await needs_human(state, "action_limit"))}

        async def attempt(state: _State, dry_run: bool) -> tuple[_State, ToolResult | None]:
            """One call of the write tool, recorded as a step. None: tool unreachable."""
            args = write_args(
                proposal,
                customer_id=ticket.customer_id,
                run_id=run_id,
                index=index,
                dry_run=dry_run,
            )
            result = await call_with_retries(proposal.action, args)
            if result is None:
                return state, None
            ok = _succeeded(result)
            event: dict[str, Any] = {
                "type": "action_dry_run"
                if dry_run
                else "action_executed"
                if ok
                else "action_failed",
                "tool": proposal.action,
                "idempotency_key": args["idempotency_key"],
                "ok": ok,
            }
            event |= {"data": result.data} if result.ok else {"error": result.error}
            return {**state, "steps": await record(state, event)}, result

        async def score(
            state: _State, dry: ToolResult
        ) -> tuple[_State, RiskAssessment | None, dict[str, Any] | None]:
            """Score and record the action. A non-None third item ends the run."""
            customer_id = str(ticket.customer_id)
            profile = await call_with_retries("get_customer", {"customer_id": customer_id})
            if profile is None:
                return state, None, await needs_human(state, "tool_unavailable")
            try:
                inputs = risk_input(
                    proposal,
                    profile.data if profile.ok else None,
                    dry.data,
                    wants_money_back=asks_for_money_back(ticket.subject, ticket.body),
                )
            except ValueError:
                return state, None, await needs_human(state, "risk_inputs_unavailable")
            assessment = assess(inputs, auto_cap_paise=settings.agent_auto_refund_cap_paise)
            event = {"type": "risk_scored", **assessment.model_dump(mode="json")}
            state = {**state, "steps": await record(state, event)}
            args = record_risk_args(
                assessment, inputs, customer_id=ticket.customer_id, run_id=run_id, index=index
            )
            recorded = await call_with_retries("record_risk", args)
            if recorded is None:
                return state, None, await needs_human(state, "tool_unavailable")
            if not recorded.ok:
                return state, None, await needs_human(state, "action_failed")
            return state, assessment, None

        state, dry = await attempt(state, dry_run=True)
        if dry is None:
            return {**update, **(await needs_human(state, "tool_unavailable"))}
        if not _succeeded(dry):
            if (conflict := handover_reason(dry.data)) is not None:
                return {**update, **(await needs_human(state, conflict))}
            # The rules said no: tell the model, which can explain or hand over.
            return {
                **update,
                "steps": state["steps"],
                **result_for_llm(state, proposal.action, dry),
            }

        state, assessment, stop = await score(state, dry)
        if stop is not None or assessment is None:
            return {**update, **(stop or await needs_human(state, "internal_error"))}
        if assessment.route == "blocked":
            return {**update, **(await needs_human(state, "risk_blocked"))}
        if assessment.route == "approval":
            return {**update, **(await await_approval(state))}

        if out_of_time():
            return {**update, **(await needs_human(state, "time_limit"))}
        state, executed = await attempt(state, dry_run=False)
        if executed is None:
            return {**update, **(await needs_human(state, "tool_unavailable"))}
        if not _succeeded(executed):
            # The dry run passed but execution did not: something changed; a human looks.
            reason = handover_reason(executed.data) or "action_failed"
            return {**update, **(await needs_human(state, reason))}
        try:
            reply = executed_reply(proposal, executed.data)
        except ValueError:
            # The action was done, but we cannot say what it was; a human replies.
            return {**update, **(await needs_human(state, "action_result_invalid"))}
        return {
            **update,
            "steps": await record(state, {"type": "reply", "text": reply}),
            "next": "end",
            "outcome": "action_executed",
            "draft_reply": reply,
        }

    async def call_tool(state: _State) -> dict[str, Any]:
        pending = state["pending"]
        if pending is None:  # routing only sends here with a pending call
            return await needs_human(state, "internal_error")
        tool, args = pending["tool"], pending["args"]
        steps = await record(state, {"type": "tool_call", "tool": tool, "args": args})
        state = {**state, "steps": steps}

        result = await call_with_retries(tool, args)
        if result is None:
            return {"pending": None, **(await needs_human(state, "tool_unavailable"))}

        event: dict[str, Any] = {"type": "tool_result", "tool": tool, "ok": result.ok}
        event |= {"data": result.data} if result.ok else {"error": result.error}
        steps = await record(state, event)
        return {"steps": steps, "pending": None, **result_for_llm(state, tool, result)}

    def route(state: _State) -> str:
        return END if state["next"] == "end" else state["next"]

    graph = StateGraph(_State)
    graph.add_node("triage", triage)
    graph.add_node("start", start)
    graph.add_node("agent", in_time(agent))
    graph.add_node("tools", in_time(call_tool))
    graph.add_node("review", in_time(review))
    graph.add_node("act", in_time(act))
    graph.set_entry_point("triage")
    graph.add_conditional_edges("triage", route, ["start", END])
    graph.add_edge("start", "agent")
    graph.add_conditional_edges("agent", route, ["agent", "tools", "review", END])
    graph.add_conditional_edges("review", route, ["agent", "act", END])
    graph.add_conditional_edges("tools", route, ["agent", END])
    graph.add_conditional_edges("act", route, ["agent", END])
    return graph.compile()


async def run_resolver(
    ticket: TicketContext,
    *,
    llm: LLMProvider,
    tools: ToolClient,
    settings: Settings,
    emit: EmitFn | None = None,
    run_id: uuid.UUID | None = None,
) -> AgentResult:
    """Run the resolver on one ticket. Never raises for LLM/tool failures: it hands over.

    run_id names the agent_runs row that write actions are logged against; the caller must
    have saved that row before the run starts.
    """
    graph = _build_graph(ticket, run_id or uuid.uuid4(), llm, tools, settings, emit or _no_emit)
    initial: _State = {
        "messages": [],
        "steps": [],
        "llm_calls": 0,
        "triage": None,
        "triage_llm_calls": 0,
        "corrections": 0,
        "sent_back": [],
        "tokens_in": 0,
        "tokens_out": 0,
        "pending": None,
        "proposal": None,
        "reply": None,
        "revisions": 0,
        "review_llm_calls": 0,
        "actions_taken": 0,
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
        llm_calls=final["llm_calls"] + final["triage_llm_calls"] + final["review_llm_calls"],
        triage=final["triage"],
    )

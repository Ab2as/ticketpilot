"""The triage agent: category, priority and whether the ticket needs an action.

Triage output is ADVISORY ONLY. It must never be used for authorization, never to choose
customer_id, and never on its own to decide whether an action is allowed. It is context for
the resolver and a label on the ticket; risk gating for actions will use code rules later.
"""

from pydantic import BaseModel, ConfigDict, StrictBool

from app.agents.llm_calls import (
    complete_with_retries,
    invalid_answer_feedback,
    load_json_answer,
    response_schema_for,
)
from app.agents.prompts.resolver import ticket_message
from app.agents.prompts.triage import INVALID_TRIAGE_FEEDBACK, SYSTEM_PROMPT
from app.core.config import Settings
from app.core.llm import ChatMessage, LLMProvider
from app.models.enums import TicketCategory, TicketPriority

# Bad answers the model gets before triage falls back.
MAX_TRIAGE_CORRECTIONS = 1


class _TriageOutput(BaseModel):
    """What the model must answer. Unknown keys (e.g. a customer_id) are dropped."""

    model_config = ConfigDict(extra="ignore")

    category: TicketCategory
    priority: TicketPriority
    needs_action: StrictBool


TRIAGE_SCHEMA = response_schema_for(_TriageOutput)


class TriageResult(BaseModel):
    """Advisory triage labels; see the module docstring for what they must never decide."""

    category: TicketCategory
    priority: TicketPriority
    needs_action: bool
    # True when the model failed and these are the safe defaults below, not its answer.
    fallback: bool = False


FALLBACK_TRIAGE = TriageResult(
    category=TicketCategory.ESCALATION,
    priority=TicketPriority.MEDIUM,
    needs_action=True,
    fallback=True,
)


class TriageRun(BaseModel):
    result: TriageResult
    llm_calls: int
    tokens_in: int
    tokens_out: int


async def run_triage(subject: str, body: str, *, llm: LLMProvider, settings: Settings) -> TriageRun:
    """Classify a ticket. Never raises for LLM failures or bad output: it falls back."""
    messages = [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=ticket_message(subject, body)),
    ]
    llm_calls = tokens_in = tokens_out = 0
    for attempt in range(MAX_TRIAGE_CORRECTIONS + 1):
        response = await complete_with_retries(
            llm,
            messages,
            settings,
            model=settings.llm_model_triage,
            response_schema=TRIAGE_SCHEMA,
        )
        if response is None:
            break
        llm_calls += 1
        tokens_in += response.input_tokens or 0
        tokens_out += response.output_tokens or 0
        try:
            output = _TriageOutput.model_validate(load_json_answer(response.text))
        except ValueError as exc:
            if attempt < MAX_TRIAGE_CORRECTIONS:
                messages = [
                    *messages,
                    ChatMessage(role="assistant", content=response.text),
                    ChatMessage(
                        role="user", content=invalid_answer_feedback(INVALID_TRIAGE_FEEDBACK, exc)
                    ),
                ]
            continue
        return TriageRun(
            result=TriageResult(**output.model_dump()),
            llm_calls=llm_calls,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
    return TriageRun(
        result=FALLBACK_TRIAGE, llm_calls=llm_calls, tokens_in=tokens_in, tokens_out=tokens_out
    )

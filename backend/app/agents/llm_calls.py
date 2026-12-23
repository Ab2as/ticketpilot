"""Helpers shared by the agent nodes for calling the LLM and reading its JSON answers."""

import asyncio
import json
import logging
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.llm import ChatMessage, LLMError, LLMProvider, LLMResponse

logger = logging.getLogger("ticketpilot.agent")

# Longest description of what was wrong that goes into a retry message.
MAX_PROBLEM_CHARS = 500
_MAX_PROBLEMS = 3
_MAX_FIELD_CHARS = 40

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def load_json_answer(text: str) -> Any:
    """Parse the model's JSON answer; a surrounding markdown code fence is removed first.

    Raises ValueError (json.JSONDecodeError) when the text is not JSON.
    """
    match = _FENCE.match(text)
    raw = match.group(1) if match else text
    return json.loads(raw.strip())


def response_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON schema to ask for, from the model that checks the answer.

    Stricter than the model in one way: fields with a default must be answered too.
    """
    schema = model.model_json_schema()
    return {**schema, "required": list(schema["properties"]), "additionalProperties": False}


def _field_name(loc: tuple[int | str, ...]) -> str:
    """The field's path. An unexpected field's name is the model's own text, so it is cleaned."""
    parts = [re.sub(r"[^\w-]", "?", str(part))[:_MAX_FIELD_CHARS] for part in loc]
    return ".".join(parts) or "answer"


def invalid_answer_feedback(instruction: str, exc: ValueError) -> str:
    """The retry message: the instruction, then which fields were wrong and what is allowed."""
    if isinstance(exc, ValidationError):
        errors = exc.errors(include_url=False, include_input=False, include_context=False)
        problem = "; ".join(f"{_field_name(e['loc'])}: {e['msg']}" for e in errors[:_MAX_PROBLEMS])
    elif isinstance(exc, json.JSONDecodeError):
        problem = f"not valid JSON: {exc.msg} at character {exc.pos}"
    else:
        return instruction
    return f"{instruction}\nWhat was wrong: {problem[:MAX_PROBLEM_CHARS]}"


async def complete_with_retries(
    llm: LLMProvider,
    messages: list[ChatMessage],
    settings: Settings,
    *,
    model: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> LLMResponse | None:
    """One LLM call with a timeout and retries with exponential backoff.

    When an earlier attempt failed in a way the schema may have caused, the last one goes without
    response_schema (so this needs at least one retry). The prompt still describes the format and
    the caller checks the answer.

    Returns None when every attempt failed; the caller hands the ticket to a human.
    """
    retries = settings.agent_max_retries
    schema_suspect = False
    for attempt in range(retries + 1):
        try:
            async with asyncio.timeout(settings.llm_timeout_seconds):
                return await llm.complete(messages, model=model, response_schema=response_schema)
        except (LLMError, TimeoutError) as exc:
            if attempt == retries:
                break
            schema_suspect |= isinstance(exc, LLMError) and exc.schema_may_be_cause
            if attempt == retries - 1 and schema_suspect:
                logger.warning(json.dumps({"event": "llm_last_attempt_without_schema"}))
                response_schema = None
            await asyncio.sleep(settings.agent_retry_backoff_seconds * 2**attempt)
    return None

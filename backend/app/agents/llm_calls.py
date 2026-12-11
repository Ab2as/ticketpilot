"""Helpers shared by the agent nodes for calling the LLM and reading its JSON answers."""

import asyncio
import json
import re
from typing import Any

from app.core.config import Settings
from app.core.llm import ChatMessage, LLMError, LLMProvider, LLMResponse

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def load_json_answer(text: str) -> Any:
    """Parse the model's JSON answer; a surrounding markdown code fence is removed first.

    Raises ValueError (json.JSONDecodeError) when the text is not JSON.
    """
    match = _FENCE.match(text)
    raw = match.group(1) if match else text
    return json.loads(raw.strip())


async def complete_with_retries(
    llm: LLMProvider,
    messages: list[ChatMessage],
    settings: Settings,
    *,
    model: str | None = None,
) -> LLMResponse | None:
    """One LLM call with a timeout and retries with exponential backoff.

    Returns None when every attempt failed; the caller hands the ticket to a human.
    """
    retries = settings.agent_max_retries
    for attempt in range(retries + 1):
        try:
            async with asyncio.timeout(settings.llm_timeout_seconds):
                return await llm.complete(messages, model=model)
        except (LLMError, TimeoutError):
            if attempt < retries:
                await asyncio.sleep(settings.agent_retry_backoff_seconds * 2**attempt)
    return None

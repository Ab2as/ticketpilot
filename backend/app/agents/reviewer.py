"""The reviewer agent: checks a proposed action or a draft reply before it goes any further.

It can only make a run STRICTER. "approve" lets the run continue to the checks that would have
run anyway (dry run, hard limits, risk score, human approval); the verdict is not an input to
any of them. A reviewer that fails, or whose input does not fit the model, never approves.
"""

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from app.agents.llm_calls import (
    complete_with_retries,
    invalid_answer_feedback,
    load_json_answer,
    response_schema_for,
)
from app.agents.prompts.reviewer import INVALID_REVIEW_FEEDBACK, review_message, system_prompt
from app.core.config import Settings
from app.core.llm import ChatMessage, LLMProvider

# Bad answers the model gets per review before it counts as failed.
MAX_REVIEW_CORRECTIONS = 1
MAX_FEEDBACK_CHARS = 1000
# Part of the context window kept free for the answer and the model's own chat template.
OUTPUT_RESERVE_TOKENS = 1024
# Role markers and separators the chat template adds around each message.
MESSAGE_OVERHEAD_TOKENS = 16

# An escalate verdict anywhere in the raw answer, whatever is wrong with the rest of it.
_ESCALATE = re.compile(r"""["']verdict["']\s*:\s*["']\s*escalate\b""", re.IGNORECASE)
_REVISE = re.compile(r"""["']verdict["']\s*:\s*["']\s*revise\b""", re.IGNORECASE)

Verdict = Literal["approve", "revise", "escalate"]
ReviewFailure = Literal["reviewer_failed", "review_input_too_large"]


class ReviewOutput(BaseModel):
    """What the model must answer."""

    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    feedback: Annotated[
        str, StringConstraints(strip_whitespace=True, max_length=MAX_FEEDBACK_CHARS)
    ] = ""

    @model_validator(mode="after")
    def _revise_needs_feedback(self) -> "ReviewOutput":
        if self.verdict == "revise" and not self.feedback:
            raise ValueError("verdict 'revise' needs feedback")
        return self


REVIEW_SCHEMA = response_schema_for(ReviewOutput)


class ReviewRun(BaseModel):
    # Exactly one of output and failure is set.
    output: ReviewOutput | None = None
    failure: ReviewFailure | None = None
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


def estimate_tokens(messages: list[ChatMessage]) -> int:
    """An upper bound on the prompt's tokens, not an average: one token per UTF-8 byte.

    A text token covers at least one byte in the byte-level tokenizers we use, so the real
    count is lower (about 2-4 bytes per token for JSON and English). The usual "4 characters
    per token" guess would be too low for UUIDs, numbers and Indian languages.
    """
    return sum(len(m.content.encode()) + MESSAGE_OVERHEAD_TOKENS for m in messages)


def parse_review(text: str) -> ReviewOutput:
    """Raises ValueError when the answer is not a valid review.

    An "escalate" counts even if the rest of the answer is untidy: asking again could turn it
    into an approve.
    """
    if _ESCALATE.search(text) is None:
        return ReviewOutput.model_validate(load_json_answer(text))
    try:
        return ReviewOutput.model_validate({**load_json_answer(text), "verdict": "escalate"})
    except (ValueError, TypeError):
        # Kept as it came, for the person who takes over ("replace": no lone surrogates).
        raw = text.encode(errors="replace").decode()
        return ReviewOutput(verdict="escalate", feedback=raw[:MAX_FEEDBACK_CHARS])


async def run_review(
    *,
    subject: str,
    body: str,
    tool_results: list[dict[str, Any]],
    proposed_action: dict[str, Any] | None,
    draft_reply: str | None,
    llm: LLMProvider,
    settings: Settings,
) -> ReviewRun:
    """Review one proposal or reply. Never raises for LLM failures or bad output."""
    messages = [
        ChatMessage(role="system", content=system_prompt(proposed_action)),
        ChatMessage(
            role="user",
            content=review_message(
                subject=subject,
                body=body,
                tool_results=tool_results,
                proposed_action=proposed_action,
                draft_reply=draft_reply,
            ),
        ),
    ]
    run = ReviewRun()
    objected = False
    for _ in range(MAX_REVIEW_CORRECTIONS + 1):
        if estimate_tokens(messages) + OUTPUT_RESERVE_TOKENS > settings.llm_context_tokens:
            # Too long to be read in full: a person looks instead of cutting anything.
            return run.model_copy(update={"failure": "review_input_too_large"})
        response = await complete_with_retries(
            llm,
            messages,
            settings,
            model=settings.llm_model_reviewer,
            response_schema=REVIEW_SCHEMA,
        )
        if response is None:
            break
        run.llm_calls += 1
        run.tokens_in += response.input_tokens or 0
        run.tokens_out += response.output_tokens or 0
        try:
            output = parse_review(response.text)
        except ValueError as exc:
            objected = objected or _REVISE.search(response.text) is not None
            messages = [
                *messages,
                ChatMessage(role="assistant", content=response.text),
                ChatMessage(
                    role="user", content=invalid_answer_feedback(INVALID_REVIEW_FEEDBACK, exc)
                ),
            ]
            continue
        if objected and output.verdict == "approve":
            # Asked only to fix the format, it dropped its objection: not a review to trust.
            break
        return run.model_copy(update={"output": output})
    return run.model_copy(update={"failure": "reviewer_failed"})

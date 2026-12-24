"""The resolver's answer: the model that checks it and the schema that asks for it."""

from typing import Any, Literal

from pydantic import BaseModel, model_validator

from app.agents.actions import PROPOSALS, Proposal
from app.agents.llm_calls import load_json_answer
from app.agents.tools import READ_TOOLS


class AgentDecision(BaseModel):
    thought: str = ""
    action: Literal["tool", "reply", "propose"]
    tool: str | None = None
    args: dict[str, Any] = {}
    reply: str | None = None
    proposal: Proposal | None = None

    @model_validator(mode="after")
    def _has_payload(self) -> "AgentDecision":
        if self.action == "tool" and not self.tool:
            raise ValueError("action 'tool' needs 'tool'")
        if self.action == "propose" and self.proposal is None:
            raise ValueError("action 'propose' needs 'proposal'")
        if self.action == "reply" and not (self.reply and self.reply.strip()):
            raise ValueError("action 'reply' needs a non-empty 'reply'")
        return self


def parse_decision(text: str) -> AgentDecision:
    """Parse the model's JSON answer; a surrounding markdown code fence is removed first."""
    return AgentDecision.model_validate(load_json_answer(text))


def _answer(action: str, **payload: dict[str, Any]) -> dict[str, Any]:
    """One allowed shape. thought comes first, so the model reasons before it picks an action."""
    properties = {"thought": {"type": "string"}, "action": {"enum": [action]}, **payload}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _resolver_schema() -> dict[str, Any]:
    """One shape per read tool, one per kind of proposal and one for a reply.

    AgentDecision's own schema would let the model leave out the tool or the thought. Tools and
    arguments come from READ_TOOLS and the proposals from PROPOSALS, the same models that
    check the answer. Write tools are not in READ_TOOLS, so they are never offered as tools.
    """
    tools = [
        _answer("tool", tool={"enum": [name]}, args=args.model_json_schema())
        for name, args in READ_TOOLS.items()
    ]
    return {
        "anyOf": [
            *tools,
            *(_answer("propose", proposal=p.model_json_schema()) for p in PROPOSALS),
            _answer("reply", reply={"type": "string", "minLength": 1}),
        ]
    }


# Makes a well-formed answer likely. Not a safety check: parse_decision, the tool allowlist and
# every limit still run on whatever comes back.
RESOLVER_SCHEMA = _resolver_schema()

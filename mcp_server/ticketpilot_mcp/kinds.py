"""What every kind of action has in common, and what each kind must say for itself.

actions.py runs the same steps for every action: dry run, risk score, execution, approval, undo.
An ActionKind (refunds.py, reships.py) only holds the rules of one tool and the change it makes.
"""

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, Field, StringConstraints, computed_field
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.enums import ActionStatus
from app.models.support import Action
from app.safety.handover import HandoverReason, handover_reason_for
from app.safety.risk import RiskAction
from ticketpilot_mcp.schemas import _Input

IdempotencyKey = Annotated[
    str,
    StringConstraints(min_length=1, max_length=128),
    Field(description="Set by the agent graph, never by the LLM. Same key = same action."),
]
Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class ActionInput(_Input):
    run_id: uuid.UUID
    idempotency_key: IdempotencyKey
    dry_run: bool

    def audit_params(self) -> dict[str, Any]:
        """What the caller asked for, as stored in actions.params."""
        return self.model_dump(mode="json", exclude={"run_id", "idempotency_key", "dry_run"})


class ActionResultOut(BaseModel):
    ok: bool
    dry_run: bool
    replayed: bool = Field(
        default=False, description="True when this key was seen before and nothing new was done."
    )
    action_id: uuid.UUID
    status: ActionStatus
    error: str | None = None

    @computed_field(description="Set when this refusal must go to a person.")  # type: ignore[prop-decorator]
    @property
    def handover_reason(self) -> HandoverReason | None:
        return handover_reason_for(self.error)


@dataclass(frozen=True)
class AutoFacts:
    """What decides whether an action may run without a person."""

    # Our own data shows it is owed, and no person undid or rejected one for this order.
    owed: bool
    # The customer has another order they may mean instead.
    has_other_orders: bool = False

    @property
    def met(self) -> bool:
        return self.owed and not self.has_other_orders


class ActionKind[P: ActionInput, R: ActionResultOut, T](ABC):
    """The rules and effects of one write tool. P: its input, R: its result, T: the row(s) it
    acts on. None as a target means "not found, or not this customer's"."""

    tool: ClassVar[RiskAction]
    undo_tool: ClassVar[str]
    input_model: type[P]
    result_model: type[R]
    # Messages for a broken automatic rule: when the score is recorded, and at execution.
    auto_not_allowed: ClassVar[str]
    auto_no_longer_allowed: ClassVar[str]
    failed_at_execution: ClassVar[str]

    @abstractmethod
    async def load(self, session: AsyncSession, params: P, *, lock: bool) -> T | None:
        """The target, only if it belongs to params.customer_id."""

    @abstractmethod
    async def violation(self, session: AsyncSession, target: T | None, params: P) -> str | None:
        """The rule this action breaks right now, or None. Holds for people too."""

    @abstractmethod
    async def auto_facts(
        self, session: AsyncSession, target: T | None, params: P, *, now: datetime
    ) -> AutoFacts:
        """Read from our own data, never from the caller. now: the clock of the risk score."""

    @abstractmethod
    def amount_paise(self, target: T, params: P) -> int:
        """What the action is worth: compared with the cap and scored."""

    @abstractmethod
    def previously_refunded_paise(self, target: T) -> int: ...

    @abstractmethod
    def edited(self, params: P, edited_params: dict[str, Any] | None) -> P:
        """The action with a reviewer's change. Raises ToolError when that is not allowed."""

    @abstractmethod
    def result(
        self,
        params: P,
        action_id: uuid.UUID,
        status: ActionStatus,
        target: T | None,
        error: str | None,
    ) -> R: ...

    @abstractmethod
    def with_auto_facts(self, result: R, facts: AutoFacts) -> R:
        """The dry run's result, saying what the automatic rule found."""

    @abstractmethod
    async def executed_result(self, session: AsyncSession, action: Action, params: P) -> R:
        """What an executed action did, from its undo payload."""

    @abstractmethod
    async def apply(
        self, session: AsyncSession, action: Action, target: T, params: P, now: datetime
    ) -> R:
        """Make the change and store in action.undo_payload what undo needs."""

    @abstractmethod
    async def undo(
        self, session: AsyncSession, action: Action, customer_id: uuid.UUID
    ) -> str | None:
        """Reverse the change, or return why that is not possible any more."""

    @abstractmethod
    def undo_details(self, undo_payload: dict[str, Any]) -> dict[str, Any]:
        """What was undone, for the undo's own audit row."""

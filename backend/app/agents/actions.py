"""Actions the resolver may propose, and how the graph turns a proposal into write-tool calls.

The LLM only fills the proposal. customer_id, run_id, the idempotency key and dry_run are set
by the graph; a proposal that tries to set them is invalid (extra="forbid").
"""

import uuid
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Actions per run the graph will execute. More proposals go to a human.
MAX_ACTIONS_PER_RUN = 1


class RefundProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["issue_refund"]
    payment_id: uuid.UUID
    amount_paise: int = Field(gt=0, le=10**12)
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


def idempotency_key(run_id: uuid.UUID, index: int) -> str:
    """Same run and same action index = same key, so a retried call never acts twice."""
    return f"{run_id}:{index}"


def refund_args(
    proposal: RefundProposal,
    *,
    customer_id: uuid.UUID,
    run_id: uuid.UUID,
    index: int,
    dry_run: bool,
) -> dict[str, Any]:
    return {
        "customer_id": str(customer_id),
        "run_id": str(run_id),
        "idempotency_key": idempotency_key(run_id, index),
        "payment_id": str(proposal.payment_id),
        "amount_paise": proposal.amount_paise,
        "reason": proposal.reason,
        "dry_run": dry_run,
    }

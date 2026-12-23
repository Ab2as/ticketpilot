"""Actions the resolver may propose, and how the graph turns a proposal into write-tool calls.

The LLM only fills the proposal. customer_id, run_id, the idempotency key and dry_run are set
by the graph; a proposal that tries to set them is invalid (extra="forbid").
"""

import uuid
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from app.models.enums import CustomerPlan
from app.safety.risk import RiskAssessment, RiskInput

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


class _RefundHistory(BaseModel):
    refunds_last_30_days: int = Field(ge=0)


class _CustomerProfile(BaseModel):
    """The parts of a get_customer result that risk scoring uses."""

    plan: CustomerPlan
    lifetime_value_paise: int = Field(ge=0)
    refund_history: _RefundHistory


class _DryRunFacts(BaseModel):
    previously_refunded_paise: int = Field(ge=0)
    confirmed_duplicate: StrictBool


class ExecutedRefund(BaseModel):
    """The parts of an executed issue_refund result that the customer reply uses."""

    amount_paise: int = Field(gt=0)
    refundable_after_paise: int = Field(ge=0)


def risk_input(proposal: RefundProposal, customer: Any, dry_run: Any) -> RiskInput:
    """Risk inputs from the proposal and tool results the graph fetched itself.

    customer is get_customer's data (refunds_last_30_days uses the MCP server's clock);
    dry_run is the dry run's data. Raises ValueError when either is not usable.
    """
    profile = _CustomerProfile.model_validate(customer)
    facts = _DryRunFacts.model_validate(dry_run)
    return RiskInput(
        action=proposal.action,
        amount_paise=proposal.amount_paise,
        refunds_last_30_days=profile.refund_history.refunds_last_30_days,
        plan=profile.plan,
        lifetime_value_paise=profile.lifetime_value_paise,
        previously_refunded_paise=facts.previously_refunded_paise,
        confirmed_duplicate=facts.confirmed_duplicate,
    )


def record_risk_args(
    assessment: RiskAssessment,
    inputs: RiskInput,
    *,
    customer_id: uuid.UUID,
    run_id: uuid.UUID,
    index: int,
) -> dict[str, Any]:
    """refunds_last_30_days lets the MCP server refuse execution if the customer was
    refunded again after scoring."""
    return {
        "customer_id": str(customer_id),
        "run_id": str(run_id),
        "idempotency_key": idempotency_key(run_id, index),
        "risk_score": assessment.score,
        "risk_breakdown": {
            "factors": [f.model_dump(mode="json") for f in assessment.factors],
            "route_reasons": assessment.route_reasons,
        },
        "route": assessment.route,
        "refunds_last_30_days": inputs.refunds_last_30_days,
    }

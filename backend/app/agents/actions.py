"""Actions the resolver may propose, and how the graph turns a proposal into write-tool calls.

The LLM only fills the proposal. customer_id, run_id, the idempotency key and dry_run are set
by the graph; a proposal that tries to set them is invalid (extra="forbid").
"""

import uuid
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from app.agents.replies import refund_reply, reship_reply
from app.models.enums import CustomerPlan
from app.safety.handover import HANDOVER_REASONS
from app.safety.risk import RiskAssessment, RiskInput

# Actions per run the graph will execute. More proposals go to a human.
MAX_ACTIONS_PER_RUN = 1


Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class RefundProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["issue_refund"]
    payment_id: uuid.UUID
    amount_paise: int = Field(gt=0, le=10**12)
    reason: Reason


class ReshipProposal(BaseModel):
    """No amount: the MCP server takes it from the order."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["reship_order"]
    order_id: uuid.UUID
    reason: Reason


PROPOSALS = (RefundProposal, ReshipProposal)
Proposal = Annotated[RefundProposal | ReshipProposal, Field(discriminator="action")]


def handover_reason(data: Any) -> str | None:
    """Why a write tool's refusal must go to a person, or None if it need not."""
    reason = data.get("handover_reason") if isinstance(data, dict) else None
    if reason is None:
        return None
    return reason if reason in HANDOVER_REASONS.values() else "action_failed"


def idempotency_key(run_id: uuid.UUID, index: int) -> str:
    """Same run and same action index = same key, so a retried call never acts twice."""
    return f"{run_id}:{index}"


def write_args(
    proposal: Proposal,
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
        **proposal.model_dump(mode="json", exclude={"action"}),
        "dry_run": dry_run,
    }


class _RefundHistory(BaseModel):
    refunds_last_30_days: int = Field(ge=0)
    reships_last_30_days: int = Field(ge=0)


class _CustomerProfile(BaseModel):
    """The parts of a get_customer result that risk scoring uses."""

    plan: CustomerPlan
    lifetime_value_paise: int = Field(ge=0)
    refund_history: _RefundHistory


class _RefundFacts(BaseModel):
    previously_refunded_paise: int = Field(ge=0)
    confirmed_duplicate: StrictBool


class _ReshipFacts(BaseModel):
    amount_paise: int = Field(gt=0)
    confirmed_lost: StrictBool
    has_other_orders: StrictBool


class _ExecutedRefund(BaseModel):
    """The parts of an executed issue_refund result that the customer reply uses."""

    amount_paise: int = Field(gt=0)
    refundable_after_paise: int = Field(ge=0)


class _ExecutedReship(BaseModel):
    reshipment_id: uuid.UUID


def executed_reply(proposal: Proposal, result: Any) -> str:
    """The customer reply for an executed action. Raises ValueError on an unreadable result."""
    if isinstance(proposal, ReshipProposal):
        _ExecutedReship.model_validate(result)
        return reship_reply()
    refund = _ExecutedRefund.model_validate(result)
    return refund_reply(refund.amount_paise, refund.refundable_after_paise == 0)


def risk_input(
    proposal: Proposal, customer: Any, dry_run: Any, *, wants_money_back: bool
) -> RiskInput:
    """Risk inputs from the proposal and tool results the graph fetched itself.

    customer is get_customer's data (its 30-day counts use the MCP server's clock);
    dry_run is the dry run's data. Raises ValueError when either is not usable.
    wants_money_back comes from the ticket text.
    """
    profile = _CustomerProfile.model_validate(customer)
    if isinstance(proposal, ReshipProposal):
        reship = _ReshipFacts.model_validate(dry_run)
        amount, refunded, owed = reship.amount_paise, 0, reship.confirmed_lost
        has_other_orders = reship.has_other_orders
    else:
        refund = _RefundFacts.model_validate(dry_run)
        amount, refunded = proposal.amount_paise, refund.previously_refunded_paise
        owed, has_other_orders = refund.confirmed_duplicate, False
    history = profile.refund_history
    return RiskInput(
        action=proposal.action,
        amount_paise=amount,
        refunds_and_reships_last_30_days=history.refunds_last_30_days
        + history.reships_last_30_days,
        plan=profile.plan,
        lifetime_value_paise=profile.lifetime_value_paise,
        previously_refunded_paise=refunded,
        auto_rule_met=owed,
        has_other_orders=has_other_orders,
        wants_money_back=wants_money_back,
    )


def record_risk_args(
    assessment: RiskAssessment,
    inputs: RiskInput,
    *,
    customer_id: uuid.UUID,
    run_id: uuid.UUID,
    index: int,
) -> dict[str, Any]:
    """The 30-day count lets the MCP server refuse execution if the customer got another refund
    or reship after scoring."""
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
        "refunds_and_reships_last_30_days": inputs.refunds_and_reships_last_30_days,
    }

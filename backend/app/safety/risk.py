"""Risk score (0-100) and route for a proposed action. Pure code: no LLM, no I/O.

Every input comes from the validated proposal or from tool results the graph fetched itself.
The triage category and anything the LLM says about its confidence are not inputs:
RiskInput has no field for them and rejects unknown fields.
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from app.models.enums import CustomerPlan
from app.safety import risk_config as cfg

Route = Literal["auto", "approval", "blocked"]
RiskAction = Literal["issue_refund", "reship_order"]


class RiskInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: RiskAction
    # The refund, or the value of the order that is sent again.
    amount_paise: int = Field(gt=0)
    # Reships count too: both cost us money.
    refunds_and_reships_last_30_days: int = Field(ge=0)
    plan: CustomerPlan
    lifetime_value_paise: int = Field(ge=0)
    previously_refunded_paise: int = Field(ge=0)
    # The MCP server's own data shows the action is owed: a duplicate charge that still stands,
    # or a shipment the carrier lost. Decides the route, not the score.
    auto_rule_met: StrictBool
    # The ticket asks for money back (refund_request.py): then a reship needs a person.
    wants_money_back: StrictBool
    # The customer has another open or recent order, so a reship may be of the wrong one.
    has_other_orders: StrictBool


class RiskFactor(BaseModel):
    factor: str
    points: int
    detail: str


class RiskAssessment(BaseModel):
    score: int = Field(ge=0, le=100)
    factors: list[RiskFactor]
    route: Route
    route_reasons: list[str]


def _amount_points(amount_paise: int) -> int:
    for upper, points in cfg.AMOUNT_TIERS:
        if amount_paise <= upper:
            return points
    return cfg.AMOUNT_TOP_POINTS


def score_action(risk: RiskInput) -> tuple[int, list[RiskFactor]]:
    """The score, clamped to 0-100, and every factor with the raw points it added."""
    above_ltv = risk.amount_paise > risk.lifetime_value_paise
    partly = risk.previously_refunded_paise > 0
    factors = [
        RiskFactor(factor="action_type", points=cfg.ACTION_POINTS[risk.action], detail=risk.action),
        RiskFactor(
            factor="amount",
            points=_amount_points(risk.amount_paise),
            detail=f"{risk.amount_paise} paise",
        ),
        RiskFactor(
            factor="refunds_and_reships_last_30_days",
            points=min(
                risk.refunds_and_reships_last_30_days * cfg.POINTS_PER_RECENT_REFUND,
                cfg.RECENT_REFUNDS_MAX_POINTS,
            ),
            detail=str(risk.refunds_and_reships_last_30_days),
        ),
        RiskFactor(factor="plan", points=cfg.PLAN_POINTS[risk.plan], detail=risk.plan.value),
        RiskFactor(
            factor="amount_above_lifetime_value",
            points=cfg.ABOVE_LIFETIME_VALUE_POINTS if above_ltv else 0,
            detail=f"lifetime value {risk.lifetime_value_paise} paise",
        ),
        RiskFactor(
            factor="partly_refunded",
            points=cfg.PARTLY_REFUNDED_POINTS if partly else 0,
            detail=f"already refunded {risk.previously_refunded_paise} paise",
        ),
    ]
    score = max(0, min(100, sum(f.points for f in factors)))
    return score, factors


def route_action(
    action: RiskAction,
    score: int,
    amount_paise: int,
    auto_cap_paise: int,
    *,
    auto_rule_met: bool,
    hold_reasons: Sequence[str] = (),
) -> tuple[Route, list[str]]:
    """Blocked above BLOCK_ABOVE; approval from AUTO_BELOW, above the cap, when our data does
    not show that the action is owed or for any hold_reasons; else auto."""
    if score > cfg.BLOCK_ABOVE:
        return "blocked", ["score_above_block_threshold"]
    reasons: list[str] = []
    if score >= cfg.AUTO_BELOW:
        reasons.append("score_needs_approval")
    if amount_paise > auto_cap_paise:
        reasons.append("above_auto_refund_cap")
    if not auto_rule_met:
        reasons.append(cfg.AUTO_RULE_NOT_MET[action])
    reasons += hold_reasons
    return ("approval", reasons) if reasons else ("auto", [])


def _hold_reasons(risk: RiskInput) -> list[str]:
    """What else puts a reship before a person."""
    if risk.action != "reship_order":
        return []
    holds = {
        "customer_asked_for_money_back": risk.wants_money_back,
        "customer_has_other_orders": risk.has_other_orders,
    }
    return [reason for reason, applies in holds.items() if applies]


def assess(risk: RiskInput, *, auto_cap_paise: int) -> RiskAssessment:
    score, factors = score_action(risk)
    route, reasons = route_action(
        risk.action,
        score,
        risk.amount_paise,
        auto_cap_paise,
        auto_rule_met=risk.auto_rule_met,
        hold_reasons=_hold_reasons(risk),
    )
    return RiskAssessment(score=score, factors=factors, route=route, route_reasons=reasons)

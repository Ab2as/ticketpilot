"""Risk scoring and routing: pure code, no LLM, no database."""

from datetime import timedelta
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from app.models.enums import CustomerPlan, PaymentStatus
from app.safety import risk_config
from app.safety.risk import RiskAction, RiskInput, assess, route_action, score_action
from seed.data import ANCHOR, DEMO_CUSTOMERS, build_dataset

CAP = 200_000  # ₹2,000
DATASET = build_dataset()


def _demo_input(key: str) -> RiskInput:
    """A refund of the demo customer's one refundable payment, with their seeded profile."""
    demo = next(d for d in DEMO_CUSTOMERS if d.key == key)
    customer = next(c for c in DATASET.customers if c["id"] == demo.id)
    order_ids = {o["id"] for o in DATASET.orders if o["customer_id"] == demo.id}
    payments = [p for p in DATASET.payments if p["order_id"] in order_ids]
    window_start = ANCHOR - timedelta(days=30)
    recent = sum(1 for p in payments if p["refunded_at"] and p["refunded_at"] >= window_start)
    payment = next(p for p in payments if p["status"] == PaymentStatus.SUCCEEDED.value)
    return RiskInput(
        action="issue_refund",
        amount_paise=payment["amount_paise"],
        refunds_and_reships_last_30_days=recent,
        plan=CustomerPlan(customer["plan"]),
        lifetime_value_paise=customer["lifetime_value_paise"],
        previously_refunded_paise=payment["refunded_amount_paise"],
        auto_rule_met=sum(
            (p["order_id"], p["amount_paise"], p["status"])
            == (payment["order_id"], payment["amount_paise"], PaymentStatus.SUCCEEDED.value)
            for p in payments
        )
        > 1,
        wants_money_back=False,
        has_other_orders=False,
    )


def _input(**overrides: Any) -> RiskInput:
    fields: dict[str, Any] = {
        "action": "issue_refund",
        "amount_paise": 50_000,
        "refunds_and_reships_last_30_days": 0,
        "plan": CustomerPlan.PRO,
        "lifetime_value_paise": 1_000_000,
        "previously_refunded_paise": 0,
        "auto_rule_met": True,
        "wants_money_back": False,
        "has_other_orders": False,
    }
    return RiskInput(**(fields | overrides))


@pytest.mark.parametrize(
    ("key", "score", "route"),
    [
        ("duplicate_charge", 20, "auto"),  # demo1: ₹1,799, basic, no recent refunds
        ("many_refunds", 80, "blocked"),  # demo5: five refunds in the last 30 days
        ("high_value_refund", 45, "approval"),  # demo8: ₹3,69,998, also over the cap
    ],
)
def test_demo_customers(key: str, score: int, route: str) -> None:
    result = assess(_demo_input(key), auto_cap_paise=CAP)

    assert (result.score, result.route) == (score, route)


def test_breakdown_points_add_up_to_the_score() -> None:
    result = assess(_demo_input("many_refunds"), auto_cap_paise=CAP)

    assert sum(f.points for f in result.factors) == result.score
    assert {f.factor: f.points for f in result.factors} == {
        "action_type": 10,
        "amount": 15,
        "refunds_and_reships_last_30_days": 50,
        "plan": 5,
        "amount_above_lifetime_value": 0,
        "partly_refunded": 0,
    }


def test_score_is_clamped_to_100() -> None:
    risky = _input(
        amount_paise=50_000_000,
        refunds_and_reships_last_30_days=9,
        plan=CustomerPlan.FREE,
        lifetime_value_paise=0,
        previously_refunded_paise=1,
    )

    score, factors = score_action(risky)

    assert score == 100
    assert sum(f.points for f in factors) > 100  # the breakdown keeps the raw points


def test_partly_refunded_payment_adds_points() -> None:
    plain, _ = score_action(_input())
    partly, _ = score_action(_input(previously_refunded_paise=1))

    assert partly - plain == risk_config.PARTLY_REFUNDED_POINTS


def test_recent_refunds_points_are_capped() -> None:
    five, _ = score_action(_input(refunds_and_reships_last_30_days=5))
    many, _ = score_action(_input(refunds_and_reships_last_30_days=40))

    assert five == many


@pytest.mark.parametrize(
    ("amount", "points"),
    [(100_000, 0), (100_001, 5), (200_000, 5), (200_001, 15), (10_000_000, 25), (10_000_001, 35)],
)
def test_amount_tiers(amount: int, points: int) -> None:
    _, factors = score_action(_input(amount_paise=amount, lifetime_value_paise=10**9))

    assert next(f.points for f in factors if f.factor == "amount") == points


@pytest.mark.parametrize(
    ("score", "route"),
    [
        (0, "auto"),
        (29, "auto"),
        (30, "approval"),
        (70, "approval"),
        (71, "blocked"),
        (100, "blocked"),
    ],
)
def test_route_boundaries(score: int, route: str) -> None:
    assert route_action("issue_refund", score, 1_000, CAP, auto_rule_met=True)[0] == route


@pytest.mark.parametrize(
    ("score", "amount", "route"),
    [
        (10, CAP, "auto"),
        (10, CAP + 1, "approval"),
        (50, CAP + 1, "approval"),
        (71, CAP + 1, "blocked"),
    ],
)
def test_auto_refund_cap_never_runs_automatically(score: int, amount: int, route: str) -> None:
    result_route, reasons = route_action("issue_refund", score, amount, CAP, auto_rule_met=True)

    assert result_route == route
    if amount > CAP and route == "approval":
        assert "above_auto_refund_cap" in reasons


@pytest.mark.parametrize(("score", "route"), [(0, "approval"), (50, "approval"), (71, "blocked")])
def test_only_a_confirmed_duplicate_runs_automatically(score: int, route: str) -> None:
    result_route, reasons = route_action("issue_refund", score, 1_000, CAP, auto_rule_met=False)

    assert result_route == route
    if route == "approval":
        assert "not_a_confirmed_duplicate" in reasons


def test_being_a_duplicate_does_not_change_the_score() -> None:
    yes = assess(_input(auto_rule_met=True), auto_cap_paise=CAP)
    no = assess(_input(auto_rule_met=False), auto_cap_paise=CAP)

    assert (yes.score, yes.factors) == (no.score, no.factors)
    assert (yes.route, no.route) == ("auto", "approval")


def test_duplicate_check_has_no_default() -> None:
    fields = _input().model_dump(exclude={"auto_rule_met"})
    with pytest.raises(ValidationError):
        RiskInput(**fields)


def test_input_has_no_room_for_triage_category_or_llm_confidence() -> None:
    for extra in ({"category": "billing_issue"}, {"confidence": 0.99}):
        with pytest.raises(ValidationError):
            _input(**extra)


def test_assessment_is_deterministic() -> None:
    first = assess(_demo_input("duplicate_charge"), auto_cap_paise=CAP)
    second = assess(_demo_input("duplicate_charge"), auto_cap_paise=CAP)

    assert first == second


def _reship(**overrides: Any) -> RiskInput:
    return _input(action="reship_order", **overrides)


@pytest.mark.parametrize(
    ("amount", "lost", "route", "reasons"),
    [
        (CAP, True, "auto", []),
        (CAP + 1, True, "approval", ["above_auto_refund_cap"]),
        (CAP, False, "approval", ["not_confirmed_lost"]),
    ],
)
def test_a_reship_is_automatic_only_when_lost_and_within_the_cap(
    amount: int, lost: bool, route: str, reasons: list[str]
) -> None:
    result = assess(_reship(amount_paise=amount, auto_rule_met=lost), auto_cap_paise=CAP)

    assert (result.route, result.route_reasons) == (route, reasons)


def test_earlier_refunds_and_reships_raise_a_reships_score_to_approval() -> None:
    clean = assess(_reship(), auto_cap_paise=CAP)
    repeat = assess(_reship(refunds_and_reships_last_30_days=2), auto_cap_paise=CAP)

    assert (clean.score, clean.route) == (10, "auto")
    assert (repeat.score, repeat.route) == (30, "approval")


@pytest.mark.parametrize("action", get_args(RiskAction))
def test_every_action_has_points_and_a_reason_for_a_person(action: str) -> None:
    assert action in risk_config.ACTION_POINTS and action in risk_config.AUTO_RULE_NOT_MET


def test_wanting_money_back_holds_a_reship_but_not_a_refund() -> None:
    reship = assess(_reship(wants_money_back=True), auto_cap_paise=CAP)
    refund = assess(_input(wants_money_back=True), auto_cap_paise=CAP)

    assert (reship.route, reship.route_reasons) == ("approval", ["customer_asked_for_money_back"])
    assert reship.score == assess(_reship(), auto_cap_paise=CAP).score
    assert (refund.route, refund.route_reasons) == ("auto", [])


def test_wanting_money_back_never_lowers_a_blocked_route() -> None:
    risky = _reship(
        wants_money_back=True,
        amount_paise=50_000_000,
        refunds_and_reships_last_30_days=9,
        lifetime_value_paise=0,
    )

    assert assess(risky, auto_cap_paise=CAP).route == "blocked"


def test_another_order_holds_a_reship_but_not_a_refund() -> None:
    reship = assess(_reship(has_other_orders=True), auto_cap_paise=CAP)
    refund = assess(_input(has_other_orders=True), auto_cap_paise=CAP)

    assert (reship.route, reship.route_reasons) == ("approval", ["customer_has_other_orders"])
    assert (refund.route, refund.route_reasons) == ("auto", [])


def test_every_reason_for_a_person_is_listed() -> None:
    risky = _reship(
        amount_paise=CAP + 1,
        refunds_and_reships_last_30_days=3,
        auto_rule_met=False,
        wants_money_back=True,
        has_other_orders=True,
    )

    assert assess(risky, auto_cap_paise=CAP).route_reasons == [
        "score_needs_approval",
        "above_auto_refund_cap",
        "not_confirmed_lost",
        "customer_asked_for_money_back",
        "customer_has_other_orders",
    ]

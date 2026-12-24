"""Risk weights and routing thresholds: the one place to tune them. Money is in paise.

Code constants, not environment variables: changing a weight changes behaviour, so it goes
through review and the tests in tests/safety/test_risk.py. The ₹2,000 auto-refund cap is a
hard limit and lives in Settings (AGENT_AUTO_REFUND_CAP_PAISE).
"""

from app.models.enums import CustomerPlan

ACTION_POINTS: dict[str, int] = {"issue_refund": 10, "reship_order": 10}

# Why an action whose automatic rule is not met needs a person, as shown to the reviewer.
AUTO_RULE_NOT_MET: dict[str, str] = {
    "issue_refund": "not_a_confirmed_duplicate",
    "reship_order": "not_confirmed_lost",
}

# (upper bound in paise, points) in ascending order; above the last bound: AMOUNT_TOP_POINTS.
AMOUNT_TIERS: tuple[tuple[int, int], ...] = (
    (100_000, 0),  # up to ₹1,000
    (200_000, 5),  # up to ₹2,000
    (1_000_000, 15),  # up to ₹10,000
    (10_000_000, 25),  # up to ₹1,00,000
)
AMOUNT_TOP_POINTS = 35

# Per refund or reship in the last 30 days.
POINTS_PER_RECENT_REFUND = 10
RECENT_REFUNDS_MAX_POINTS = 50

PLAN_POINTS: dict[CustomerPlan, int] = {
    CustomerPlan.FREE: 10,
    CustomerPlan.BASIC: 5,
    CustomerPlan.PRO: 0,
}

# The refund is larger than everything the customer has paid us.
ABOVE_LIFETIME_VALUE_POINTS = 15
# The payment was already partly refunded once.
PARTLY_REFUNDED_POINTS = 15

# Below AUTO_BELOW runs automatically; AUTO_BELOW..BLOCK_ABOVE needs approval; above is blocked.
AUTO_BELOW = 30
BLOCK_ABOVE = 70

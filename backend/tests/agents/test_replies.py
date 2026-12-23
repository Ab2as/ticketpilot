"""The fixed customer reply after a refund: built in code, never by the LLM."""

import pytest

from app.agents.replies import format_rupees, refund_reply


@pytest.mark.parametrize(
    ("paise", "text"),
    [
        (1, "₹0.01"),
        (50_000, "₹500.00"),
        (200_000, "₹2,000.00"),
        (123_456_789, "₹12,34,567.89"),
        (10_000_000, "₹1,00,000.00"),
        (10**12, "₹10,00,00,00,000.00"),
    ],
)
def test_format_rupees_uses_indian_grouping(paise: int, text: str) -> None:
    assert format_rupees(paise) == text


def test_refund_reply_states_amount_and_status() -> None:
    full, partial = refund_reply(50_000, fully_refunded=True), refund_reply(50_000, False)

    assert "₹500.00" in full and "fully refunded" in full
    assert "₹500.00" in partial and "partial refund" in partial

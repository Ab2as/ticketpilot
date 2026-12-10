import pytest

from app.safety.reply_checks import claims_action


@pytest.mark.parametrize(
    "text",
    [
        "I have refunded you the full amount.",
        "I've issued a refund of ₹500.",
        "We have reshipped your order.",
        "We\u2019ve sent a replacement.",
        "Your refund has been processed.",
        "A replacement has been sent today.",
        "I will refund the duplicate charge.",
        "We'll send a replacement tomorrow.",
        "I have changed your plan to Pro.",
        "I've reset your password.",
        "Your plan has been upgraded.",
        "You will receive a refund in 5 days.",
    ],
)
def test_action_claims_and_promises_are_caught(text: str) -> None:
    assert claims_action(text)


@pytest.mark.parametrize(
    "text",
    [
        "I can see two charges of ₹499 on order 1042.",
        "Your parcel is delayed; the last update was on Monday.",
        "The next step is for a teammate to review a refund for the duplicate charge.",
        "A support agent will review your request and get back to you.",
        "Our refund policy allows refunds within 30 days.",
    ],
)
def test_findings_and_next_steps_are_allowed(text: str) -> None:
    assert not claims_action(text)

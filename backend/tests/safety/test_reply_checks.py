import pytest

from app.safety.reply_checks import claims_action, claims_refunded, denies_eligibility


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


@pytest.mark.parametrize(
    "text",
    [
        "You are not eligible for a refund.",
        "Unfortunately you aren\u2019t eligible for a replacement.",
        "Your order isn't eligible to be sent again.",
        "This order is no longer eligible for a refund.",
        "You are ineligible for a replacement.",
        "Your order does not qualify for a refund.",
        "You don't qualify for a replacement.",
        "You are not entitled to a refund.",
        "This order was already refunded, so it can't be sent again.",
        "Your order cannot be reshipped.",
        "We are unable to send a replacement for this order.",
        "We can't refund this order.",
        "You aren't currently eligible for a refund.",
        "We won't be able to refund this order.",
        "Unfortunately, it is not eligible for a refund.",
        "The payment isn't eligible for a refund.",
        "A refund is not possible for this order.",
        "We do not offer refunds for this order.",
        "Since it was refunded in full, we cannot issue another refund.",
        "We can\u2019t offer a second replacement.",
        "According to our policies, we cannot process this refund request.",
        "We are unable to approve your refund.",
    ],
)
def test_telling_the_customer_they_are_not_eligible_is_caught(text: str) -> None:
    assert denies_eligibility(text)


@pytest.mark.parametrize(
    "text",
    [
        "A teammate will review whether a replacement can be sent.",
        "Your parcel is delayed; the last update was on Monday.",
        "I can see one charge of \u20b9499 on this order.",
        "Opened items are not eligible for return under our policy.",
        "I could not find a second charge on your order.",
        "I cannot see a tracking update for your order yet.",
        "I cannot process a refund myself, but a teammate will review your request.",
        "Under this policy, opened items are not eligible for return.",
        "We cannot refund opened items.",
        "We can't see a refund on your order.",
        "We do not have a refund recorded for this order.",
        "We cannot issue another refund until a teammate has reviewed this.",
        "We can't process a second refund here; a teammate will review it.",
    ],
)
def test_facts_and_general_policy_are_not_a_denial(text: str) -> None:
    assert not denies_eligibility(text)


@pytest.mark.parametrize(
    "text",
    [
        "I checked your order, and it has already been fully refunded.",
        "All of them were returned and fully refunded.",
        "Your delivered order was already processed for a full refund.",
        "It was already refunded.",
        "The payment is fully refunded.",
        "You already received a refund for this order.",
        "A refund for this order was already issued.",
        "Your order was refunded on 3 October.",
        "This one has not shipped, but your other order was fully refunded.",
        "The order was not lost and was fully refunded.",
        "Your orders were all refunded.",
        "Both payments are fully refunded.",
        "A full refund was issued on 3 October.",
        "You received a full refund for this order.",
        "The refund has already been issued.",
        "There is no further action needed as your payment was already refunded.",
        "Your payment is refunded.",
        "Your order shows as refunded.",
        "The refund was successfully processed.",
        "It was successfully refunded.",
        "I checked whether you were charged twice and both payments were already refunded.",
        "Your refund of \u20b91,359.00 was processed.",
    ],
)
def test_saying_that_the_customer_was_refunded_is_caught(text: str) -> None:
    assert claims_refunded(text)


@pytest.mark.parametrize(
    "text",
    [
        "A teammate will review a refund for your order.",
        "Your order has not been refunded.",
        "The payment hasn\u2019t been fully refunded yet.",
        "The payment was not yet refunded.",
        "None of your payments were refunded.",
        "No refund was issued for this order.",
        "A refund has not been issued yet.",
        "The refund hasn\u2019t been processed.",
        "A teammate will review a refund because your parcel was already sent back.",
        "I found no record that a refund was issued.",
        "A partial refund was issued on 3 October.",
        "Your order has never been refunded.",
        "If the payment was refunded, it takes 5 days to arrive.",
        "I could not see whether it was refunded.",
        "You already asked for a refund, and a teammate will review it.",
        "Your refund request is already with a teammate.",
        "We received your refund request.",
        "A teammate will review a refund for the payment that was made on 3 October.",
        "Your payment was already partially refunded.",
        "Opened items are refunded after inspection.",
        "Shipping fees are only refunded if the item was faulty.",
        "Unused items can be returned within 30 days of delivery for a full refund.",
        "I can see one charge of \u20b9499 on this order.",
    ],
)
def test_other_mentions_of_refunds_are_not_such_a_claim(text: str) -> None:
    assert not claims_refunded(text)

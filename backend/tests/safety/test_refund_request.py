"""Whether a ticket asks for money back. A false alarm only costs an approval."""

import pytest

from app.safety.refund_request import asks_for_money_back, needs_refund_decision


@pytest.mark.parametrize(
    "text",
    [
        "I want a refund.",
        "Please REFUND me",
        "when will it be refunded?",
        "I want my money back",
        "give me back my money",
        "Please return my money",
        "return the full amount to my account",
        "Kindly reimburse me",
        "Paise wapas karo",
        "mera paisa wapis chahiye",
        "mujhe paise vapas chahiye",
        "paise jaldi se wapas kar do",
        "wapas kar do mere paise",
        "paisa return karo",
        "mere paise lauta do",
        "rupaye wapas do",
        "refund chahiye bhai",
        "Rs. 1799 wapas karo",
        "Give me my Rs. 500 back",
        "I want my 1799 back",
        "\u20b91,799 back please",
        "return my 1799",
        "INR 500 return karo",
        "paise ki wapsi chahiye",
        "money-back please",
        "just pay me back",
        "500rs wapas karo",
        "500/- wapas karo",
        "return my rs500",
        "Just give me my money.",
        "I want my money",
        "mere paise de do",
        "paise dedo bhai",
        "mujhe paise chahiye",
        "पैसे वापस करो",
        "मुझे रिफंड चाहिए",
        "I will file a chargeback",
        "I do not want a refund, send it again",  # negation is not read: a person looks
    ],
)
def test_asking_for_money_back(text: str) -> None:
    assert asks_for_money_back("Parcel lost", text)
    assert asks_for_money_back(text, "Parcel lost")


@pytest.mark.parametrize(
    "text",
    [
        "The courier says my parcel is lost. Please send me a replacement.",
        "Please send it back out to me.",
        "I paid 500 rupees. Where is my order?",
        "Mera parcel kho gaya hai, dobara bhej do",
        "Order wapas bhej do please",
        "Maine paise de diye hain, parcel kahan hai?",
        "The parcel was returned to the sender.",
        "The parcel was returned on 12 November",
        "Order 1234 was returned to the warehouse",
        "मेरा पार्सल खो गया, दोबारा भेज दो",
    ],
)
def test_other_delivery_tickets_do_not_match(text: str) -> None:
    assert not asks_for_money_back("Parcel lost", text)


def test_the_subject_and_body_are_read_separately() -> None:
    assert not asks_for_money_back("Paid the money", "Back again: where is my parcel?")


@pytest.mark.parametrize(
    ("subject", "body"),
    [
        ("Another refund", "I would like another refund, this time for my delivered order."),
        ("Refund policy", "I want my money back."),
        ("Question", "Your refund policy says 30 days, so please refund my order."),
        ("Order", "Paise wapas karo"),
        ("Order", "Under your refund policy I am owed the full amount for this order."),
        ("Order", "As per refund rules, please pay it to my card."),
        ("Order", "What is your refund policy, I want my money back"),
        ("Order", "What happened to my refund? Your refund policy says 5 days."),
        ("Order", "How do I get a refund?"),
        ("Order", "What I want is my money back under your refund policy"),
        ("Order", "I don't want a refund as store credit, I want it on my card"),
        ("Order", "I don't want a refund policy, I want my refund."),
    ],
)
def test_a_request_for_money_needs_a_decision(subject: str, body: str) -> None:
    assert needs_refund_decision(subject, body)


@pytest.mark.parametrize(
    ("subject", "body"),
    [
        ("Refund policy", "What is your refund policy?"),
        ("Question", "Where can I read the refund rules and the return policy?"),
        ("Question", "How long do refunds take?"),
        ("Question", "What is your policy on refunds?"),
        ("Question", "What is your refund/return policy?"),
        ("Parcel", "I do not want a refund, just tell me where my parcel is"),
        ("Parcel", "Where is my parcel?"),
    ],
)
def test_a_general_question_or_a_no_does_not(subject: str, body: str) -> None:
    assert not needs_refund_decision(subject, body)

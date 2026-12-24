"""Customer replies written in code. After an action the LLM never writes the reply: these
templates state only what really happened, from the action's stored result."""

NEEDS_HUMAN_REPLY = (
    "Thanks for reaching out. A member of our support team will look into this and get "
    "back to you soon."
)
AWAITING_APPROVAL_REPLY = (
    "Thanks for reaching out. A member of our support team is reviewing your request and "
    "will get back to you soon."
)


def format_rupees(paise: int) -> str:
    """Whole paise as rupees with Indian digit grouping: 12345678 -> ₹1,23,456.78."""
    rupees, rest = divmod(paise, 100)
    head, tail = str(rupees)[:-3], str(rupees)[-3:]
    groups = [tail]
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return f"₹{','.join(groups)}.{rest:02d}"


def refund_reply(amount_paise: int, fully_refunded: bool) -> str:
    status = (
        "The payment is now fully refunded."
        if fully_refunded
        else "This is a partial refund of the payment."
    )
    return (
        f"Thanks for reaching out. We have refunded {format_rupees(amount_paise)} on your "
        f"payment. {status} If anything looks wrong, reply to this message and a member of "
        "our support team will help."
    )


def reship_reply() -> str:
    """No delivery date and no carrier status: the parcel has not left yet."""
    return (
        "Thanks for reaching out. We are sorry your order did not reach you. We have set up a "
        "replacement shipment with the same items, at no cost to you. If anything looks wrong, "
        "reply to this message and a member of our support team will help."
    )

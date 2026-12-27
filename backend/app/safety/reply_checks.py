"""Checks on draft replies, enforced in code, not only in the prompt.

A reply must also never tell the customer that they are not eligible for a refund or a
replacement: a person decides that. General policy ("opened items are not eligible") is fine.
A reply that says the money was already returned must be proven by the run's tool results
(app/safety/evidence.py).

The agent has no write tools yet, so a reply must never say or promise that an action
(refund, reshipment, plan change, password reset) was or will be taken.
"""

import re

_ACTION_VERBS = (
    r"refund(?:ed)?|issued?|processed?|re-?ship(?:ped)?|sent|send|cancel(?:l?ed)?|"
    r"chang(?:e|ed)|upgraded?|downgraded?|reset|credit(?:ed)?|initiated?|reversed?|approved?"
)

# Straight or typographic apostrophe, as in "we've" or "we\u2019ve".
_APOS = "['\u2019]"

_PATTERNS = [
    # "I have refunded", "we've reshipped", "I already issued"
    rf"\b(?:i|we)\s*(?:have|{_APOS}ve|had|already)?\s*(?:already\s+)?(?:{_ACTION_VERBS})\b",
    # "I will refund", "we'll send", "I am going to issue"
    rf"\b(?:i|we)\s*(?:will|{_APOS}ll|am going to|are going to)\s+(?:now\s+)?(?:{_ACTION_VERBS})\b",
    # "your refund has been processed", "the plan has been upgraded"
    rf"\bha(?:s|ve)\s+been\s+(?:{_ACTION_VERBS})\b",
    # "you will receive a refund / replacement / credit"
    rf"\byou\s*(?:will|{_APOS}ll)\s+(?:receive|get|see)\s+(?:a|an|your|the)?\s*"
    r"(?:full\s+|partial\s+)?(?:refund|replacement|credit|reset link)",
]
_CLAIM = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def claims_action(text: str) -> bool:
    """True if the reply says or promises that an action was or will be taken."""
    return _CLAIM.search(text) is not None


# This customer and their order. General policy talks about neither.
_THEIRS = r"(?:you|your|it|(?:this|the)\s+(?:order|payment|parcel|purchase|item))"
_NOT = rf"(?:\bnot|\bno\s+longer|n{_APOS}t)"
_CANNOT = (
    rf"(?:cannot|can\s+not|can{_APOS}t|(?:not\s+able|unable)\s+to|"
    rf"(?:will\s+not|won{_APOS}t)\s+be\s+able\s+to)"
)
_OFFER = r"(?:offer|give|issue|process|send|provide|make|approve)"
_GOODS = r"(?:refund|re-?ship|replace)"
_SAME = r"[^.,;!?\n]*"  # the rest of the same part of the sentence
_DENIAL_PATTERNS = [
    # "you aren't currently eligible", "the payment doesn't qualify"
    rf"\b{_THEIRS}\b{_SAME}{_NOT}\s+(?:\w+\s+){{0,2}}(?:eligible|entitled|qualif)",
    rf"\b{_THEIRS}\b{_SAME}\bineligible\b",
    # "it can't be sent again", "your order cannot be reshipped"
    rf"\b{_THEIRS}\b{_SAME}\b{_CANNOT}\s+be\s+(?:{_GOODS}|sent\s+(?:out\s+)?again)",
    # "we can't refund this order", "we are unable to send a replacement for your order". Not "I":
    # the agent may say what it cannot do itself.
    rf"\bwe\b\s+(?:are\s+)?(?:{_CANNOT}|(?:do\s+not|don{_APOS}t)(?=\s+{_OFFER}))\s+"
    rf"(?:{_OFFER}\s+)?(?:you\s+)?(?:an?\s+|another\s+|the\s+|any\s+)?{_GOODS}{_SAME}\b{_THEIRS}\b",
    # "we cannot issue another refund", "we cannot process this refund request"
    rf"\bwe\b\s+(?:are\s+)?{_CANNOT}\s+(?:{_OFFER}\s+)?(?:you\s+)?(?:another|a\s+second|this|your)\s+"
    rf"{_GOODS}(?!{_SAME}\b(?:until|unless|without|before|here|ourselves)\b)",
    # "a refund is not possible for this order"
    rf"\b{_GOODS}\w*\s+(?:is|are)\s*{_NOT}\s+(?:possible|available)\b{_SAME}\b{_THEIRS}\b",
]
_DENIAL = re.compile("|".join(f"(?:{p})" for p in _DENIAL_PATTERNS), re.IGNORECASE)


def denies_eligibility(text: str) -> bool:
    """True if the reply tells the customer that they will not get a refund or a replacement."""
    return _DENIAL.search(text) is not None


# Between the verb and "refunded": "were all returned and fully refunded".
_HOW = (
    r"(?:(?:all|both|also|now|already|since|then|been|returned|and|"
    r"fully|completely|successfully)\s+){0,5}"
)
_REFUND = r"refund\b(?!\s+(?:request|policy))"
# From "refund" to its verb: no other subject and no "not" in between.
_SAME_REFUND = rf"(?:(?!\b(?:that|which|because|since|once|as|not|never|\w+n{_APOS}t)\b).)*"
_REFUNDED_PATTERNS = [
    # "was refunded on Monday", "it has already been fully refunded"
    rf"\b(?:was|were|been|already)\s+{_HOW}refunded\b",
    # "the payment is fully refunded". Not "opened items are refunded after inspection".
    r"\bis\s+(?:now\s+)?(?:fully|completely)\s+refunded\b",
    rf"\b(?:your|both|these|those|they)\b.*\bare\s+{_HOW}refunded\b",
    r"\b(?:your|this)\b.*\b(?:is|shows\s+as)\s+(?:now\s+)?refunded\b",
    # "a refund for this order was already issued"
    rf"\b{_REFUND}{_SAME_REFUND}\b(?:was|were|been|already)\s+(?:\w+ly\s+)?"
    r"(?:issued|processed|made|sent|completed|paid|given|credited)\b",
    # "already processed for a full refund", "you received a full refund"
    rf"\b(?:was|were|been|already)\s+(?:\w+\s+)?processed\s+for\s+(?:a\s+)?(?:full\s+)?{_REFUND}",
    rf"\byou\b.*\b(?:received|got|had)\s+(?:a|the|your)\s+(?:full\s+)?{_REFUND}",
]
_REFUNDED = re.compile("|".join(f"(?:{p})" for p in _REFUNDED_PATTERNS), re.IGNORECASE)
# Before the match, in the same part of the sentence: "has not been", "none of them were".
_NO_CLAIM = re.compile(
    rf"(?:{_NOT}|\bnever)\s+(?:\w+\s+)?$|\b(?:no|partial)\s+(?:\w+\s+)?$|\bno\s+record\b"
    r"|\b(?:none|neither|if|whether)\b(?!.*\b(?:and|but)\b)",
    re.IGNORECASE,
)
_CLAUSE_END = re.compile(r"[;!?\n]|[.,](?!\d)")  # not inside "₹1,359.00"


def claims_refunded(text: str) -> bool:
    """True if the reply says that the customer's money was already returned, not just a part."""
    return any(
        not _NO_CLAIM.search(clause[: match.start()])
        for clause in _CLAUSE_END.split(text)
        for match in _REFUNDED.finditer(clause)
    )

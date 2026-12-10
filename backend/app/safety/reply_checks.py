"""Checks on draft replies, enforced in code, not only in the prompt.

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

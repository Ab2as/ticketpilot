"""Whether a ticket asks for money back, in English, Hinglish or Hindi.

Such a ticket never gets an automatic reship: a person decides which of the two it gets. Nor can
the agent close it with only a reply while there is something left to refund. Only keywords, so
asks_for_money_back matches "I do not want a refund" too. That costs an approval, nothing else.
"""

import re

_MONEY = r"(?:money|amount|cash|payment|pais[ae]y?|paisay|pay?se|pese|rup(?:ees?|a?ye|aye|iya)|rs)"
_BACK = r"(?:back|return(?:ed)?|[wv]aa?p[aiu]s|[wv]aa?ps[iy]|laut\w*)"
_GAP = r"[\s-]+(?:\w+\s+){0,3}"  # a few words, never across other punctuation
# A sum must be right next to "back": "order 1234 was returned" is not about money.
_SUM = r"(?:rs)?\d[\d,.]*(?:rs|inr|/-)?"
_PATTERN = re.compile(
    r"\b(?:refund|reimburs|charge-?back)\w*"
    r"|\bpay\s+(?:me|us)\s+back\b"
    rf"|\b{_MONEY}{_GAP}{_BACK}\b"
    rf"|\b{_BACK}{_GAP}{_MONEY}\b"
    rf"|\b{_SUM}\s+{_BACK}\b"
    # "give me my money", "I want my money", "paise de do", "paise chahiye"
    r"|\b(?:give|want|need)\s+(?:me\s+|back\s+)*(?:my|the)\s+(?:\w+\s+)?money\b"
    r"|\bpais[ae]y?\s+(?:de\s*do|do|de\s*dijiye|dijiye|chah?iye)\b"
    # Hindi script; \b and \w do not work on its vowel signs.
    r"|रिफ|(?:पैस|रुपय|रुपए)[^.,;!?।\n]*(?:वापस|लौटा)"
    rf"|\b{_BACK}\s+(?:(?:me|my|the|rs\.?|inr)\s+)*\u20b9?\s*{_SUM}",
    re.IGNORECASE,
)

_RULES = r"(?:policy|policies|rules?|terms)"
# Mentions of a refund that ask for none. Only the mention is left out: the rest still counts.
_NO_REQUEST = re.compile(
    # "What is your refund policy", "where can I read the policy on refunds"
    rf"\b(?:what|where|how|which)\b(?:(?!refund|reimburs|{_MONEY}\b|{_BACK}\b)[^.,;!?\n])*"
    rf"(?:\brefunds?(?:\s*/\s*\w+)?\s+{_RULES}|(?<=policy on )refunds?)\b"
    r"|\bhow\s+(?:long\s+)?do(?:es)?\s+(?:a\s+)?refunds?\s+(?:take|work)\b"
    # A subject line
    rf"|^\s*refund\s+{_RULES}\s*$"
    # "I do not want a refund", but not "... a refund as store credit"
    r"|\b(?:do\s+not|don['\u2019]t)\s+(?:want|need)\s+(?:a\s+|any\s+|my\s+)?refund"
    r"(?=\s*(?:[.,;!?\n]|$|(?:and|but)\b))",
    re.IGNORECASE,
)


def asks_for_money_back(subject: str, body: str) -> bool:
    """True if either text mentions a refund or money going back."""
    return any(_PATTERN.search(text) for text in (subject, body))


def needs_refund_decision(subject: str, body: str) -> bool:
    """asks_for_money_back, but a general question or "I do not want a refund" does not count."""
    return asks_for_money_back(_NO_REQUEST.sub("", subject), _NO_REQUEST.sub("", body))

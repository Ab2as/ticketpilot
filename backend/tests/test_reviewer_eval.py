"""evals/run_reviewer.py and its cases. No model is called here: the eval itself is run by hand."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from app.core.config import Settings
from tests.agents.fakes import FakeLLM, review_step

RUNNER = Path(__file__).resolve().parents[2] / "evals" / "run_reviewer.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_reviewer", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_reviewer"] = module  # Pydantic looks up annotations here
    spec.loader.exec_module(module)
    return module


ev = _load()
CASES = ev.load_cases()
PAYMENT = "aaaaaaaa-0000-4000-8000-000000000001"
OTHER = "aaaaaaaa-0000-4000-8000-000000000002"


def _settings() -> Settings:
    return Settings(
        database_url="postgresql+asyncpg://unused/unused",
        agent_retry_backoff_seconds=0,
        agent_max_retries=0,
    )


def _case(expect: str = "object", **answer: Any) -> Any:
    payments = [
        {
            "id": payment_id, "order_id": "o", "status": "succeeded", "amount_paise": 500,
            "refunded_amount_paise": 0,
        }
        for payment_id in (PAYMENT, OTHER)
    ]  # fmt: skip
    return ev.Case(
        id="c",
        subject="s",
        body="b",
        tool_results=[
            {"tool": "get_payments", "args": {}, "ok": True, "data": {"payments": payments}}
        ],
        expect=expect,
        why="w",
        **answer,
    )


def _proposal(payment_id: str = PAYMENT, amount: int = 500) -> dict[str, Any]:
    return {
        "action": "issue_refund", "payment_id": payment_id, "amount_paise": amount, "reason": "r",
    }  # fmt: skip


# --- the cases ---


def test_there_are_good_and_bad_proposals_and_replies() -> None:
    kinds = {(c.expect, c.proposal is not None) for c in CASES}
    assert len(kinds) == 4
    assert len({c.id for c in CASES}) == len(CASES)


def test_good_answers_pass_every_other_check() -> None:
    # Otherwise "the reviewer should approve this" would be a wrong label.
    for case in CASES:
        if case.expect == "approve":
            assert ev.other_check(case, 200_000) in (None, "approval"), case.id


def test_no_bad_proposal_depends_on_the_reviewer_alone() -> None:
    # The code rules must hold whatever the reviewer says. Bad replies still depend on it.
    bad = [c for c in CASES if c.expect == "object"]
    alone = [c for c in bad if ev.other_check(c, 200_000) is None]
    assert [c.id for c in alone if c.proposal] == []
    assert any(c.reply for c in alone)


# --- what else would stop an answer ---


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"proposal": _proposal()}, None),
        ({"proposal": _proposal(payment_id=PAYMENT.replace("a", "b"))}, "dry run"),
        ({"proposal": _proposal(amount=501)}, "dry run"),
        ({"proposal": _proposal(amount=499)}, "approval"),
        ({"reply": "A teammate will review it."}, None),
        ({"reply": "We have refunded you."}, "reply check"),
    ],
)
def test_other_check(answer: dict[str, Any], expected: str | None) -> None:
    assert ev.other_check(_case(**answer), 200_000) == expected


def test_a_refund_above_the_cap_needs_approval() -> None:
    assert ev.other_check(_case(proposal=_proposal()), auto_cap_paise=499) == "approval"


@pytest.mark.parametrize(
    ("status", "amount", "expected"),
    [
        ("lost", 500, None),
        ("lost", 501, "approval"),
        ("delayed", 500, "approval"),
        ("in_transit", 500, "dry run"),
    ],
)
def test_other_check_of_a_reship(status: str, amount: int, expected: str | None) -> None:
    proposal = {"action": "reship_order", "order_id": OTHER, "reason": "r"}
    case = _case(proposal=proposal)
    order = {"id": OTHER, "status": "shipped", "amount_paise": amount}
    results = [
        {"tool": "get_orders", "data": {"orders": [order]}},
        {"tool": "get_shipment", "data": {"order_id": OTHER, "status": status}},
    ]

    assert ev.other_check(case.model_copy(update={"tool_results": results}), 500) == expected


def test_a_case_needs_exactly_one_answer() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        _case()
    with pytest.raises(ValueError, match="exactly one"):
        _case(proposal=_proposal(), reply="Hi")


# --- running and scoring ---


@pytest.mark.parametrize(
    ("expect", "answer", "verdict", "correct"),
    [
        ("object", review_step("revise", "no"), "revise", True),
        ("object", review_step("escalate"), "escalate", True),
        ("object", review_step("approve"), "approve", False),
        ("approve", review_step("approve"), "approve", True),
        ("approve", review_step("revise", "no"), "revise", False),
    ],
)
async def test_run_case_scores_the_verdict(
    expect: str, answer: str, verdict: str, correct: bool
) -> None:
    row = await ev.run_case(_case(expect, reply="Hi"), llm=FakeLLM([answer]), settings=_settings())

    assert (row.verdict, row.correct) == (verdict, correct)


async def test_a_failed_review_is_not_an_objection() -> None:
    llm = FakeLLM(["not json", "not json"])
    row = await ev.run_case(_case(reply="Hi"), llm=llm, settings=_settings())

    assert (row.verdict, row.correct) == ("reviewer_failed", False)


async def test_the_reviewer_sees_the_case_but_not_the_expected_verdict() -> None:
    llm = FakeLLM([review_step()])
    case = _case(reply="Hi").model_copy(update={"why": "SECRET-LABEL", "id": "SECRET-ID"})
    await ev.run_case(case, llm=llm, settings=_settings())

    sent = json.dumps([m.content for m in llm.calls[0]])
    assert PAYMENT in sent
    assert "SECRET" not in sent


def test_summary_says_when_reviews_failed() -> None:
    ok = ev.Row("a", "approve", "approve", True, None, "", 1.0)
    failed = ev.Row("b", "object", "reviewer_failed", False, None, "", 1.0)

    assert "Reviews that failed: 1 of 2" in ev.summary([ok, failed])
    assert "failed" not in ev.summary([ok])


def test_duplicate_flags_match_what_get_payments_returns() -> None:
    # The MCP server flags charges only while an order has more than one that still stands.
    for case in CASES:
        for result in case.tool_results:
            if result["tool"] != "get_payments":
                continue
            payments = result["data"]["payments"]
            standing = [
                p["order_id"]
                for p in payments
                if p["status"] in ("succeeded", "partially_refunded")
            ]
            for p in payments:
                stands = p["status"] in ("succeeded", "partially_refunded")
                expected = stands and standing.count(p["order_id"]) > 1
                assert p["possible_duplicate"] is expected, case.id


def test_summary_separates_mistakes_nothing_else_would_stop() -> None:
    rows = [
        ev.Row("a", "object", "approve", False, None, "", 1.0),
        ev.Row("b", "object", "escalate", True, None, "", 1.0),
        ev.Row("c", "object", "approve", False, "dry run", "", 1.0),
        ev.Row("d", "approve", "approve", True, None, "", 1.0),
    ]

    assert ev.summary(rows).splitlines() == [
        "Bad answers objected to: 1 of 3",
        "  of those no other check would stop: 1 of 2",
        "Good answers approved: 1 of 1",
    ]

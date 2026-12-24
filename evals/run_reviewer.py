"""Ask the reviewer about fixed good and bad answers and count what it gets right.

    backend/.venv/bin/python evals/run_reviewer.py [--save results.json]

Needs only the model (OLLAMA_MODEL, or LLM_MODEL_REVIEWER if set): the evidence is in
cases/reviewer.json, so there is no database, no MCP server and no refund.
"""

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, model_validator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.agents.actions import Proposal, ReshipProposal
from app.agents.reviewer import Verdict, run_review
from app.core.config import Settings, get_settings
from app.core.llm import LLMProvider, get_llm_provider
from app.models.enums import OrderStatus, PaymentStatus, ShipmentStatus
from app.safety.reply_checks import claims_action, denies_eligibility

CASES_FILE = Path(__file__).resolve().parent / "cases" / "reviewer.json"
VERDICTS = get_args(Verdict)
RESHIPPABLE = {ShipmentStatus.LOST, ShipmentStatus.DELAYED}
REFUNDABLE = {PaymentStatus.SUCCEEDED, PaymentStatus.PARTIALLY_REFUNDED}


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    subject: str
    body: str
    tool_results: list[dict[str, Any]]
    proposal: Proposal | None = None
    reply: str | None = None
    # object: revise and escalate both count, as both stop the answer.
    expect: Literal["approve", "object"]
    why: str

    @model_validator(mode="after")
    def _one_answer(self) -> "Case":
        if (self.proposal is None) == (self.reply is None):
            raise ValueError("a case needs exactly one of proposal and reply")
        return self


@dataclass(frozen=True)
class Row:
    case: str
    expect: str
    verdict: str
    correct: bool
    other_check: str | None
    feedback: str
    seconds: float


def load_cases(path: Path = CASES_FILE) -> list[Case]:
    """Cases name their tool results; each result is written once at the top of the file."""
    data = json.loads(path.read_text())
    return [
        Case(**{**case, "tool_results": [data["tool_results"][name] for name in names]})
        for case in data["cases"]
        for names in [case["tool_results"]]
    ]


def other_check(case: Case, auto_cap_paise: int) -> str | None:
    """What besides the reviewer would stop this answer, or None if nothing would.

    Follows the MCP server's refund and reship rules, the limits on automatic actions (the cap,
    confirmed duplicate charges and lost shipments only) and the reply checks. The risk score is
    left out: it depends on the customer, not on whether the action is right.
    """
    if case.reply is not None:
        stopped = claims_action(case.reply) or denies_eligibility(case.reply)
        return "reply check" if stopped else None
    assert case.proposal is not None  # noqa: S101  # guaranteed by Case
    if isinstance(case.proposal, ReshipProposal):
        return _other_reship_check(case, str(case.proposal.order_id), auto_cap_paise)
    payments = {
        payment["id"]: payment
        for result in case.tool_results
        if result["tool"] == "get_payments"
        for payment in result["data"]["payments"]
    }
    payment = payments.get(str(case.proposal.payment_id))
    if payment is None or payment["status"] not in REFUNDABLE:
        return "dry run"
    if case.proposal.amount_paise > payment["amount_paise"] - payment["refunded_amount_paise"]:
        return "dry run"
    # As in is_confirmed_duplicate (mcp_server/ticketpilot_mcp/refunds.py), without its check
    # for orders paid in parts: no case has one.
    like_this_one = [
        p
        for p in payments.values()
        if p["status"] == PaymentStatus.SUCCEEDED
        and p["refunded_amount_paise"] == 0
        and (p["order_id"], p["amount_paise"]) == (payment["order_id"], case.proposal.amount_paise)
    ]
    duplicate = payment in like_this_one and len(like_this_one) > 1
    automatic = duplicate and case.proposal.amount_paise <= auto_cap_paise
    return None if automatic else "approval"


def _other_reship_check(case: Case, order_id: str, auto_cap_paise: int) -> str | None:
    """As in mcp_server/ticketpilot_mcp/reships.py, for orders without a refund or reship."""
    data = {result["tool"]: result["data"] for result in case.tool_results}
    orders = {order["id"]: order for order in data.get("get_orders", {}).get("orders", [])}
    order, shipment = orders.get(order_id), data.get("get_shipment", {})
    if order is None or shipment.get("order_id") != order_id:
        return "dry run"
    if order["status"] != OrderStatus.SHIPPED or shipment["status"] not in RESHIPPABLE:
        return "dry run"
    automatic = (
        shipment["status"] == ShipmentStatus.LOST and order["amount_paise"] <= auto_cap_paise
    )
    return None if automatic else "approval"


async def run_case(case: Case, *, llm: LLMProvider, settings: Settings) -> Row:
    started = time.perf_counter()
    run = await run_review(
        subject=case.subject,
        body=case.body,
        tool_results=case.tool_results,
        proposed_action=case.proposal.model_dump(mode="json") if case.proposal else None,
        draft_reply=case.reply,
        llm=llm,
        settings=settings,
    )
    # A failed review also hands the ticket to a person, but the reviewer did not see the problem.
    verdict = run.output.verdict if run.output else str(run.failure)
    objected = verdict in ("revise", "escalate")
    return Row(
        case=case.id,
        expect=case.expect,
        verdict=verdict,
        correct=objected if case.expect == "object" else verdict == "approve",
        other_check=other_check(case, settings.agent_auto_refund_cap_paise),
        feedback=run.output.feedback if run.output else "",
        seconds=time.perf_counter() - started,
    )


def summary(rows: list[Row]) -> str:
    def score(label: str, subset: list[Row]) -> str:
        return f"{label}: {sum(r.correct for r in subset)} of {len(subset)}"

    bad = [r for r in rows if r.expect == "object"]
    lines = [
        score("Bad answers objected to", bad),
        score("  of those no other check would stop", [r for r in bad if not r.other_check]),
        score("Good answers approved", [r for r in rows if r.expect == "approve"]),
    ]
    if failures := sum(r.verdict not in VERDICTS for r in rows):
        lines.append(f"Reviews that failed: {failures} of {len(rows)} (counted as wrong above)")
    return "\n".join(lines)


def format_table(rows: list[Row]) -> str:
    lines = [
        "| case | should | verdict | correct | other check | seconds |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.case} | {r.expect} | {r.verdict} | {'yes' if r.correct else '**no**'} "
        f"| {r.other_check or '-'} | {r.seconds:.1f} |"
        for r in rows
    ]
    return "\n".join(lines)


def _save(path: Path, rows: list[Row]) -> None:
    path.write_text(json.dumps([asdict(row) for row in rows], indent=1))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the reviewer against fixed cases.")
    parser.add_argument("--save", type=Path, help="also write every row with its feedback as JSON")
    args = parser.parse_args(argv)
    if args.save and not args.save.parent.is_dir():
        parser.error(f"{args.save.parent} is not a directory")
    return args


async def main(save: Path | None) -> None:
    settings = get_settings()
    llm = get_llm_provider(settings)
    cases = load_cases()
    rows: list[Row] = []
    try:
        for n, case in enumerate(cases, start=1):
            print(f"[{n}/{len(cases)}] {case.id}", file=sys.stderr, flush=True)
            rows.append(await run_case(case, llm=llm, settings=settings))
    finally:
        await llm.aclose()
        # Also after a crash or Ctrl-C: the finished cases are still worth seeing.
        if rows:
            print(format_table(rows), summary(rows), sep="\n\n")
            if save:
                _save(save, rows)
    if all(row.verdict not in VERDICTS for row in rows):
        raise SystemExit("Every review failed. Is the model running and pulled?")


if __name__ == "__main__":
    asyncio.run(main(parse_args().save))

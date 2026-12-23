import asyncio
import uuid

import pytest

from app.agents.events import RunEventBus, public_event


async def _collect(bus: RunEventBus, ticket_id: uuid.UUID) -> list[dict[str, object]]:
    stream = bus.subscribe(ticket_id)
    assert stream is not None
    return [event async for event in stream]


async def test_late_subscriber_gets_past_and_live_events_until_close() -> None:
    bus = RunEventBus()
    ticket_id = uuid.uuid4()
    bus.open(ticket_id)
    await bus.publish(ticket_id, {"n": 1})

    first = asyncio.create_task(_collect(bus, ticket_id))
    second = asyncio.create_task(_collect(bus, ticket_id))
    await asyncio.sleep(0)
    await bus.publish(ticket_id, {"n": 2})
    await bus.close(ticket_id)

    assert await first == [{"n": 1}, {"n": 2}]
    assert await second == [{"n": 1}, {"n": 2}]


async def test_closed_or_unknown_channel_has_no_stream() -> None:
    bus = RunEventBus()
    ticket_id = uuid.uuid4()
    bus.open(ticket_id)
    await bus.close(ticket_id)

    assert bus.subscribe(ticket_id) is None
    assert bus.subscribe(uuid.uuid4()) is None


async def test_publish_to_unknown_channel_is_ignored() -> None:
    bus = RunEventBus()

    await bus.publish(uuid.uuid4(), {"n": 1})


@pytest.mark.parametrize("event_type", ["action_dry_run", "action_executed", "action_failed"])
def test_action_events_stream_without_tool_data_or_errors(event_type: str) -> None:
    event = {
        "type": event_type,
        "tool": "issue_refund",
        "ok": False,
        "data": {"refundable_before_paise": 1234},
        "error": "payment not found for this customer",
    }

    assert public_event(event) == {"type": event_type, "tool": "issue_refund", "ok": False}


def test_risk_event_streams_score_and_route_but_not_customer_details() -> None:
    event = {
        "type": "risk_scored",
        "score": 45,
        "route": "approval",
        "route_reasons": ["score_needs_approval"],
        "factors": [{"factor": "plan", "points": 0, "detail": "lifetime value 36999800 paise"}],
    }

    assert public_event(event) == {
        "type": "risk_scored",
        "score": 45,
        "route": "approval",
        "route_reasons": ["score_needs_approval"],
    }


@pytest.mark.parametrize("content", [{"reply": "Hi Asha"}, {"proposal": {"payment_id": "p"}}])
def test_review_event_streams_only_the_verdict(content: dict[str, object]) -> None:
    event = {"step": 1, "type": "review", "target": "reply", "verdict": "revise"}

    assert public_event({**event, "feedback": "Asha's refund is wrong", **content}) == event

import asyncio
import uuid

from app.agents.events import RunEventBus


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

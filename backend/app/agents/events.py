"""In-process fan-out of agent step events to SSE subscribers, one channel per ticket.

A channel lives only while its run is going; after it closes, the stream endpoint replays
the saved run from agent_runs. Works within one API process only; Celery workers (later)
will need a shared channel such as Postgres LISTEN/NOTIFY or Redis.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

Event = dict[str, Any]


# Never streamed, whatever the event: raw tool data, internal error texts, and the key that
# identifies an action to the MCP server.
_HIDDEN = ("data", "error", "idempotency_key")


def public_event(event: Event) -> Event:
    """The event as streamed: without _HIDDEN, customer_id and other customer details.

    Full tool results stay in agent_runs.steps for reviewers. Thoughts and the draft reply
    are still streamed and can mention customer data, so the stream needs auth anyway.
    """
    public = {k: v for k, v in event.items() if k not in _HIDDEN}
    match event.get("type"):
        case "tool_result":
            data = event.get("data")
            if isinstance(data, dict):
                public["counts"] = {k: len(v) for k, v in data.items() if isinstance(v, list)}
            return public
        case "review":
            # Feedback, proposals and drafts that were sent back can quote customer data.
            return {k: v for k, v in public.items() if k in ("step", "type", "target", "verdict")}
        case "risk_scored":
            # Factor details carry customer data (lifetime value, refund counts).
            return {k: v for k, v in public.items() if k != "factors"}
        case "tool_call":
            args = {k: v for k, v in event.get("args", {}).items() if k != "customer_id"}
            return {**public, "args": args}
        case _:
            return public


@dataclass
class _Channel:
    events: list[Event] = field(default_factory=list)
    closed: bool = False
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)


class RunEventBus:
    def __init__(self) -> None:
        self._channels: dict[uuid.UUID, _Channel] = {}

    def open(self, ticket_id: uuid.UUID) -> None:
        self._channels[ticket_id] = _Channel()

    async def publish(self, ticket_id: uuid.UUID, event: Event) -> None:
        channel = self._channels.get(ticket_id)
        if channel is None:
            return
        async with channel.changed:
            channel.events.append(event)
            channel.changed.notify_all()

    async def close(self, ticket_id: uuid.UUID) -> None:
        channel = self._channels.pop(ticket_id, None)
        if channel is None:
            return
        async with channel.changed:
            channel.closed = True
            channel.changed.notify_all()

    def subscribe(self, ticket_id: uuid.UUID) -> AsyncIterator[Event] | None:
        """Past and future events of a live run, or None if no run is live for the ticket."""
        channel = self._channels.get(ticket_id)
        return None if channel is None else self._follow(channel)

    @staticmethod
    async def _follow(channel: _Channel) -> AsyncIterator[Event]:
        sent = 0
        while True:

            def ready(seen: int = sent) -> bool:
                return seen < len(channel.events) or channel.closed

            async with channel.changed:
                await channel.changed.wait_for(ready)
                pending = channel.events[sent:]
                done = channel.closed
            for event in pending:
                yield event
            sent += len(pending)
            if done and sent == len(channel.events):
                return

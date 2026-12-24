"""Small background jobs that run inside the API process."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import timedelta

logger = logging.getLogger("ticketpilot.demo")


async def run_every(interval: timedelta, name: str, job: Callable[[], Awaitable[object]]) -> None:
    """Run the job now and then after every interval, until cancelled. A failure waits its turn."""
    while True:
        try:
            await job()
        except Exception as exc:
            # The type only: a database error's text carries row values.
            fields = {"event": "background_job_failed", "job": name, "error": type(exc).__name__}
            logger.error(json.dumps(fields))
        await asyncio.sleep(interval.total_seconds())

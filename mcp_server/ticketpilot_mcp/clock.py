"""The MCP server's clock. The only reader of the REFERENCE_NOW demo setting."""

from datetime import UTC, datetime

from app.core.config import Settings


def now(settings: Settings) -> datetime:
    """REFERENCE_NOW if set (pinned demo clock for the seeded data), else the real UTC time."""
    return settings.reference_now or datetime.now(UTC)

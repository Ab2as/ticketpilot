"""Visitors of the public demo. Their data hangs off customers.demo_session_id."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Index, String, text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.models.common import CreatedAtMixin, UUIDPrimaryKeyMixin, enum_check
from app.models.enums import DemoUsageKind


class DemoSession(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "demo_sessions"

    # SHA-256 of the cookie's token. The token itself is never stored.
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    # The same for every session of one visitor: a restart takes it over from the old cookie.
    visitor_id: Mapped[uuid.UUID] = mapped_column(
        index=True, server_default=text("gen_random_uuid()")
    )


class DemoUsage(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """One demo start or one ticket, for the limits (app/demo/limits.py). Kept for a day.

    No foreign keys: the row must outlive the session and the ticket.
    """

    __tablename__ = "demo_usage"
    __table_args__ = (
        enum_check("kind", DemoUsageKind),
        Index("ix_demo_usage_kind_created_at", "kind", "created_at"),
    )

    kind: Mapped[str] = mapped_column(String(16))
    visitor_id: Mapped[uuid.UUID] = mapped_column(index=True)
    # Personal data: never log it.
    ip: Mapped[str] = mapped_column(String(64), index=True)
    ticket_id: Mapped[uuid.UUID | None] = mapped_column(unique=True)
    # Set while the ticket's agent runs. In the past: the run was cut off.
    slot_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)

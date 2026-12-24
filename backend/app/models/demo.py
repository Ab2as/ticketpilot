"""Visitors of the public demo. Their data hangs off customers.demo_session_id."""

from datetime import datetime

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.models.common import CreatedAtMixin, UUIDPrimaryKeyMixin


class DemoSession(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "demo_sessions"

    # SHA-256 of the cookie's token. The token itself is never stored.
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)

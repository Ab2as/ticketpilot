"""Tickets and the agent's work on them: runs, actions (the audit log) and approvals."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.models.common import CreatedAtMixin, UUIDPrimaryKeyMixin, enum_check, non_negative
from app.models.enums import (
    ActionStatus,
    ApprovalDecision,
    TicketCategory,
    TicketPriority,
    TicketStatus,
)


class Ticket(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "tickets"
    __table_args__ = (
        enum_check("status", TicketStatus),
        enum_check("priority", TicketPriority),
        enum_check("category", TicketCategory),
        Index("ix_tickets_status_created_at", "status", "created_at"),
    )

    customer_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"), index=True
    )
    subject: Mapped[str] = mapped_column(String(300))
    body: Mapped[str] = mapped_column(Text)
    # Category and priority are set by the triage agent, so they start empty.
    category: Mapped[str | None] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(32))
    priority: Mapped[str | None] = mapped_column(String(16))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AgentRun(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "agent_runs"
    __table_args__ = (
        non_negative("tokens_in"),
        non_negative("tokens_out"),
        non_negative("cost_micro_usd"),
        non_negative("latency_ms"),
    )

    ticket_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tickets.id", ondelete="RESTRICT"), index=True
    )
    graph_state: Mapped[dict[str, Any]] = mapped_column(JSONB)
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    tokens_in: Mapped[int] = mapped_column(Integer)
    tokens_out: Mapped[int] = mapped_column(Integer)
    # LLM cost in millionths of a US dollar: too small for paise, kept as an integer.
    cost_micro_usd: Mapped[int] = mapped_column(BigInteger)
    latency_ms: Mapped[int] = mapped_column(Integer)
    trace_id: Mapped[str | None] = mapped_column(String(64), index=True)


class Action(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Audit log of every tool action, with what is needed to undo it."""

    __tablename__ = "actions"
    __table_args__ = (
        CheckConstraint("risk_score BETWEEN 0 AND 100", name="risk_score_range"),
        enum_check("status", ActionStatus),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("agent_runs.id", ondelete="RESTRICT"), index=True
    )
    tool: Mapped[str] = mapped_column(String(64))
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True)
    params: Mapped[dict[str, Any]] = mapped_column(JSONB)
    dry_run_result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # NULL until the action is risk-scored.
    risk_score: Mapped[int | None] = mapped_column(SmallInteger)
    # Factors and route behind risk_score (app/safety/risk.py RiskAssessment).
    risk_breakdown: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(32), index=True)
    executed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    undone_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    undo_payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # Why it was refused after its dry run (a refused dry run is in dry_run_result).
    error: Mapped[str | None] = mapped_column(Text)


class Approval(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "approvals"
    __table_args__ = (enum_check("decision", ApprovalDecision),)

    # Unique: one decision per action. The unique constraint also serves as the FK index.
    action_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("actions.id", ondelete="RESTRICT"), unique=True
    )
    reviewer: Mapped[str] = mapped_column(String(200))
    decision: Mapped[str] = mapped_column(String(16))
    edited_params: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    note: Mapped[str | None] = mapped_column(Text)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

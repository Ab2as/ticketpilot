"""Eval test cases and the results of each eval run."""

from decimal import Decimal
from typing import Any

from sqlalchemy import CheckConstraint, Index, Integer, Numeric, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.models.common import CreatedAtMixin, UUIDPrimaryKeyMixin, enum_check, non_negative
from app.models.enums import EvalCaseSource, TicketCategory


class EvalCase(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "eval_cases"
    __table_args__ = (
        enum_check("source", EvalCaseSource),
        enum_check("expected_category", TicketCategory),
    )

    ticket_text: Mapped[str] = mapped_column(Text)
    customer_fixture: Mapped[dict[str, Any]] = mapped_column(JSONB)
    expected_category: Mapped[str] = mapped_column(String(32))
    expected_actions: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    expected_reply_points: Mapped[list[str]] = mapped_column(JSONB)
    source: Mapped[str] = mapped_column(String(32), index=True)


class EvalRun(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "eval_runs"
    __table_args__ = (
        non_negative("case_count"),
        CheckConstraint("accuracy BETWEEN 0 AND 1", name="accuracy_range"),
        CheckConstraint("wrong_action_rate BETWEEN 0 AND 1", name="wrong_action_rate_range"),
        non_negative("avg_cost_micro_usd"),
        non_negative("avg_latency_ms"),
        # Feeds the accuracy-over-time chart.
        Index("ix_eval_runs_created_at", "created_at"),
    )

    git_sha: Mapped[str] = mapped_column(String(40))
    model: Mapped[str] = mapped_column(String(128))
    case_count: Mapped[int] = mapped_column(Integer)
    accuracy: Mapped[Decimal] = mapped_column(Numeric(5, 4))
    wrong_action_rate: Mapped[Decimal] = mapped_column(Numeric(5, 4))
    # Average LLM cost per case in millionths of a US dollar.
    avg_cost_micro_usd: Mapped[int] = mapped_column(Integer)
    avg_latency_ms: Mapped[int] = mapped_column(Integer)

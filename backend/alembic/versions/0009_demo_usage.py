"""Demo limits: who used the demo how often, and the slots of running agents

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-25 09:00:00.000000

demo_usage has no foreign keys on purpose: cleanup deletes sessions and tickets, and that must not
reset a limit. demo_sessions.visitor_id stays the same when a visitor restarts the demo.

Downgrading loses the counts, so every limit starts again from zero.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The default gives each session that already exists its own visitor.
    op.add_column(
        "demo_sessions",
        sa.Column(
            "visitor_id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False
        ),
    )
    op.create_index(op.f("ix_demo_sessions_visitor_id"), "demo_sessions", ["visitor_id"])
    op.create_table(
        "demo_usage",
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("visitor_id", sa.Uuid(), nullable=False),
        sa.Column("ip", sa.String(length=64), nullable=False),
        sa.Column("ticket_id", sa.Uuid(), nullable=True),
        sa.Column("slot_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("kind IN ('start', 'ticket')", name=op.f("ck_demo_usage_kind_valid")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_demo_usage")),
        sa.UniqueConstraint("ticket_id", name=op.f("uq_demo_usage_ticket_id")),
    )
    op.create_index("ix_demo_usage_kind_created_at", "demo_usage", ["kind", "created_at"])
    op.create_index(op.f("ix_demo_usage_visitor_id"), "demo_usage", ["visitor_id"])
    op.create_index(op.f("ix_demo_usage_ip"), "demo_usage", ["ip"])
    op.create_index(op.f("ix_demo_usage_slot_expires_at"), "demo_usage", ["slot_expires_at"])


def downgrade() -> None:
    op.drop_table("demo_usage")
    op.drop_index(op.f("ix_demo_sessions_visitor_id"), table_name="demo_sessions")
    op.drop_column("demo_sessions", "visitor_id")

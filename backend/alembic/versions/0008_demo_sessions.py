"""Demo sessions: visitors of the public demo and which customers are their copies

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-24 23:00:00.000000

customers.demo_session_id is empty for every customer that is not a visitor's copy. Orders,
payments, shipments, tickets, runs, actions and approvals lead back to a customer, so they need
no column of their own.

Downgrading is refused while visitor customers exist: without the column their copies would look
like normal customers.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "demo_sessions",
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_demo_sessions")),
        sa.UniqueConstraint("token_hash", name=op.f("uq_demo_sessions_token_hash")),
    )
    op.create_index(op.f("ix_demo_sessions_expires_at"), "demo_sessions", ["expires_at"])
    op.add_column("customers", sa.Column("demo_session_id", sa.Uuid(), nullable=True))
    op.create_index(op.f("ix_customers_demo_session_id"), "customers", ["demo_session_id"])
    op.create_foreign_key(
        op.f("fk_customers_demo_session_id_demo_sessions"),
        "customers",
        "demo_sessions",
        ["demo_session_id"],
        ["id"],
        ondelete="RESTRICT",
    )


def downgrade() -> None:
    # Locked first, so no visitor can start between the check and the change.
    op.execute("LOCK TABLE customers IN ACCESS EXCLUSIVE MODE")
    op.execute(
        """
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM customers WHERE demo_session_id IS NOT NULL) THEN
                RAISE EXCEPTION 'Cannot downgrade 0008: visitor customers still exist and '
                    'would look like normal customers. Delete them first: '
                    'python -m app.demo.cleanup once their sessions have expired.';
            END IF;
        END $$
        """
    )
    op.drop_constraint(
        op.f("fk_customers_demo_session_id_demo_sessions"), "customers", type_="foreignkey"
    )
    op.drop_index(op.f("ix_customers_demo_session_id"), table_name="customers")
    op.drop_column("customers", "demo_session_id")
    op.drop_table("demo_sessions")

"""MCP database roles; actions.risk_score nullable

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-11 15:00:00.000000

Two NOLOGIN roles that the MCP server's connections switch to (mcp_server/ticketpilot_mcp/db.py):
- tp_mcp_reader: SELECT on the tables the read tools use, nothing else;
- tp_mcp_writer: what issue_refund needs and no more: read orders, payments and actions, change
  only the refund columns of payments, and add or update audit rows in actions.

Roles belong to the whole Postgres cluster, not one database, so upgrade creates them only if
missing and downgrade drops them only when no other database still grants them anything.

risk_score becomes nullable: NULL means "not scored yet", which 0 ("scored, low risk") is not.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

READER = "tp_mcp_reader"
WRITER = "tp_mcp_writer"
READ_TABLES = ("customers", "orders", "payments", "shipments", "kb_chunks")


def _create_role(name: str) -> None:
    op.execute(
        f"""
        DO $$
        BEGIN
            CREATE ROLE {name} NOLOGIN;
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$;
        """
    )
    # The login that runs migrations is also the one the MCP server uses; it must be allowed
    # to SET ROLE to the restricted role.
    op.execute(f"GRANT {name} TO CURRENT_USER")


def _drop_role_if_unused(name: str) -> None:
    op.execute(
        f"""
        DO $$
        BEGIN
            DROP ROLE IF EXISTS {name};
        EXCEPTION WHEN dependent_objects_still_exist THEN NULL;
        END $$;
        """
    )


def upgrade() -> None:
    op.alter_column("actions", "risk_score", existing_type=sa.SmallInteger(), nullable=True)

    _create_role(READER)
    _create_role(WRITER)
    op.execute(f"GRANT SELECT ON {', '.join(READ_TABLES)} TO {READER}")
    op.execute(f"GRANT SELECT ON orders, payments, actions TO {WRITER}")
    op.execute(f"GRANT UPDATE (refunded_amount_paise, refunded_at, status) ON payments TO {WRITER}")
    op.execute(f"GRANT INSERT, UPDATE ON actions TO {WRITER}")


def downgrade() -> None:
    op.execute(f"REVOKE ALL ON {', '.join(READ_TABLES)} FROM {READER}")
    op.execute(f"REVOKE ALL ON orders, payments, actions FROM {WRITER}")
    op.execute(
        f"REVOKE UPDATE (refunded_amount_paise, refunded_at, status) ON payments FROM {WRITER}"
    )
    _drop_role_if_unused(READER)
    _drop_role_if_unused(WRITER)

    # Lossy: unscored actions get 0 so the NOT NULL constraint can come back.
    op.execute("UPDATE actions SET risk_score = 0 WHERE risk_score IS NULL")
    op.alter_column("actions", "risk_score", existing_type=sa.SmallInteger(), nullable=False)

"""actions.risk_breakdown; 'blocked' action status

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-24 12:00:00.000000

risk_breakdown holds the risk score's factors and route (app/safety/risk.py). 'blocked' marks
an action whose risk score was too high to run or to ask approval for.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OLD_STATUSES = (
    "proposed",
    "pending_approval",
    "approved",
    "rejected",
    "executed",
    "failed",
    "undone",
)
_NEW_STATUSES = (*_OLD_STATUSES, "blocked")


def _status_check(statuses: tuple[str, ...]) -> None:
    op.drop_constraint(op.f("ck_actions_status_valid"), "actions", type_="check")
    values = ", ".join(f"'{s}'" for s in statuses)
    op.create_check_constraint(op.f("ck_actions_status_valid"), "actions", f"status IN ({values})")


def upgrade() -> None:
    op.add_column(
        "actions",
        sa.Column("risk_breakdown", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    _status_check(_NEW_STATUSES)


def downgrade() -> None:
    # Lossy: before 0005 a blocked action was recorded as rejected.
    op.execute("UPDATE actions SET status = 'rejected' WHERE status = 'blocked'")
    _status_check(_OLD_STATUSES)
    op.drop_column("actions", "risk_breakdown")

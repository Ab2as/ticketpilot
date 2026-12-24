"""Reshipments: a cancelled shipment status, at most one active per order, writer grants

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-24 21:00:00.000000

reship_order (mcp_server/ticketpilot_mcp/reships.py) adds a second shipment to an order, marked
is_reshipment; undoing it sets the status to 'cancelled'. The partial unique index is the backstop
for "one reship per order" below the customer lock: cancelled reshipments do not count, so an
approved reship after an undo is possible.

tp_mcp_writer may read shipments, add one with only the columns a reship sets and change only the
status. No DELETE.

actions.error keeps why an action was refused at execution, so that a retry after a lost answer
still gets the reason.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OLD_STATUSES = (
    "label_created",
    "in_transit",
    "delayed",
    "out_for_delivery",
    "delivered",
    "lost",
    "returned",
)
_NEW_STATUSES = (*_OLD_STATUSES, "cancelled")
_WRITER_RIGHTS = (
    "SELECT, INSERT (id, order_id, carrier, status, is_reshipment, created_at), UPDATE (status)"
)


def _status_check(statuses: tuple[str, ...]) -> None:
    op.drop_constraint(op.f("ck_shipments_status_valid"), "shipments", type_="check")
    values = ", ".join(f"'{s}'" for s in statuses)
    op.create_check_constraint(
        op.f("ck_shipments_status_valid"), "shipments", f"status IN ({values})"
    )


def upgrade() -> None:
    op.add_column(
        "shipments",
        sa.Column("is_reshipment", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )
    _status_check(_NEW_STATUSES)
    op.create_index(
        "uq_shipments_active_reshipment",
        "shipments",
        ["order_id"],
        unique=True,
        postgresql_where=sa.text("is_reshipment AND status <> 'cancelled'"),
    )
    op.execute(f"GRANT {_WRITER_RIGHTS} ON shipments TO tp_mcp_writer")
    # Why an action was refused at execution. The writer may already change audit rows.
    op.add_column("actions", sa.Column("error", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("actions", "error")
    op.execute(f"REVOKE {_WRITER_RIGHTS} ON shipments FROM tp_mcp_writer")
    op.drop_index("uq_shipments_active_reshipment", table_name="shipments")
    # Lossy: the old schema cannot say "cancelled", and such a shipment never existed for it.
    op.execute("DELETE FROM shipments WHERE status = 'cancelled'")
    _status_check(_OLD_STATUSES)
    op.drop_column("shipments", "is_reshipment")

"""MCP writer role: read what re-scoring an approved refund needs

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-24 18:00:00.000000

execute_approved_refund (mcp_server/ticketpilot_mcp/actions.py) reads the decision and any
edited amount from approvals, and the customer's plan and lifetime value for a fresh risk
score. Column grants, read only: tp_mcp_writer cannot see names, emails, reviewers or notes,
and cannot write a decision itself.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("GRANT SELECT (id, plan, lifetime_value_paise) ON customers TO tp_mcp_writer")
    op.execute("GRANT SELECT (action_id, decision, edited_params) ON approvals TO tp_mcp_writer")


def downgrade() -> None:
    op.execute("REVOKE SELECT (id, plan, lifetime_value_paise) ON customers FROM tp_mcp_writer")
    op.execute("REVOKE SELECT (action_id, decision, edited_params) ON approvals FROM tp_mcp_writer")

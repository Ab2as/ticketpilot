"""plan and category checks; nullable kb_chunks.embedding

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11 06:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Literal values on purpose: a migration must not change when the enums change later.
_PLANS = "'free', 'basic', 'pro'"
_CATEGORIES = (
    "'billing_issue', 'delivery_issue', 'plan_change', "
    "'account_access', 'product_question', 'escalation'"
)


def upgrade() -> None:
    op.create_check_constraint(op.f("ck_customers_plan_valid"), "customers", f"plan IN ({_PLANS})")
    op.create_check_constraint(
        op.f("ck_tickets_category_valid"), "tickets", f"category IN ({_CATEGORIES})"
    )
    op.create_check_constraint(
        op.f("ck_eval_cases_expected_category_valid"),
        "eval_cases",
        f"expected_category IN ({_CATEGORIES})",
    )
    # Chunks are stored before they are embedded; the embedding job fills this in later.
    op.alter_column("kb_chunks", "embedding", nullable=True)


def downgrade() -> None:
    # Chunks without an embedding cannot satisfy NOT NULL; they are re-created by the seed.
    op.execute("DELETE FROM kb_chunks WHERE embedding IS NULL")
    op.alter_column("kb_chunks", "embedding", nullable=False)
    op.drop_constraint(op.f("ck_eval_cases_expected_category_valid"), "eval_cases", type_="check")
    op.drop_constraint(op.f("ck_tickets_category_valid"), "tickets", type_="check")
    op.drop_constraint(op.f("ck_customers_plan_valid"), "customers", type_="check")

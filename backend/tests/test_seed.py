"""Tests for the seed script (python -m seed.run) and the 0002 constraints migration.

The database tests need a running Postgres with pgvector (docker compose up postgres).
"""

import asyncio
import uuid
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import command
from seed.data import ANCHOR, DEMO_CUSTOMERS, build_dataset
from seed.run import SEEDED_TABLES, seed_database
from tests.db import alembic_config


def _run_sync[T](database_url: str, fn: Callable[[Connection], T]) -> T:
    async def _inner() -> T:
        engine = create_async_engine(database_url)
        try:
            async with engine.begin() as conn:
                result: T = await conn.run_sync(fn)
                return result
        finally:
            await engine.dispose()

    return asyncio.run(_inner())


def _scalar(database_url: str, sql: str) -> Any:
    return _run_sync(database_url, lambda conn: conn.execute(text(sql)).scalar_one())


def _snapshot(conn: Connection) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of every seeded table, in a stable order."""
    return {
        table: [tuple(row) for row in conn.execute(text(f"SELECT * FROM {table} ORDER BY id"))]  # noqa: S608
        for table in SEEDED_TABLES
    }


# --- Pure generator tests (no database) ---


def test_build_dataset_is_deterministic() -> None:
    assert build_dataset() == build_dataset()


def test_order_amounts_are_integer_paise_matching_items() -> None:
    data = build_dataset()
    for order in data.orders:
        assert isinstance(order["amount_paise"], int)
        assert order["amount_paise"] == sum(
            item["unit_price_paise"] * item["quantity"] for item in order["items"]
        )
    for payment in data.payments:
        assert isinstance(payment["amount_paise"], int)
        assert isinstance(payment["refunded_amount_paise"], int)


def test_demo_customers_have_fixed_ids_and_emails() -> None:
    data = build_dataset()
    demo_ids = {demo.id for demo in DEMO_CUSTOMERS}
    seeded = {c["id"]: c for c in data.customers if c["id"] in demo_ids}

    assert len(DEMO_CUSTOMERS) == 8
    assert len(seeded) == 8
    for n, demo in enumerate(DEMO_CUSTOMERS, start=1):
        assert demo.email == f"demo{n}@example.com"
        assert seeded[demo.id]["email"] == demo.email


def test_refunded_at_is_set_only_on_refunded_payments() -> None:
    for payment in build_dataset().payments:
        if payment["refunded_amount_paise"] > 0:
            assert payment["created_at"] < payment["refunded_at"] <= ANCHOR
        else:
            assert payment["refunded_at"] is None


def test_many_refunds_demo_has_five_refunds_in_last_30_days() -> None:
    data = build_dataset()
    demo_id = next(d.id for d in DEMO_CUSTOMERS if d.key == "many_refunds")
    order_ids = {o["id"] for o in data.orders if o["customer_id"] == demo_id}
    refunded_at = [
        p["refunded_at"]
        for p in data.payments
        if p["order_id"] in order_ids and p["refunded_amount_paise"] > 0
    ]

    assert len(refunded_at) == 5
    assert all(ANCHOR - timedelta(days=30) <= at <= ANCHOR for at in refunded_at)


def test_many_refunds_demo_has_one_refundable_payment() -> None:
    """So a demo5 refund reaches risk scoring instead of failing the dry run."""
    data = build_dataset()
    demo_id = next(d.id for d in DEMO_CUSTOMERS if d.key == "many_refunds")
    order_ids = {o["id"] for o in data.orders if o["customer_id"] == demo_id}
    refundable = [
        p
        for p in data.payments
        if p["order_id"] in order_ids
        and p["status"] == "succeeded"
        and p["refunded_amount_paise"] == 0
    ]

    assert len(refundable) == 1


# --- Database tests ---


def test_seed_creates_expected_counts(seeded_url: str) -> None:
    assert _scalar(seeded_url, "SELECT count(*) FROM customers") == 200
    assert _scalar(seeded_url, "SELECT count(*) FROM orders") == 600
    assert _scalar(seeded_url, "SELECT count(*) FROM payments") == 630
    assert (
        _scalar(
            seeded_url,
            "SELECT count(*) FROM (SELECT order_id FROM payments "
            "WHERE status <> 'failed' GROUP BY order_id HAVING count(*) > 1) d",
        )
        == 30
    )
    assert _scalar(seeded_url, "SELECT count(*) FROM shipments WHERE status = 'delayed'") == 25
    assert _scalar(seeded_url, "SELECT count(*) FROM tickets") == 150
    assert _scalar(seeded_url, "SELECT count(*) FROM tickets WHERE status = 'resolved'") == 150
    assert _scalar(seeded_url, "SELECT count(*) FROM tickets WHERE category IS NULL") == 0


def test_kb_chunks_have_40_articles_without_embeddings(seeded_url: str) -> None:
    assert _scalar(seeded_url, "SELECT count(*) FROM kb_chunks") == 40
    assert _scalar(seeded_url, "SELECT count(*) FROM kb_chunks WHERE embedding IS NULL") == 40


def test_seeding_twice_gives_identical_data(seeded_url: str) -> None:
    first = _run_sync(seeded_url, _snapshot)
    asyncio.run(seed_database(seeded_url, env="test"))
    second = _run_sync(seeded_url, _snapshot)

    assert first == second
    assert len(second["customers"]) == 200


def test_seed_matches_generated_dataset(seeded_url: str) -> None:
    """Database rows equal the pure dataset, so separate databases get the same data too."""
    ids = _run_sync(
        seeded_url,
        lambda conn: [row[0] for row in conn.execute(text("SELECT id FROM orders ORDER BY id"))],
    )
    assert ids == sorted(order["id"] for order in build_dataset().orders)


def test_demo_scenarios_are_set_up(seeded_url: str) -> None:
    by_key = {demo.key: demo.id for demo in DEMO_CUSTOMERS}

    def _count(sql: str, key: str) -> int:
        result = _run_sync(
            seeded_url, lambda conn: conn.execute(text(sql), {"cid": by_key[key]}).scalar_one()
        )
        assert isinstance(result, int)
        return result

    duplicate_sql = (
        "SELECT count(*) FROM (SELECT p.order_id FROM payments p "
        "JOIN orders o ON o.id = p.order_id WHERE o.customer_id = :cid "
        "GROUP BY p.order_id HAVING count(*) > 1) d"
    )
    assert _count(duplicate_sql, "duplicate_charge") == 1
    assert (
        _count(
            "SELECT count(*) FROM shipments s JOIN orders o ON o.id = s.order_id "
            "WHERE o.customer_id = :cid AND s.status = 'delayed'",
            "delayed_shipment",
        )
        == 1
    )
    assert _count("SELECT count(*) FROM customers WHERE id = :cid AND plan = 'pro'", "pro_cancel")
    assert (
        _count(
            "SELECT count(*) FROM payments p JOIN orders o ON o.id = p.order_id "
            "WHERE o.customer_id = :cid AND p.refunded_amount_paise > 0",
            "many_refunds",
        )
        >= 4
    )


def test_seed_refuses_to_run_in_prod(migrated_url: str) -> None:
    with pytest.raises(RuntimeError, match="prod"):
        asyncio.run(seed_database(migrated_url, env="prod"))
    assert _scalar(migrated_url, "SELECT count(*) FROM customers") == 0


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO customers (id, name, email, plan) "
        "VALUES (gen_random_uuid(), 'X', 'x@example.com', 'platinum')",
        "INSERT INTO tickets (id, customer_id, subject, body, category, status) "
        "SELECT gen_random_uuid(), id, 's', 'b', 'refund_please', 'open' FROM customers LIMIT 1",
        "INSERT INTO eval_cases (id, ticket_text, customer_fixture, expected_category, "
        "expected_actions, expected_reply_points, source) "
        "VALUES (gen_random_uuid(), 't', '{}', 'refund_please', '[]', '[]', 'seed')",
    ],
    ids=["customer_plan", "ticket_category", "eval_expected_category"],
)
def test_check_constraints_reject_unknown_values(seeded_url: str, sql: str) -> None:
    with pytest.raises(IntegrityError):
        _run_sync(seeded_url, lambda conn: conn.execute(text(sql)))


def test_ticket_category_may_be_null(seeded_url: str) -> None:
    sql = (
        "INSERT INTO tickets (id, customer_id, subject, body, status) "
        "SELECT :tid, id, 's', 'b', 'open' FROM customers LIMIT 1"
    )
    _run_sync(seeded_url, lambda conn: conn.execute(text(sql), {"tid": uuid.uuid4()}))


def test_downgrade_0002_after_seeding_removes_unembedded_chunks(seeded_url: str) -> None:
    command.downgrade(alembic_config(seeded_url), "0001")

    assert _scalar(seeded_url, "SELECT count(*) FROM kb_chunks") == 0
    nullable = _scalar(
        seeded_url,
        "SELECT is_nullable FROM information_schema.columns "
        "WHERE table_name = 'kb_chunks' AND column_name = 'embedding'",
    )
    assert nullable == "NO"
    # The seed data itself still satisfies the 0001 schema.
    assert _scalar(seeded_url, "SELECT count(*) FROM customers") == 200

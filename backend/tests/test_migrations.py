"""Checks that the Alembic migrations apply, roll back and match the SQLAlchemy models.

These tests need a running Postgres with pgvector (docker compose up postgres).
"""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import command
from app import models  # noqa: F401  # registers all tables on Base.metadata
from app.core.db import Base

BACKEND_DIR = Path(__file__).resolve().parent.parent

EXPECTED_TABLES = {
    "customers",
    "orders",
    "payments",
    "shipments",
    "tickets",
    "agent_runs",
    "actions",
    "approvals",
    "kb_chunks",
    "eval_cases",
    "eval_runs",
    "demo_sessions",
    "demo_usage",
}


def _alembic_config(database_url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.attributes["database_url"] = database_url
    return cfg


def _run_sync[T](database_url: str, fn: Callable[[Connection], T]) -> T:
    """Run a sync callable against a fresh connection to the given database."""

    async def _inner() -> T:
        engine = create_async_engine(database_url)
        try:
            async with engine.connect() as conn:
                result: T = await conn.run_sync(fn)
                return result
        finally:
            await engine.dispose()

    return asyncio.run(_inner())


def _table_names(conn: Connection) -> set[str]:
    return set(inspect(conn).get_table_names())


def _has_vector_extension(conn: Connection) -> bool:
    row = conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).first()
    return row is not None


def _index_names(conn: Connection) -> set[str]:
    insp = inspect(conn)
    return {
        ix["name"]
        for table in insp.get_table_names()
        for ix in insp.get_indexes(table)
        if ix["name"] is not None
    }


def test_upgrade_creates_all_tables_and_extension(empty_database_url: str) -> None:
    command.upgrade(_alembic_config(empty_database_url), "head")

    tables = _run_sync(empty_database_url, _table_names)
    assert EXPECTED_TABLES <= tables
    assert _run_sync(empty_database_url, _has_vector_extension)

    indexes = _run_sync(empty_database_url, _index_names)
    for name in (
        "ix_orders_customer_id",
        "ix_payments_order_id",
        "ix_payments_gateway_ref",
        "ix_shipments_order_id",
        "ix_tickets_customer_id",
        "ix_tickets_status_created_at",
        "ix_agent_runs_ticket_id",
        "ix_agent_runs_trace_id",
        "ix_actions_run_id",
        "ix_actions_status",
        "ix_kb_chunks_embedding_hnsw",
        "ix_eval_cases_source",
        "ix_eval_runs_created_at",
    ):
        assert name in indexes, f"missing index {name}"


def test_downgrade_removes_everything(empty_database_url: str) -> None:
    cfg = _alembic_config(empty_database_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")

    assert _run_sync(empty_database_url, _table_names) <= {"alembic_version"}
    assert not _run_sync(empty_database_url, _has_vector_extension)


def test_upgrade_after_downgrade_succeeds(empty_database_url: str) -> None:
    cfg = _alembic_config(empty_database_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")

    assert EXPECTED_TABLES <= _run_sync(empty_database_url, _table_names)


def test_models_match_migration(empty_database_url: str) -> None:
    command.upgrade(_alembic_config(empty_database_url), "head")

    def _diff(conn: Connection) -> list[Any]:
        ctx = MigrationContext.configure(conn, opts={"compare_type": True})
        return list(compare_metadata(ctx, Base.metadata))

    assert _run_sync(empty_database_url, _diff) == []


def _payment_columns(conn: Connection) -> dict[str, Any]:
    return {col["name"]: col for col in inspect(conn).get_columns("payments")}


def test_0003_adds_nullable_refunded_at_and_rolls_back(empty_database_url: str) -> None:
    cfg = _alembic_config(empty_database_url)
    command.upgrade(cfg, "0003")

    column = _run_sync(empty_database_url, _payment_columns)["refunded_at"]
    assert column["nullable"] is True

    command.downgrade(cfg, "0002")
    assert "refunded_at" not in _run_sync(empty_database_url, _payment_columns)


def _action_columns(conn: Connection) -> dict[str, Any]:
    return {col["name"]: col for col in inspect(conn).get_columns("actions")}


def _privileges(conn: Connection) -> dict[str, bool]:
    def has(role: str, table: str, privilege: str) -> bool:
        exists = conn.execute(
            text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": role}
        ).first()
        if exists is None:
            return False
        return bool(
            conn.execute(
                text("SELECT has_table_privilege(:r, :t, :p)"),
                {"r": role, "t": table, "p": privilege},
            ).scalar_one()
        )

    return {
        "reader_select_payments": has("tp_mcp_reader", "payments", "SELECT"),
        "reader_select_actions": has("tp_mcp_reader", "actions", "SELECT"),
        "reader_select_tickets": has("tp_mcp_reader", "tickets", "SELECT"),
        "writer_insert_actions": has("tp_mcp_writer", "actions", "INSERT"),
        "writer_update_customers": has("tp_mcp_writer", "customers", "UPDATE"),
        "writer_delete_actions": has("tp_mcp_writer", "actions", "DELETE"),
    }


def test_0004_adds_mcp_roles_nullable_risk_score_and_rolls_back(empty_database_url: str) -> None:
    cfg = _alembic_config(empty_database_url)
    command.upgrade(cfg, "0004")

    assert _run_sync(empty_database_url, _action_columns)["risk_score"]["nullable"] is True
    assert _run_sync(empty_database_url, _privileges) == {
        "reader_select_payments": True,
        "reader_select_actions": False,
        "reader_select_tickets": False,
        "writer_insert_actions": True,
        "writer_update_customers": False,
        "writer_delete_actions": False,
    }

    command.downgrade(cfg, "0003")
    assert _run_sync(empty_database_url, _action_columns)["risk_score"]["nullable"] is False
    assert not any(_run_sync(empty_database_url, _privileges).values())


def _insert_blocked_action(conn: Connection) -> None:
    """An actions row with status 'blocked'; needs a ticket and an agent run to point at."""
    customer_id = conn.execute(
        text(
            "INSERT INTO customers (name, email, plan, lifetime_value_paise) "
            "VALUES ('T', 't@example.com', 'basic', 0) RETURNING id"
        )
    ).scalar_one()
    ticket_id = conn.execute(
        text(
            "INSERT INTO tickets (customer_id, subject, body, status) "
            "VALUES (:c, 's', 'b', 'open') RETURNING id"
        ),
        {"c": customer_id},
    ).scalar_one()
    run_id = conn.execute(
        text(
            "INSERT INTO agent_runs (ticket_id, graph_state, steps, tokens_in, tokens_out, "
            "cost_micro_usd, latency_ms) VALUES (:t, '{}', '[]', 0, 0, 0, 0) RETURNING id"
        ),
        {"t": ticket_id},
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO actions (run_id, tool, idempotency_key, params, status, risk_score, "
            "risk_breakdown) VALUES (:r, 'issue_refund', 'k', '{}', 'blocked', 90, '{}')"
        ),
        {"r": run_id},
    )
    conn.commit()


def test_0005_adds_risk_breakdown_and_blocked_status_and_rolls_back(
    empty_database_url: str,
) -> None:
    cfg = _alembic_config(empty_database_url)
    command.upgrade(cfg, "0005")

    assert _run_sync(empty_database_url, _action_columns)["risk_breakdown"]["nullable"] is True
    _run_sync(empty_database_url, _insert_blocked_action)

    command.downgrade(cfg, "0004")
    columns = _run_sync(empty_database_url, _action_columns)
    assert "risk_breakdown" not in columns
    blocked = _run_sync(
        empty_database_url,
        lambda conn: conn.execute(
            text("SELECT count(*) FROM actions WHERE status = 'blocked'")
        ).scalar_one(),
    )
    assert blocked == 0  # downgrade maps 'blocked' to 'rejected' so the old constraint holds


def _writer_columns(conn: Connection) -> set[tuple[str, str]]:
    """(table, column) pairs of customers and approvals the MCP writer role may read."""
    rows = conn.execute(
        text(
            "SELECT table_name, column_name FROM information_schema.columns "
            "WHERE table_name IN ('customers', 'approvals') AND has_column_privilege("
            "'tp_mcp_writer', table_name::regclass, column_name, 'SELECT')"
        )
    )
    return {(table, column) for table, column in rows}


def test_0006_lets_the_writer_read_only_rescore_and_decision_columns(
    empty_database_url: str,
) -> None:
    cfg = _alembic_config(empty_database_url)
    command.upgrade(cfg, "0006")

    assert _run_sync(empty_database_url, _writer_columns) == {
        ("customers", "id"),
        ("customers", "plan"),
        ("customers", "lifetime_value_paise"),
        ("approvals", "action_id"),
        ("approvals", "decision"),
        ("approvals", "edited_params"),
    }

    command.downgrade(cfg, "0005")
    assert _run_sync(empty_database_url, _writer_columns) == set()


def _shipment_rights(conn: Connection) -> set[tuple[str, str]]:
    """(privilege, column) pairs the MCP writer role has on shipments, plus table DELETE."""
    rights = conn.execute(
        text(
            "SELECT p, column_name FROM information_schema.columns, "
            "unnest(ARRAY['SELECT', 'INSERT', 'UPDATE']) p WHERE table_name = 'shipments' "
            "AND has_column_privilege('tp_mcp_writer', 'shipments', column_name, p)"
        )
    )
    found = {(privilege, column) for privilege, column in rights}
    if conn.execute(
        text("SELECT has_table_privilege('tp_mcp_writer', 'shipments', 'DELETE, TRUNCATE')")
    ).scalar_one():
        found.add(("DELETE", "*"))
    return found


def _insert_shipments(conn: Connection) -> None:
    """An order with its lost shipment and an undone (cancelled) reshipment."""
    order_id = conn.execute(
        text(
            "WITH c AS (INSERT INTO customers (name, email, plan, lifetime_value_paise) "
            "VALUES ('T', 't@example.com', 'basic', 0) RETURNING id) "
            "INSERT INTO orders (customer_id, items, amount_paise, status) "
            "SELECT id, '[]', 100, 'shipped' FROM c RETURNING id"
        )
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO shipments (order_id, carrier, status, is_reshipment) "
            "VALUES (:o, 'x', 'lost', false), (:o, 'x', 'cancelled', true)"
        ),
        {"o": order_id},
    )
    conn.commit()


def test_0007_adds_reshipments_with_minimal_writer_grants_and_rolls_back(
    empty_database_url: str,
) -> None:
    cfg = _alembic_config(empty_database_url)
    command.upgrade(cfg, "0006")
    assert _run_sync(empty_database_url, _shipment_rights) == set()

    command.upgrade(cfg, "0007")
    columns = {
        "id", "order_id", "carrier", "status", "last_event_at", "created_at", "is_reshipment",
    }  # fmt: skip
    assert _run_sync(empty_database_url, _shipment_rights) == {
        *(("SELECT", column) for column in columns),
        *(("INSERT", column) for column in columns - {"last_event_at"}),
        ("UPDATE", "status"),
    }
    assert _run_sync(empty_database_url, _action_columns)["error"]["nullable"] is True
    _run_sync(empty_database_url, _insert_shipments)

    command.downgrade(cfg, "0006")
    assert _run_sync(empty_database_url, _shipment_rights) == set()
    statuses = _run_sync(
        empty_database_url,
        lambda conn: conn.execute(text("SELECT status FROM shipments")).scalars().all(),
    )
    assert statuses == ["lost"]
    assert "error" not in _run_sync(empty_database_url, _action_columns)


def _customer_columns(conn: Connection) -> set[str]:
    return {col["name"] for col in inspect(conn).get_columns("customers")}


def _add_visitor(conn: Connection) -> None:
    conn.execute(
        text(
            "WITH s AS (INSERT INTO demo_sessions (token_hash, expires_at) "
            "VALUES ('h', now()) RETURNING id) "
            "INSERT INTO customers (name, email, plan, lifetime_value_paise, demo_session_id) "
            "SELECT 'V', 'v@example.com', 'basic', 0, id FROM s"
        )
    )
    conn.commit()


def _remove_visitor(conn: Connection) -> None:
    conn.execute(text("DELETE FROM customers"))
    conn.commit()


def test_0008_downgrade_is_refused_while_visitor_customers_exist(empty_database_url: str) -> None:
    cfg = _alembic_config(empty_database_url)
    command.upgrade(cfg, "0008")
    _run_sync(empty_database_url, _add_visitor)

    with pytest.raises(DBAPIError, match=r"visitor customers still exist.*app\.demo\.cleanup"):
        command.downgrade(cfg, "0007")
    # Nothing was changed: the copies can still be told apart from normal customers.
    assert "demo_session_id" in _run_sync(empty_database_url, _customer_columns)

    _run_sync(empty_database_url, _remove_visitor)
    command.downgrade(cfg, "0007")
    assert "demo_session_id" not in _run_sync(empty_database_url, _customer_columns)
    assert "demo_sessions" not in _run_sync(empty_database_url, _table_names)


def _visitor_ids(conn: Connection) -> list[Any]:
    return list(conn.execute(text("SELECT visitor_id FROM demo_sessions")).scalars())


def test_0009_makes_each_existing_session_its_own_visitor_and_rolls_back(
    empty_database_url: str,
) -> None:
    cfg = _alembic_config(empty_database_url)
    command.upgrade(cfg, "0008")

    def _add_sessions(conn: Connection) -> None:
        for token in ("a", "b"):
            conn.execute(
                text("INSERT INTO demo_sessions (token_hash, expires_at) VALUES (:t, now())"),
                {"t": token},
            )
        conn.commit()

    _run_sync(empty_database_url, _add_sessions)
    command.upgrade(cfg, "0009")
    ids = _run_sync(empty_database_url, _visitor_ids)
    assert len(set(ids)) == 2 and None not in ids

    command.downgrade(cfg, "0008")
    assert "demo_usage" not in _run_sync(empty_database_url, _table_names)
    command.upgrade(cfg, "0009")


def test_negative_order_amount_is_rejected(empty_database_url: str) -> None:
    command.upgrade(_alembic_config(empty_database_url), "head")

    def _insert(conn: Connection) -> None:
        customer_id = conn.execute(
            text(
                "INSERT INTO customers (name, email, plan, lifetime_value_paise) "
                "VALUES ('Test', 'test@example.com', 'basic', 0) RETURNING id"
            )
        ).scalar_one()
        conn.execute(
            text(
                "INSERT INTO orders (customer_id, items, amount_paise, status) "
                "VALUES (:cid, '[]'::jsonb, -100, 'paid')"
            ),
            {"cid": customer_id},
        )

    with pytest.raises(IntegrityError):
        _run_sync(empty_database_url, _insert)

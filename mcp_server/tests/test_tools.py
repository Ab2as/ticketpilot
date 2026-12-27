"""The 5 read-only MCP tools, called through an in-process MCP client against the seeded database.

Expected values come from seed.data.build_dataset(), which is what the seed wrote.
"""

import uuid
from datetime import datetime, timedelta
from typing import Any

import pytest
from mcp.client import Client
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from app.models.enums import OrderStatus, PaymentStatus, ShipmentStatus
from app.safety.evidence import DEFAULT_ORDER_LIMIT
from seed.data import ANCHOR, DemoCustomer, build_dataset
from ticketpilot_mcp import repository
from ticketpilot_mcp.schemas import GetCustomerInput

DATASET = build_dataset()
UNKNOWN_ID = "11111111-2222-4333-8444-555555555555"


pytestmark = pytest.mark.anyio


async def call_ok(client: Client, tool: str, **arguments: Any) -> dict[str, Any]:
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    assert isinstance(result.structured_content, dict)
    return result.structured_content


async def call_error(client: Client, tool: str, **arguments: Any) -> str:
    """Call a tool that must fail; return the error text. Fails the test if any data came back."""
    result = await client.call_tool(tool, arguments)
    assert result.is_error
    assert result.structured_content is None
    text: str = result.content[0].text  # type: ignore[union-attr]
    return text


def orders_of(customer_id: uuid.UUID) -> list[dict[str, Any]]:
    return [o for o in DATASET.orders if o["customer_id"] == customer_id]


def payments_of(customer_id: uuid.UUID) -> list[dict[str, Any]]:
    order_ids = {o["id"] for o in orders_of(customer_id)}
    return [p for p in DATASET.payments if p["order_id"] in order_ids]


async def first_order_id(client: Client, customer: DemoCustomer) -> str:
    data = await call_ok(client, "get_orders", customer_id=str(customer.id))
    order_id: str = data["orders"][0]["id"]
    return order_id


# --- tool registration ---


READ_TOOLS = {"get_customer", "get_orders", "get_payments", "get_shipment", "search_kb"}
RUN_WRITE_TOOLS = {"issue_refund", "reship_order", "record_risk"}
# Called by the admin API. They take the action's key and read the rest from the database.
ADMIN_WRITE_TOOLS = {"execute_approved_action": set(), "undo_action": {"requested_by"}}
WRITE_TOOLS = RUN_WRITE_TOOLS | set(ADMIN_WRITE_TOOLS)


async def test_exactly_the_read_and_write_tools_are_listed(client: Client) -> None:
    tools = (await client.list_tools()).tools

    assert {t.name for t in tools} == READ_TOOLS | WRITE_TOOLS
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is (tool.name in READ_TOOLS)
        assert ("customer_id" in tool.input_schema["required"]) is (
            tool.name not in ADMIN_WRITE_TOOLS
        )


async def test_admin_tools_take_only_the_key(client: Client) -> None:
    """No amount, decision or customer from the caller: those come from the database."""
    tools = {t.name: t for t in (await client.list_tools()).tools}

    for name, extra in ADMIN_WRITE_TOOLS.items():
        assert set(tools[name].input_schema["properties"]) == {"idempotency_key"} | extra


async def test_write_tools_are_marked_destructive_and_idempotent(client: Client) -> None:
    tools = {t.name: t for t in (await client.list_tools()).tools}

    for name in WRITE_TOOLS:
        annotations = tools[name].annotations
        assert annotations is not None
        assert annotations.destructive_hint is True
        assert annotations.idempotent_hint is True
        required = set(tools[name].input_schema["required"])
        assert "idempotency_key" in required
        assert ("run_id" in required) is (name in RUN_WRITE_TOOLS)


async def test_issue_refund_rejects_non_positive_amount(client: Client) -> None:
    await call_error(
        client,
        "issue_refund",
        customer_id=UNKNOWN_ID,
        run_id=UNKNOWN_ID,
        idempotency_key="k",
        payment_id=UNKNOWN_ID,
        amount_paise=0,
        reason="test",
        dry_run=True,
    )


# --- get_customer ---


async def test_get_customer_returns_profile_and_refund_history(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    customer = demo["many_refunds"]
    expected_refunds = [p for p in payments_of(customer.id) if p["refunded_amount_paise"] > 0]

    data = await call_ok(client, "get_customer", customer_id=str(customer.id))

    assert data["id"] == str(customer.id)
    assert data["name"] == customer.name
    assert data["email"] == customer.email
    assert data["plan"] == customer.plan.value
    assert isinstance(data["lifetime_value_paise"], int)
    assert data["refund_history"] == {
        "refunded_payments_count": 5,
        "total_refunded_paise": sum(p["refunded_amount_paise"] for p in expected_refunds),
        "refunds_last_30_days": 5,
        "reships_last_30_days": 0,
    }


async def test_get_customer_without_refunds_has_empty_history(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    data = await call_ok(client, "get_customer", customer_id=str(demo["pro_cancel"].id))

    assert data["refund_history"] == {
        "refunded_payments_count": 0,
        "total_refunded_paise": 0,
        "refunds_last_30_days": 0,
        "reships_last_30_days": 0,
    }


async def _refund_history_at(
    engine: AsyncEngine, customer: DemoCustomer, now: datetime
) -> dict[str, Any]:
    async with async_sessionmaker(engine)() as session:
        result = await repository.get_customer(
            session, GetCustomerInput(customer_id=customer.id), now=now
        )
    return result.refund_history.model_dump()


async def test_refunds_last_30_days_drops_old_refunds(
    read_only_engine: AsyncEngine, demo: dict[str, DemoCustomer]
) -> None:
    later = ANCHOR + timedelta(days=60)

    history = await _refund_history_at(read_only_engine, demo["many_refunds"], later)

    assert history["refunds_last_30_days"] == 0
    assert history["refunded_payments_count"] == 5  # lifetime count is unchanged


async def test_refunds_last_30_days_includes_a_refund_exactly_30_days_old(
    read_only_engine: AsyncEngine, demo: dict[str, DemoCustomer]
) -> None:
    customer = demo["many_refunds"]
    refund_times = sorted(p["refunded_at"] for p in payments_of(customer.id) if p["refunded_at"])
    newest = refund_times[-1]

    at_edge = await _refund_history_at(read_only_engine, customer, newest + timedelta(days=30))
    past_edge = await _refund_history_at(
        read_only_engine, customer, newest + timedelta(days=30, seconds=1)
    )

    assert at_edge["refunds_last_30_days"] == 1
    assert past_edge["refunds_last_30_days"] == 0


async def test_get_customer_unknown_id_is_an_error(client: Client) -> None:
    assert "customer not found" in await call_error(client, "get_customer", customer_id=UNKNOWN_ID)


async def test_get_customer_rejects_malformed_id(client: Client) -> None:
    error = await call_error(client, "get_customer", customer_id="not-a-uuid")

    assert "validation error" in error


# --- get_orders ---


async def test_get_orders_returns_only_this_customers_orders_newest_first(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    customer = demo["many_refunds"]
    expected = sorted(orders_of(customer.id), key=lambda o: o["created_at"], reverse=True)

    data = await call_ok(client, "get_orders", customer_id=str(customer.id))

    assert [o["id"] for o in data["orders"]] == [str(o["id"]) for o in expected]
    first, want = data["orders"][0], expected[0]
    assert first["status"] == OrderStatus.RETURNED.value
    assert first["amount_paise"] == want["amount_paise"]
    assert first["items"] == want["items"]


@pytest.mark.parametrize(
    ("key", "status"),
    [("lost_package", ShipmentStatus.LOST), ("delayed_shipment", ShipmentStatus.DELAYED)],
)
async def test_get_orders_shows_the_shipment_status(
    client: Client, demo: dict[str, DemoCustomer], key: str, status: ShipmentStatus
) -> None:
    data = await call_ok(client, "get_orders", customer_id=str(demo[key].id))

    [order] = data["orders"]
    assert (order["status"], order["shipment_status"]) == ("shipped", status.value)


async def test_get_orders_gives_each_order_its_own_shipment_status(client: Client) -> None:
    by_order = {str(s["order_id"]): s["status"] for s in DATASET.shipments}
    unshipped = next(o for o in DATASET.orders if o["status"] == OrderStatus.PAID.value)
    owners = {o["customer_id"] for o in DATASET.orders[:40]} | {unshipped["customer_id"]}

    seen = {}
    for customer_id in owners:
        data = await call_ok(client, "get_orders", customer_id=str(customer_id), limit=50)
        seen |= {o["id"]: o["shipment_status"] for o in data["orders"]}

    assert seen == {order_id: by_order.get(order_id) for order_id in seen}
    assert seen[str(unshipped["id"])] is None


async def test_get_orders_default_limit_matches_the_evidence_rule(
    client: Client,
) -> None:
    [tool] = [t for t in (await client.list_tools()).tools if t.name == "get_orders"]

    assert tool.input_schema["properties"]["limit"]["default"] == DEFAULT_ORDER_LIMIT


async def test_get_orders_respects_limit(client: Client, demo: dict[str, DemoCustomer]) -> None:
    data = await call_ok(client, "get_orders", customer_id=str(demo["many_refunds"].id), limit=2)

    assert len(data["orders"]) == 2


@pytest.mark.parametrize("tool", ["orders", "payments"])
@pytest.mark.parametrize(("limit", "has_more"), [(5, True), (6, False), (7, False)])
async def test_a_list_says_when_older_ones_were_left_out(
    client: Client, demo: dict[str, DemoCustomer], tool: str, limit: int, has_more: bool
) -> None:
    """This customer has six orders with one payment each; only the oldest is not refunded."""
    customer_id = str(demo["many_refunds"].id)

    data = await call_ok(client, f"get_{tool}", customer_id=customer_id, limit=limit)

    assert len(data[tool]) == min(limit, 6)
    assert data["has_more"] is has_more
    # Long results are cut at the end before the model reads them.
    assert list(data).index("has_more") < list(data).index(tool)


async def test_get_payments_has_more_is_about_the_order_asked_for(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    customer = demo["many_refunds"]
    order_id = await first_order_id(client, customer)

    data = await call_ok(
        client, "get_payments", customer_id=str(customer.id), order_id=order_id, limit=1
    )

    assert data["has_more"] is False


@pytest.mark.parametrize("limit", [0, 51])
async def test_get_orders_rejects_out_of_range_limit(
    client: Client, demo: dict[str, DemoCustomer], limit: int
) -> None:
    error = await call_error(
        client, "get_orders", customer_id=str(demo["pro_cancel"].id), limit=limit
    )

    assert "validation error" in error


async def test_get_orders_unknown_customer_is_an_error(client: Client) -> None:
    assert "customer not found" in await call_error(client, "get_orders", customer_id=UNKNOWN_ID)


# --- get_payments ---


async def test_get_payments_flags_duplicate_charges(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    data = await call_ok(client, "get_payments", customer_id=str(demo["duplicate_charge"].id))

    payments = data["payments"]
    assert len(payments) == 2
    assert payments[0]["order_id"] == payments[1]["order_id"]
    assert payments[0]["amount_paise"] == payments[1]["amount_paise"]
    assert all(p["possible_duplicate"] for p in payments)


async def test_get_payments_single_charge_is_not_a_duplicate(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    data = await call_ok(client, "get_payments", customer_id=str(demo["pro_cancel"].id))

    assert len(data["payments"]) == 1
    assert data["payments"][0]["possible_duplicate"] is False


async def test_get_payments_shows_refunds_in_paise(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    customer = demo["many_refunds"]
    expected = {str(p["id"]): p for p in payments_of(customer.id)}

    data = await call_ok(client, "get_payments", customer_id=str(customer.id))

    assert {p["id"] for p in data["payments"]} == set(expected)
    # Five refunded returns plus one still refundable order (the risk-scoring demo).
    assert sorted(p["status"] for p in data["payments"]) == sorted(
        [PaymentStatus.REFUNDED.value] * 5 + [PaymentStatus.SUCCEEDED.value]
    )
    for p in data["payments"]:
        assert p["status"] == expected[p["id"]]["status"]
        assert p["refunded_amount_paise"] == expected[p["id"]]["refunded_amount_paise"]
        assert p["amount_paise"] == expected[p["id"]]["amount_paise"]
        assert p["possible_duplicate"] is False


async def test_get_payments_filters_by_order(client: Client, demo: dict[str, DemoCustomer]) -> None:
    customer = demo["many_refunds"]
    order_id = await first_order_id(client, customer)

    data = await call_ok(client, "get_payments", customer_id=str(customer.id), order_id=order_id)

    assert [p["order_id"] for p in data["payments"]] == [order_id]


async def test_get_payments_never_includes_other_customers(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    customer = demo["duplicate_charge"]
    own_orders = {str(o["id"]) for o in orders_of(customer.id)}

    data = await call_ok(client, "get_payments", customer_id=str(customer.id))

    assert {p["order_id"] for p in data["payments"]} <= own_orders


async def test_get_payments_for_another_customers_order_is_an_error(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    other_order = await first_order_id(client, demo["high_value_refund"])

    error = await call_error(
        client,
        "get_payments",
        customer_id=str(demo["duplicate_charge"].id),
        order_id=other_order,
    )

    assert "order not found" in error


async def test_get_payments_unknown_customer_is_an_error(client: Client) -> None:
    assert "customer not found" in await call_error(client, "get_payments", customer_id=UNKNOWN_ID)


# --- get_shipment ---


async def test_get_shipment_returns_delayed_status(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    customer = demo["delayed_shipment"]
    order_id = await first_order_id(client, customer)
    expected = next(s for s in DATASET.shipments if str(s["order_id"]) == order_id)

    data = await call_ok(client, "get_shipment", customer_id=str(customer.id), order_id=order_id)

    assert data["order_id"] == order_id
    assert data["status"] == ShipmentStatus.DELAYED.value
    assert data["carrier"] == expected["carrier"]
    assert data["last_event_at"] is not None


async def test_get_shipment_returns_lost_status(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    customer = demo["lost_package"]
    order_id = await first_order_id(client, customer)

    data = await call_ok(client, "get_shipment", customer_id=str(customer.id), order_id=order_id)

    assert data["status"] == ShipmentStatus.LOST.value


async def test_get_shipment_for_another_customers_order_is_an_error(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    other_order = await first_order_id(client, demo["lost_package"])

    error = await call_error(
        client,
        "get_shipment",
        customer_id=str(demo["delayed_shipment"].id),
        order_id=other_order,
    )

    assert "order not found" in error


async def test_get_shipment_cross_customer_error_matches_unknown_order(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    """A caller must not be able to tell 'exists but not yours' from 'does not exist'."""
    customer_id = str(demo["delayed_shipment"].id)
    other_order = await first_order_id(client, demo["lost_package"])

    cross = await call_error(client, "get_shipment", customer_id=customer_id, order_id=other_order)
    unknown = await call_error(client, "get_shipment", customer_id=customer_id, order_id=UNKNOWN_ID)

    assert cross == unknown


async def test_get_shipment_for_unshipped_order_is_an_error(client: Client) -> None:
    order = next(o for o in DATASET.orders if o["status"] == OrderStatus.PAID.value)

    error = await call_error(
        client, "get_shipment", customer_id=str(order["customer_id"]), order_id=str(order["id"])
    )

    assert "no shipment" in error


# --- search_kb ---


async def test_search_kb_finds_the_matching_article(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    data = await call_ok(
        client,
        "search_kb",
        customer_id=str(demo["duplicate_charge"].id),
        query="I was charged twice for my order",
    )

    assert data["results"][0]["source"] == "help/duplicate-charges"
    assert "charged twice" in data["results"][0]["text"]


async def test_search_kb_ranks_results_by_score(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    data = await call_ok(
        client,
        "search_kb",
        customer_id=str(demo["lost_package"].id),
        query="my package was lost by the courier",
    )

    sources = [r["source"] for r in data["results"]]
    scores = [r["score"] for r in data["results"]]
    assert "help/lost-package" in sources[:3]
    assert scores == sorted(scores, reverse=True)


async def test_search_kb_respects_k(client: Client, demo: dict[str, DemoCustomer]) -> None:
    data = await call_ok(
        client, "search_kb", customer_id=str(demo["pro_cancel"].id), query="refund", k=2
    )

    assert len(data["results"]) == 2


async def test_search_kb_with_no_match_returns_empty_list(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    data = await call_ok(
        client, "search_kb", customer_id=str(demo["pro_cancel"].id), query="xylophone zebra"
    )

    assert data["results"] == []


async def test_search_kb_handles_query_syntax_characters(
    client: Client, demo: dict[str, DemoCustomer]
) -> None:
    data = await call_ok(
        client, "search_kb", customer_id=str(demo["pro_cancel"].id), query="refund & | ! ( ' :*"
    )

    assert data["results"]


@pytest.mark.parametrize(
    "arguments",
    [{"query": ""}, {"query": "   "}, {"query": "refund", "k": 0}, {"query": "refund", "k": 11}],
)
async def test_search_kb_rejects_invalid_input(
    client: Client, demo: dict[str, DemoCustomer], arguments: dict[str, Any]
) -> None:
    error = await call_error(
        client, "search_kb", customer_id=str(demo["pro_cancel"].id), **arguments
    )

    assert "validation error" in error


async def test_search_kb_unknown_customer_is_an_error(client: Client) -> None:
    error = await call_error(client, "search_kb", customer_id=UNKNOWN_ID, query="refund")

    assert "customer not found" in error

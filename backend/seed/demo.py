"""One visitor's private copy of the demo customers, taken from the seed dataset."""

import secrets
import uuid
from dataclasses import dataclass
from functools import cache

from seed.data import DEMO_CUSTOMERS, Row, build_dataset


@dataclass(frozen=True)
class DemoCopy:
    """Rows to insert, in this order. customers are in the order of DEMO_CUSTOMERS."""

    customers: list[Row]
    orders: list[Row]
    payments: list[Row]
    shipments: list[Row]


@cache
def _template() -> DemoCopy:
    data = build_dataset()
    by_id = {c["id"]: c for c in data.customers}
    customers = [by_id[demo.id] for demo in DEMO_CUSTOMERS]
    orders = [o for o in data.orders if o["customer_id"] in {c["id"] for c in customers}]
    order_ids = {o["id"] for o in orders}
    return DemoCopy(
        customers=customers,
        orders=orders,
        payments=[p for p in data.payments if p["order_id"] in order_ids],
        shipments=[s for s in data.shipments if s["order_id"] in order_ids],
    )


def demo_copy(demo_session_id: uuid.UUID) -> DemoCopy:
    """The seeded demo rows with new ids, emails and payment references, all else unchanged."""
    template = _template()
    customer_ids = {c["id"]: uuid.uuid4() for c in template.customers}
    order_ids = {o["id"]: uuid.uuid4() for o in template.orders}
    suffix = secrets.token_hex(8)

    def email(seeded: str) -> str:
        name, domain = seeded.split("@")
        return f"{name}+{suffix}@{domain}"

    return DemoCopy(
        customers=[
            {
                **c,
                "id": customer_ids[c["id"]],
                "email": email(c["email"]),
                "demo_session_id": demo_session_id,
            }
            for c in template.customers
        ],
        orders=[
            {**o, "id": order_ids[o["id"]], "customer_id": customer_ids[o["customer_id"]]}
            for o in template.orders
        ],
        payments=[
            {
                **p,
                "id": uuid.uuid4(),
                "order_id": order_ids[p["order_id"]],
                "gateway_ref": f"pay_{secrets.token_hex(8)}",
            }
            for p in template.payments
        ],
        shipments=[
            {**s, "id": uuid.uuid4(), "order_id": order_ids[s["order_id"]]}
            for s in template.shipments
        ],
    )

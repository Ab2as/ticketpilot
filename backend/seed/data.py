"""Builds the seed dataset as plain row dicts, with no database access.

Every value (IDs and timestamps included) comes from one seeded RNG, one seeded Faker and a
fixed anchor time, so build_dataset() returns identical data on every call. All data is fake.
Money is integer paise.
"""

import random
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from faker import Faker

from app.models.enums import (
    CustomerPlan,
    OrderStatus,
    PaymentStatus,
    ShipmentStatus,
    TicketCategory,
    TicketPriority,
    TicketStatus,
)
from seed.content import HELP_ARTICLES, TICKET_TEMPLATES

SEED = 42
# "Now" for the seed. Relative times (delays, ages) are measured from here.
ANCHOR = datetime(2026, 12, 1, tzinfo=UTC)

CUSTOMER_COUNT = 200
ORDER_COUNT = 600
DUPLICATE_CHARGE_COUNT = 30
DELAYED_SHIPMENT_COUNT = 25
TICKET_COUNT = 150

Row = dict[str, Any]


@dataclass(frozen=True)
class DemoCustomer:
    key: str
    id: uuid.UUID
    email: str
    name: str
    plan: CustomerPlan
    scenario: str


def _demo(n: int, key: str, name: str, plan: CustomerPlan, scenario: str) -> DemoCustomer:
    return DemoCustomer(
        key=key,
        id=uuid.UUID(f"00000000-0000-4000-8000-{n:012d}"),
        email=f"demo{n}@example.com",
        name=name,
        plan=plan,
        scenario=scenario,
    )


DEMO_CUSTOMERS: tuple[DemoCustomer, ...] = (
    _demo(
        1,
        "duplicate_charge",
        "Asha Demo",
        CustomerPlan.BASIC,
        "billing_issue: charged twice for one order, refund the duplicate",
    ),
    _demo(
        2,
        "delayed_shipment",
        "Rohan Demo",
        CustomerPlan.FREE,
        "delivery_issue: shipment stuck in 'delayed'",
    ),
    _demo(
        3,
        "pro_cancel",
        "Meera Demo",
        CustomerPlan.PRO,
        "plan_change: Pro customer who wants to cancel",
    ),
    _demo(
        4,
        "locked_out",
        "Vikram Demo",
        CustomerPlan.BASIC,
        "account_access: locked out of the account",
    ),
    _demo(
        5,
        "many_refunds",
        "Kabir Demo",
        CustomerPlan.BASIC,
        "billing_issue (high risk): five orders already refunded",
    ),
    _demo(
        6,
        "lost_package",
        "Priya Demo",
        CustomerPlan.PRO,
        "delivery_issue: package marked lost by the carrier, reship",
    ),
    _demo(
        7,
        "upgrade_to_pro",
        "Arjun Demo",
        CustomerPlan.FREE,
        "plan_change: Free customer who wants to upgrade to Pro",
    ),
    _demo(
        8,
        "high_value_refund",
        "Neha Demo",
        CustomerPlan.PRO,
        "escalation: faulty order over Rs 1.5 lakh, refund needs approval",
    ),
)

# (sku, name, unit price in paise)
_PRODUCTS: tuple[tuple[str, str, int], ...] = (
    ("TSHIRT-01", "Cotton T-shirt", 59_900),
    ("JEANS-02", "Slim-fit jeans", 1_49_900),
    ("JACKET-03", "Rain jacket", 2_99_900),
    ("SHOES-04", "Running shoes", 3_49_900),
    ("BOTTLE-05", "Steel water bottle", 69_900),
    ("BAG-06", "Laptop backpack", 1_99_900),
    ("PHONES-07", "Wireless headphones", 4_99_900),
    ("WATCH-08", "Fitness band", 2_49_900),
    ("MUG-09", "Ceramic mug set", 79_900),
    ("LAMP-10", "Desk lamp", 1_29_900),
    ("KETTLE-11", "Electric kettle", 1_79_900),
    ("SPEAKER-12", "Bluetooth speaker", 3_99_900),
)
_HIGH_VALUE_PRODUCT = ("LAPTOP-99", "Pro laptop 16 inch", 1_84_99_900)
_CARRIERS = ("BlueDart", "Delhivery", "Ekart", "XpressBees")

# Statuses where the money was taken and not given back.
_PAID_PAYMENT_STATUSES = {PaymentStatus.SUCCEEDED, PaymentStatus.PARTIALLY_REFUNDED}


@dataclass(frozen=True)
class SeedDataset:
    customers: list[Row]
    orders: list[Row]
    payments: list[Row]
    shipments: list[Row]
    tickets: list[Row]
    kb_chunks: list[Row]


class _Builder:
    def __init__(self) -> None:
        self.rng = random.Random(SEED)  # noqa: S311  # reproducible fake data, not security
        # Refund times use their own stream so adding them did not change any other seeded value.
        self.refund_rng = random.Random(SEED + 1)  # noqa: S311
        self.fake = Faker("en_IN")
        self.fake.seed_instance(SEED)
        self.customers: list[Row] = []
        self.orders: list[Row] = []
        self.payments: list[Row] = []
        self.shipments: list[Row] = []
        self.tickets: list[Row] = []
        self._payment_by_order: dict[uuid.UUID, Row] = {}

    # --- small helpers ---

    def new_id(self) -> uuid.UUID:
        return uuid.UUID(int=self.rng.getrandbits(128), version=4)

    def ago(self, min_days: int, max_days: int) -> datetime:
        return ANCHOR - timedelta(seconds=self.rng.randint(min_days * 86_400, max_days * 86_400))

    def gateway_ref(self) -> str:
        return f"pay_{self.rng.getrandbits(64):016x}"

    def items(self, catalog: tuple[tuple[str, str, int], ...]) -> list[Row]:
        picked = self.rng.sample(catalog, k=min(len(catalog), self.rng.randint(1, 3)))
        return [
            {
                "sku": sku,
                "name": name,
                "quantity": self.rng.randint(1, 2),
                "unit_price_paise": price,
            }
            for sku, name, price in picked
        ]

    # --- customers ---

    def add_customers(self) -> None:
        for demo in DEMO_CUSTOMERS:
            self.customers.append(self._customer_row(demo.id, demo.name, demo.email, demo.plan))
        plans = list(CustomerPlan)
        for n in range(CUSTOMER_COUNT - len(DEMO_CUSTOMERS)):
            name = f"{self.fake.first_name()} {self.fake.last_name()}"
            email = f"{name.lower().replace(' ', '.')}.{n:03d}@example.net"
            plan = self.rng.choices(plans, weights=[50, 30, 20])[0]
            self.customers.append(self._customer_row(self.new_id(), name, email, plan))

    def _customer_row(self, cid: uuid.UUID, name: str, email: str, plan: CustomerPlan) -> Row:
        return {
            "id": cid,
            "name": name,
            "email": email,
            "plan": plan.value,
            "lifetime_value_paise": 0,  # filled in after payments exist
            "created_at": self.ago(520, 900),
        }

    # --- orders, payments, shipments ---

    def add_order(
        self,
        customer_id: uuid.UUID,
        status: OrderStatus,
        created_at: datetime,
        *,
        shipment_status: ShipmentStatus | None = None,
        catalog: tuple[tuple[str, str, int], ...] = _PRODUCTS,
        refunded_at: datetime | None = None,
    ) -> Row:
        items = self.items(catalog)
        amount = sum(item["unit_price_paise"] * item["quantity"] for item in items)
        shipped = status in {OrderStatus.SHIPPED, OrderStatus.DELIVERED, OrderStatus.RETURNED}
        shipped_at = created_at + timedelta(days=1) if shipped else None
        order: Row = {
            "id": self.new_id(),
            "customer_id": customer_id,
            "items": items,
            "amount_paise": amount,
            "status": status.value,
            "shipped_at": shipped_at,
            "created_at": created_at,
        }
        self.orders.append(order)
        self._add_payment(order, status, refunded_at)
        if shipped_at is not None:
            self._add_shipment(order, status, shipped_at, shipment_status)
        return order

    def _add_payment(self, order: Row, status: OrderStatus, refunded_at: datetime | None) -> None:
        if status == OrderStatus.PENDING:
            pay_status, refunded = PaymentStatus.PENDING, 0
        elif status in {OrderStatus.CANCELLED, OrderStatus.RETURNED}:
            pay_status, refunded = PaymentStatus.REFUNDED, order["amount_paise"]
        else:
            pay_status, refunded = PaymentStatus.SUCCEEDED, 0
        created_at = order["created_at"] + timedelta(minutes=1)
        if refunded == 0:
            refunded_at = None
        elif refunded_at is None:
            days_later = timedelta(days=self.refund_rng.randint(1, 10))
            refunded_at = min(created_at + days_later, ANCHOR)
        payment: Row = {
            "id": self.new_id(),
            "order_id": order["id"],
            "amount_paise": order["amount_paise"],
            "status": pay_status.value,
            "gateway_ref": self.gateway_ref(),
            "refunded_amount_paise": refunded,
            "refunded_at": refunded_at,
            "created_at": created_at,
        }
        self.payments.append(payment)
        self._payment_by_order[order["id"]] = payment

    def _add_shipment(
        self,
        order: Row,
        status: OrderStatus,
        shipped_at: datetime,
        shipment_status: ShipmentStatus | None,
    ) -> None:
        if shipment_status is None:
            shipment_status = {
                OrderStatus.DELIVERED: ShipmentStatus.DELIVERED,
                OrderStatus.RETURNED: ShipmentStatus.RETURNED,
            }.get(status, ShipmentStatus.IN_TRANSIT)
        if shipment_status == ShipmentStatus.DELAYED:
            # No tracking update for 5 to 9 days.
            last_event_at = ANCHOR - timedelta(days=self.rng.randint(5, 9))
        elif shipment_status in {ShipmentStatus.DELIVERED, ShipmentStatus.RETURNED}:
            last_event_at = shipped_at + timedelta(days=self.rng.randint(2, 6))
        else:
            last_event_at = shipped_at + timedelta(hours=self.rng.randint(2, 30))
        self.shipments.append(
            {
                "id": self.new_id(),
                "order_id": order["id"],
                "carrier": self.rng.choice(_CARRIERS),
                "status": shipment_status.value,
                "last_event_at": last_event_at,
                "created_at": shipped_at,
            }
        )

    def add_duplicate_charge(self, order: Row) -> None:
        original = self._payment_by_order[order["id"]]
        self.payments.append(
            {
                **original,
                "id": self.new_id(),
                "gateway_ref": self.gateway_ref(),
                "created_at": original["created_at"] + timedelta(seconds=self.rng.randint(5, 90)),
            }
        )

    def add_demo_orders(self) -> None:
        demo = {d.key: d.id for d in DEMO_CUSTOMERS}
        delivered = OrderStatus.DELIVERED
        dup = self.add_order(demo["duplicate_charge"], delivered, self.ago(6, 12))
        self.add_duplicate_charge(dup)
        self.add_order(
            demo["delayed_shipment"],
            OrderStatus.SHIPPED,
            self.ago(15, 20),
            shipment_status=ShipmentStatus.DELAYED,
        )
        self.add_order(demo["pro_cancel"], delivered, self.ago(30, 60))
        self.add_order(demo["locked_out"], delivered, self.ago(30, 60))
        # Five returns all refunded in the 30 days before ANCHOR: the "many recent refunds" case.
        for _ in range(5):
            refunded_at = ANCHOR - timedelta(days=self.refund_rng.randint(2, 25))
            self.add_order(
                demo["many_refunds"],
                OrderStatus.RETURNED,
                self.ago(30, 60),
                refunded_at=refunded_at,
            )
        # One older, still refundable order, so a demo5 refund reaches risk scoring (high risk
        # from the five recent refunds) instead of failing the dry run. Older than the returns,
        # so the newest order is still a returned one.
        self.add_order(demo["many_refunds"], OrderStatus.DELIVERED, self.ago(61, 90))
        self.add_order(
            demo["lost_package"],
            OrderStatus.SHIPPED,
            self.ago(12, 18),
            shipment_status=ShipmentStatus.LOST,
        )
        self.add_order(demo["upgrade_to_pro"], delivered, self.ago(30, 60))
        self.add_order(
            demo["high_value_refund"],
            delivered,
            self.ago(8, 14),
            catalog=(_HIGH_VALUE_PRODUCT,),
        )

    def add_random_orders(self) -> None:
        demo_order_count = len(self.orders)
        random_count = ORDER_COUNT - demo_order_count
        delayed = DELAYED_SHIPMENT_COUNT - 1  # one delayed shipment belongs to a demo customer
        # (order status, shipment status, min age days, max age days, count)
        plan: list[tuple[OrderStatus, ShipmentStatus | None, int, int, int]] = [
            (OrderStatus.SHIPPED, ShipmentStatus.DELAYED, 14, 25, delayed),
            (OrderStatus.SHIPPED, ShipmentStatus.IN_TRANSIT, 2, 5, 76),
            (OrderStatus.SHIPPED, ShipmentStatus.OUT_FOR_DELIVERY, 2, 4, 20),
            (OrderStatus.PAID, None, 0, 1, 40),
            (OrderStatus.PENDING, None, 0, 1, 24),
            (OrderStatus.CANCELLED, None, 10, 300, 24),
            (OrderStatus.RETURNED, None, 40, 400, 30),
        ]
        delivered_count = random_count - sum(row[4] for row in plan)
        plan.append((OrderStatus.DELIVERED, None, 10, 500, delivered_count))
        slots = [
            (status, ship, lo, hi) for status, ship, lo, hi, count in plan for _ in range(count)
        ]
        self.rng.shuffle(slots)

        demo_ids = {d.id for d in DEMO_CUSTOMERS}
        regular = [c["id"] for c in self.customers if c["id"] not in demo_ids]
        for status, ship, lo, hi in slots:
            self.add_order(self.rng.choice(regular), status, self.ago(lo, hi), shipment_status=ship)

        random_orders = self.orders[demo_order_count:]
        chargeable = [
            o
            for o in random_orders
            if self._payment_by_order[o["id"]]["status"] == PaymentStatus.SUCCEEDED
        ]
        for order in self.rng.sample(chargeable, DUPLICATE_CHARGE_COUNT - 1):
            self.add_duplicate_charge(order)

    def fill_lifetime_values(self) -> None:
        customer_of = {o["id"]: o["customer_id"] for o in self.orders}
        totals: dict[uuid.UUID, int] = {}
        for p in self.payments:
            if p["status"] in _PAID_PAYMENT_STATUSES:
                cid = customer_of[p["order_id"]]
                totals[cid] = totals.get(cid, 0) + p["amount_paise"] - p["refunded_amount_paise"]
        for customer in self.customers:
            customer["lifetime_value_paise"] = totals.get(customer["id"], 0)

    # --- tickets and help articles ---

    def add_tickets(self) -> None:
        demo_ids = {d.id for d in DEMO_CUSTOMERS}
        names = {c["id"]: c["name"] for c in self.customers}
        # Old enough that a ticket and its resolution both fall before ANCHOR.
        eligible = [
            o
            for o in self.orders
            if o["customer_id"] not in demo_ids and o["created_at"] <= ANCHOR - timedelta(days=5)
        ]
        categories = list(TicketCategory)
        for _ in range(TICKET_COUNT):
            order = self.rng.choice(eligible)
            category = self.rng.choice(categories)
            subject, body = self.rng.choice(TICKET_TEMPLATES[category])
            fields = {
                "order_ref": order["id"].hex[:8].upper(),
                "first_name": names[order["customer_id"]].split()[0],
            }
            created_at = order["created_at"] + timedelta(hours=self.rng.randint(2, 48))
            priorities = (
                [TicketPriority.HIGH, TicketPriority.URGENT]
                if category == TicketCategory.ESCALATION
                else list(TicketPriority)
            )
            self.tickets.append(
                {
                    "id": self.new_id(),
                    "customer_id": order["customer_id"],
                    "subject": subject.format(**fields),
                    "body": body.format(**fields),
                    "category": category.value,
                    "status": TicketStatus.RESOLVED.value,
                    "priority": self.rng.choice(priorities).value,
                    "resolved_at": created_at + timedelta(hours=self.rng.randint(1, 48)),
                    "created_at": created_at,
                }
            )

    def kb_chunks(self) -> list[Row]:
        return [
            {
                "id": self.new_id(),
                "source": f"help/{slug}",
                "text": f"{title}\n\n{body}",
                "embedding": None,  # filled in later by the embedding job
                "created_at": ANCHOR - timedelta(days=60),
            }
            for slug, title, body in HELP_ARTICLES
        ]


def build_dataset() -> SeedDataset:
    """Return the full seed dataset. Same output on every call."""
    b = _Builder()
    b.add_customers()
    b.add_demo_orders()
    b.add_random_orders()
    b.fill_lifetime_values()
    b.add_tickets()
    return SeedDataset(
        customers=b.customers,
        orders=b.orders,
        payments=b.payments,
        shipments=b.shipments,
        tickets=b.tickets,
        kb_chunks=b.kb_chunks(),
    )

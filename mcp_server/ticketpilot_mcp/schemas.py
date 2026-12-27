"""Pydantic inputs and outputs of the MCP tools. Money is always integer paise."""

import uuid
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.models.enums import CustomerPlan, OrderStatus, PaymentStatus, ShipmentStatus

# Field types shared by the input models and the tool signatures in server.py.
CustomerId = Annotated[
    uuid.UUID,
    Field(description="ID of the customer who owns the ticket. Only their data is returned."),
]
OrderId = Annotated[uuid.UUID, Field(description="ID of one of this customer's orders.")]
OrderLimit = Annotated[int, Field(ge=1, le=50, description="Most recent orders to return.")]
PaymentLimit = Annotated[int, Field(ge=1, le=100, description="Most recent payments to return.")]
KbQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=500),
    Field(description="What to look up in the help articles and past resolutions."),
]
KbTopK = Annotated[int, Field(ge=1, le=10, description="Number of results to return.")]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    customer_id: CustomerId


class GetCustomerInput(_Input):
    pass


class GetOrdersInput(_Input):
    limit: OrderLimit = 10


class GetPaymentsInput(_Input):
    order_id: OrderId | None = None
    limit: PaymentLimit = 50


class GetShipmentInput(_Input):
    order_id: OrderId


class SearchKbInput(_Input):
    query: KbQuery
    k: KbTopK = 5


class RefundHistory(BaseModel):
    refunded_payments_count: int
    total_refunded_paise: int
    # Refunds whose refunded_at is within the 30 days before the server's clock (inclusive).
    refunds_last_30_days: int
    # Orders sent again in the same window, undone ones left out.
    reships_last_30_days: int


class CustomerOut(BaseModel):
    id: uuid.UUID
    name: str
    email: str
    plan: CustomerPlan
    lifetime_value_paise: int
    created_at: datetime
    refund_history: RefundHistory


class OrderItem(BaseModel):
    sku: str
    name: str
    quantity: int
    unit_price_paise: int


class OrderOut(BaseModel):
    id: uuid.UUID
    status: OrderStatus
    amount_paise: int
    items: list[OrderItem]
    created_at: datetime
    shipped_at: datetime | None
    # status stays "shipped" when the parcel is lost; this says what happened to it.
    shipment_status: ShipmentStatus | None = Field(
        description="Status of the order's latest shipment, null if it has none."
    )
    fully_refunded: bool = Field(
        description="Everything the customer paid for the order was returned. False after a "
        "partial refund or when only a duplicate charge was returned."
    )


class OrdersOut(BaseModel):
    customer_id: uuid.UUID
    # Before the list: the agent cuts long results at the end.
    has_more: bool = Field(description="Older orders exist that limit left out.")
    orders: list[OrderOut]


class PaymentOut(BaseModel):
    id: uuid.UUID
    order_id: uuid.UUID
    amount_paise: int
    refunded_amount_paise: int
    status: PaymentStatus
    gateway_ref: str
    created_at: datetime
    possible_duplicate: bool = Field(
        description="Another successful charge exists for the same order and amount."
    )


class PaymentsOut(BaseModel):
    customer_id: uuid.UUID
    has_more: bool = Field(description="Older payments exist that limit left out.")
    payments: list[PaymentOut]


class ShipmentOut(BaseModel):
    id: uuid.UUID
    order_id: uuid.UUID
    carrier: str
    status: ShipmentStatus
    last_event_at: datetime | None
    created_at: datetime
    is_reshipment: bool = Field(description="A replacement for an earlier shipment.")


class KbResult(BaseModel):
    id: uuid.UUID
    source: str
    text: str
    score: float


class KbSearchOut(BaseModel):
    results: list[KbResult]

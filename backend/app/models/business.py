"""The fake business backend: customers, orders, payments and shipments.

All money columns are integer paise.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, CheckConstraint, DateTime, ForeignKey, Index, String, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.models.common import CreatedAtMixin, UUIDPrimaryKeyMixin, enum_check, non_negative
from app.models.enums import CustomerPlan, OrderStatus, PaymentStatus, ShipmentStatus


class Customer(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "customers"
    __table_args__ = (
        non_negative("lifetime_value_paise"),
        enum_check("plan", CustomerPlan),
    )

    name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str] = mapped_column(String(320), unique=True)
    plan: Mapped[str] = mapped_column(String(32))
    lifetime_value_paise: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    # Set only on a visitor's copy of a demo customer (app/demo/). It decides who may see the
    # customer and what cleanup deletes.
    demo_session_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("demo_sessions.id", ondelete="RESTRICT"), index=True
    )


class Order(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "orders"
    __table_args__ = (
        non_negative("amount_paise"),
        enum_check("status", OrderStatus),
    )

    customer_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"), index=True
    )
    items: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    amount_paise: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(32))
    shipped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Payment(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "payments"
    __table_args__ = (
        non_negative("amount_paise"),
        non_negative("refunded_amount_paise"),
        CheckConstraint("refunded_amount_paise <= amount_paise", name="refund_within_amount"),
        enum_check("status", PaymentStatus),
    )

    order_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("orders.id", ondelete="RESTRICT"), index=True
    )
    amount_paise: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(32))
    gateway_ref: Mapped[str] = mapped_column(String(64), index=True)
    refunded_amount_paise: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    refunded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Shipment(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "shipments"
    __table_args__ = (
        enum_check("status", ShipmentStatus),
        # One active reshipment per order; undone (cancelled) ones do not count.
        Index(
            "uq_shipments_active_reshipment",
            "order_id",
            unique=True,
            postgresql_where=text("is_reshipment AND status <> 'cancelled'"),
        ),
    )

    order_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("orders.id", ondelete="RESTRICT"), index=True
    )
    carrier: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    last_event_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    is_reshipment: Mapped[bool] = mapped_column(server_default=text("false"))

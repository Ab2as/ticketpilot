"""Allowed values for status-like columns. Stored as VARCHAR with CHECK constraints."""

from enum import StrEnum


class CustomerPlan(StrEnum):
    FREE = "free"
    BASIC = "basic"
    PRO = "pro"


class TicketCategory(StrEnum):
    BILLING_ISSUE = "billing_issue"
    DELIVERY_ISSUE = "delivery_issue"
    PLAN_CHANGE = "plan_change"
    ACCOUNT_ACCESS = "account_access"
    PRODUCT_QUESTION = "product_question"
    ESCALATION = "escalation"


class OrderStatus(StrEnum):
    PENDING = "pending"
    PAID = "paid"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"
    RETURNED = "returned"


class PaymentStatus(StrEnum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PARTIALLY_REFUNDED = "partially_refunded"
    REFUNDED = "refunded"


class ShipmentStatus(StrEnum):
    LABEL_CREATED = "label_created"
    IN_TRANSIT = "in_transit"
    DELAYED = "delayed"
    OUT_FOR_DELIVERY = "out_for_delivery"
    DELIVERED = "delivered"
    LOST = "lost"
    RETURNED = "returned"
    # A reshipment that was undone before it left.
    CANCELLED = "cancelled"


class TicketStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    AWAITING_APPROVAL = "awaiting_approval"
    RESOLVED = "resolved"
    ESCALATED = "escalated"
    CLOSED = "closed"


class TicketPriority(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class ActionStatus(StrEnum):
    PROPOSED = "proposed"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"
    FAILED = "failed"
    UNDONE = "undone"
    # Risk score too high to run or to ask approval for; handed to a person.
    BLOCKED = "blocked"


class ApprovalDecision(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    EDITED = "edited"


class EvalCaseSource(StrEnum):
    SEED = "seed"
    FROM_CORRECTION = "from_correction"


class DemoUsageKind(StrEnum):
    START = "start"
    TICKET = "ticket"

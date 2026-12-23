"""Admin endpoints: list held refunds, approve, reject, and undo.

Every route needs `Authorization: Bearer <ADMIN_API_TOKEN>` (app/core/admin_auth.py). One
shared token proves that the caller is an admin, not which one.
"""

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.security import HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.agents.approvals import (
    ActionNotFoundError,
    ActionOutcome,
    ApprovalService,
    DecisionConflictError,
    ExecutionUnavailableError,
    InvalidEditError,
    PendingAction,
)
from app.core.admin_auth import AdminRoute

router = APIRouter(
    prefix="/admin/actions",
    tags=["admin"],
    route_class=AdminRoute,
    # Documents the scheme in OpenAPI only; AdminRoute does the check.
    dependencies=[Depends(HTTPBearer(auto_error=False))],
)

# Postgres text cannot hold NUL characters.
_NO_NUL = r"^[^\x00]*$"
Reviewer = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=_NO_NUL),
    Field(
        description="Name of the reviewer, as typed by the caller. NOT VERIFIED: there is no "
        "login yet, so anyone with the admin token can enter any name."
    ),
]
Note = Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000, pattern=_NO_NUL)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: Reviewer


class ApproveIn(_Body):
    amount_paise: int | None = Field(
        default=None,
        strict=True,
        gt=0,
        le=10**12,
        description="Refund this lower amount instead. Must be below the proposed amount.",
    )
    note: Note | None = None


class RejectIn(_Body):
    note: Note | None = None


class UndoIn(_Body):
    pass


class PendingOut(BaseModel):
    items: list[PendingAction]


def get_approval_service(request: Request) -> ApprovalService:
    service: ApprovalService = request.app.state.approval_service
    return service


ServiceDep = Annotated[ApprovalService, Depends(get_approval_service)]


@contextmanager
def _http_errors() -> Iterator[None]:
    try:
        yield
    except ActionNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Action not found") from None
    except DecisionConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    except InvalidEditError:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "amount_paise must be lower than the proposed amount",
        ) from None
    except ExecutionUnavailableError:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The action could not be completed now. Send the same request again.",
        ) from None


@router.get("/pending")
async def list_pending(
    service: ServiceDep, limit: Annotated[int, Query(ge=1, le=100)] = 50
) -> PendingOut:
    """Refunds waiting for a decision, oldest first.

    Status "approved" marks one that was approved but not executed (the MCP server was
    unreachable): approve it again with the same amount to finish it.
    """
    return PendingOut(items=await service.pending(limit))


@router.post("/{action_id}/approve")
async def approve_action(
    action_id: uuid.UUID, body: ApproveIn, service: ServiceDep
) -> ActionOutcome:
    """Approve a refund, or a lower amount of it, and execute it once.

    The refund rules and the risk score are checked again on current data. 409 when that
    refuses it or when it was already decided differently; 503 when it is safe to retry.
    """
    with _http_errors():
        return await service.approve(
            action_id, reviewer=body.reviewer, amount_paise=body.amount_paise, note=body.note
        )


@router.post("/{action_id}/reject")
async def reject_action(action_id: uuid.UUID, body: RejectIn, service: ServiceDep) -> ActionOutcome:
    """Reject a refund. Nothing is executed and the ticket goes to a person."""
    with _http_errors():
        return await service.reject(action_id, reviewer=body.reviewer, note=body.note)


@router.post("/{action_id}/undo")
async def undo_action(action_id: uuid.UUID, body: UndoIn, service: ServiceDep) -> ActionOutcome:
    """Reverse an executed refund, approved or automatic, and hand the ticket to a person.

    409 when the payment changed after the refund. Undoing twice changes nothing.
    """
    with _http_errors():
        return await service.undo(action_id, reviewer=body.reviewer)

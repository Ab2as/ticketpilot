"""Admin endpoints: list held refunds and reships, approve, reject, and undo.

Every route needs `Authorization: Bearer <ADMIN_API_TOKEN>` (app/core/admin_auth.py). One
shared token proves that the caller is an admin, not which one. It opens every customer's
actions and stays on the server; visitors of the public demo use /demo/actions (demo.py).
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
    ExecutionFailedError,
    ExecutionUnavailableError,
    InvalidEditError,
    PendingAction,
)
from app.core.admin_auth import AdminRoute
from app.demo.access import Operator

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


class ApproveFields(BaseModel):
    """What an approval may say, whoever sends it."""

    model_config = ConfigDict(extra="forbid")

    amount_paise: int | None = Field(
        default=None,
        strict=True,
        gt=0,
        le=10**12,
        description="Refunds only: refund this lower amount instead. Must be below the proposed "
        "amount.",
    )
    note: Note | None = None


class ApproveIn(ApproveFields, _Body):
    pass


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
def http_errors() -> Iterator[None]:
    try:
        yield
    except ActionNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Action not found") from None
    except DecisionConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    except InvalidEditError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
    except ExecutionUnavailableError:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The action could not be completed now. Send the same request again.",
        ) from None
    except ExecutionFailedError:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "The action failed inside the MCP server. Check the logs; once the cause is fixed, "
            "sending the same request again is safe.",
        ) from None


@router.get("/pending")
async def list_pending(
    service: ServiceDep, limit: Annotated[int, Query(ge=1, le=100)] = 50
) -> PendingOut:
    """Refunds and reships that need a person, oldest first.

    Status pending_approval waits for a decision. Any other status is a step that was cut off
    and is finished by sending the same request again: undo for "undone", else approve with
    the same amount. Neither repeats an action or an undo that was already made.
    """
    return PendingOut(items=await service.pending(limit, scope=Operator()))


@router.post("/{action_id}/approve")
async def approve_action(
    action_id: uuid.UUID, body: ApproveIn, service: ServiceDep
) -> ActionOutcome:
    """Approve a refund (or a lower amount of it) or a reship, and execute it once.

    The action's rules and the risk score are checked again on current data. 409 when that
    refuses it or when it was already decided differently; 503 to retry; 502 to check the logs.
    """
    with http_errors():
        return await service.approve(
            action_id,
            scope=Operator(),
            reviewer=body.reviewer,
            amount_paise=body.amount_paise,
            note=body.note,
        )


@router.post("/{action_id}/reject")
async def reject_action(action_id: uuid.UUID, body: RejectIn, service: ServiceDep) -> ActionOutcome:
    """Reject a refund or a reship. Nothing is executed and the ticket goes to a person."""
    with http_errors():
        return await service.reject(
            action_id, scope=Operator(), reviewer=body.reviewer, note=body.note
        )


@router.post("/{action_id}/undo")
async def undo_action(action_id: uuid.UUID, body: UndoIn, service: ServiceDep) -> ActionOutcome:
    """Reverse an executed action, approved or automatic, and hand the ticket to a person.

    409 when the payment changed after the refund, or the reshipment has left.
    Undoing twice changes nothing.
    """
    with http_errors():
        return await service.undo(action_id, scope=Operator(), reviewer=body.reviewer)

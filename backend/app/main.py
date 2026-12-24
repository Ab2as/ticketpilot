from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.agents.approvals import ApprovalService
from app.agents.events import RunEventBus
from app.agents.runner import AgentRunner, mcp_tools_factory
from app.api.admin_actions import router as admin_actions_router
from app.api.demo import router as demo_router
from app.api.health import router as health_router
from app.api.tickets import router as tickets_router
from app.core.admin_auth import require_admin_token
from app.core.config import get_settings
from app.core.db import get_sessionmaker
from app.core.llm import get_llm_provider
from app.demo.limits import LimitExceededError


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.admin_api_token = require_admin_token(settings)
    tools_factory = mcp_tools_factory(settings)
    runner = AgentRunner(
        sessionmaker=get_sessionmaker(),
        llm=get_llm_provider(settings),
        tools_factory=tools_factory,
        settings=settings,
        bus=RunEventBus(),
    )
    app.state.agent_runner = runner
    app.state.approval_service = ApprovalService(
        sessionmaker=get_sessionmaker(), tools_factory=tools_factory, settings=settings
    )
    yield
    await runner.aclose()


app = FastAPI(title="TicketPilot API", lifespan=lifespan)
app.include_router(health_router)
app.include_router(demo_router)
app.include_router(tickets_router)
app.include_router(admin_actions_router)


@app.exception_handler(LimitExceededError)
async def limit_exceeded(request: Request, exc: LimitExceededError) -> JSONResponse:
    return JSONResponse(
        {"detail": exc.message, "reason": exc.reason},
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers={"Retry-After": str(exc.retry_after)},
    )

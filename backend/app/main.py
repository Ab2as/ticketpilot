from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agents.events import RunEventBus
from app.agents.runner import AgentRunner, mcp_tools_factory
from app.api.health import router as health_router
from app.api.tickets import router as tickets_router
from app.core.config import get_settings
from app.core.db import get_sessionmaker
from app.core.llm import get_llm_provider


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    runner = AgentRunner(
        sessionmaker=get_sessionmaker(),
        llm=get_llm_provider(settings),
        tools_factory=mcp_tools_factory(settings),
        settings=settings,
        bus=RunEventBus(),
    )
    app.state.agent_runner = runner
    yield
    await runner.aclose()


app = FastAPI(title="TicketPilot API", lifespan=lifespan)
app.include_router(health_router)
app.include_router(tickets_router)

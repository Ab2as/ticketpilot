"""Bearer-token auth for the admin API, until there is a login system.

The token, and the Authorization header, are never logged or put in an error message.
"""

import hmac
from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import HTTPException, Request, Response, status
from fastapi.routing import APIRoute
from pydantic import SecretStr

from app.core.config import Settings

MIN_TOKEN_LENGTH = 32


class AdminAuthConfigError(RuntimeError):
    """The API must not start: the admin token is missing, too weak or shared."""


def require_admin_token(settings: Settings) -> SecretStr:
    token = settings.admin_api_token
    if token is None or len(token.get_secret_value()) < MIN_TOKEN_LENGTH:
        raise AdminAuthConfigError(
            f"ADMIN_API_TOKEN is missing or shorter than {MIN_TOKEN_LENGTH} characters. "
            "Generate one with: openssl rand -hex 32"
        )
    if token == settings.mcp_auth_token:
        raise AdminAuthConfigError("ADMIN_API_TOKEN must be different from MCP_AUTH_TOKEN.")
    return token


def _authorized(request: Request) -> bool:
    """Exactly one Authorization header, equal to 'Bearer <token>'.

    Compares raw bytes in constant time (bytes, so a non-ASCII header is just a mismatch).
    Without a configured token nothing is authorized.
    """
    token: SecretStr | None = getattr(request.app.state, "admin_api_token", None)
    if token is None:
        return False
    expected = b"Bearer " + token.get_secret_value().encode("utf-8")
    provided = [value for name, value in request.scope["headers"] if name == b"authorization"]
    return len(provided) == 1 and hmac.compare_digest(provided[0], expected)


class AdminRoute(APIRoute):
    """A route that checks the admin token before anything else.

    A dependency would run after FastAPI has read and parsed the body, so a caller without a
    token could get a 422 instead of the 401 every failure must get.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def checked(request: Request) -> Response:
            if not _authorized(request):
                raise HTTPException(
                    status.HTTP_401_UNAUTHORIZED,
                    "Unauthorized",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return await handler(request)

        return checked

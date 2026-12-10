"""Bearer-token auth for the MCP HTTP endpoint.

The token, and the Authorization header, are never logged or put in an error message.
"""

import hmac

from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.config import Settings

MIN_TOKEN_LENGTH = 32


class AuthConfigError(RuntimeError):
    """The server must not start: the auth token is missing or too weak."""


def require_auth_token(settings: Settings) -> str:
    token = settings.mcp_auth_token.get_secret_value() if settings.mcp_auth_token else ""
    if len(token) < MIN_TOKEN_LENGTH:
        raise AuthConfigError(
            f"MCP_AUTH_TOKEN is missing or shorter than {MIN_TOKEN_LENGTH} characters. "
            "Generate one with: openssl rand -hex 32"
        )
    return token


class BearerAuthMiddleware:
    """Reject every HTTP request whose Authorization header is not exactly 'Bearer <token>'.

    Compares raw header bytes with hmac.compare_digest (constant time; bytes, so a non-ASCII
    header is just a mismatch, not a TypeError). Every failure gets the same 401, so a caller
    cannot tell a missing header from a wrong token.
    """

    def __init__(self, app: ASGIApp, token: str) -> None:
        self._app = app
        self._expected = b"Bearer " + token.encode("utf-8")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Lifespan events carry no headers and must reach the app (it starts the MCP sessions).
        if scope["type"] == "lifespan" or (scope["type"] == "http" and self._authorized(scope)):
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":
            # MCP does not use WebSockets; refuse the handshake instead of letting it through.
            await send({"type": "websocket.close", "code": 1008})
            return
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b"Unauthorized"})

    def _authorized(self, scope: Scope) -> bool:
        provided = [value for name, value in scope["headers"] if name == b"authorization"]
        # Exactly one header; several are treated as a failed check, not merged.
        return len(provided) == 1 and hmac.compare_digest(provided[0], self._expected)

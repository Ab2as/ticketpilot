"""CSRF protection: a request that acts for a visitor must come from one of our own pages.

The browser sends the visitor's cookie along; the Origin header says which page asked, and a page
cannot change it. SameSite=lax on the cookie is the second layer.
"""

from fastapi import HTTPException, Request, status

from app.core.config import Settings

# These change nothing, and browsers leave the Origin out of a same-origin GET.
READING_METHODS = ("GET", "HEAD", "OPTIONS")


class OriginConfigError(RuntimeError):
    """The API must not start: it is public and nobody said which pages may use it."""


def require_allowed_origins(settings: Settings) -> None:
    """A "*" cannot get this far: Settings accepts exact origins only."""
    configured = "allowed_origins" in settings.model_fields_set and settings.allowed_origins
    if settings.env in ("demo", "prod") and not configured:
        raise OriginConfigError(
            f"ALLOWED_ORIGINS must list the public address of the page when ENV={settings.env}, "
            'for example ["https://d111111abcdef8.cloudfront.net"].'
        )


def check_origin(request: Request, settings: Settings) -> None:
    origins = request.headers.getlist("origin")
    if len(origins) != 1 or origins[0] not in settings.allowed_origins:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "This request did not come from an allowed page"
        )

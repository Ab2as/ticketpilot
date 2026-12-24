"""The caller's IP, for limits only. Never log it: it is personal data."""

from ipaddress import IPv4Address, IPv6Address, IPv6Network, ip_address
from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings, get_settings

UNKNOWN = "unknown"


def _parse(value: str) -> IPv4Address | IPv6Address | None:
    try:
        address = ip_address(value.strip())
    except ValueError:
        return None
    mapped = address.ipv4_mapped if isinstance(address, IPv6Address) else None
    return mapped or address


def client_ip(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> str:
    """The direct connection's IP, or what a trusted proxy says it saw.

    X-Forwarded-For grows to the right, and anyone can send a list to start with. So it is read
    from the right, and only as far as the hops are proxies in TRUSTED_PROXIES. uvicorn must run
    with --no-proxy-headers: by default it replaces the connection's IP itself.
    """
    address = _parse(request.client.host) if request.client else None
    if address is None:
        return UNKNOWN
    hops = ",".join(request.headers.getlist("x-forwarded-for")).split(",")
    while hops and any(address in proxy for proxy in settings.trusted_proxies):
        hop = _parse(hops.pop())
        if hop is None:
            break
        address = hop
    if isinstance(address, IPv6Address):
        # A provider gives one customer a whole /64, so each address would be a new person.
        return str(IPv6Network((int(address), 64), strict=False))
    return str(address)


ClientIpDep = Annotated[str, Depends(client_ip)]

"""The IP that limits are counted by. A caller must not be able to choose it."""

from typing import Any

import pytest
from pydantic import ValidationError
from starlette.requests import Request

from app.core.config import Settings
from app.demo.client_ip import client_ip


def _settings(*trusted: str) -> Settings:
    return Settings(
        database_url="postgresql+asyncpg://unused/unused",
        trusted_proxies=list(trusted),  # type: ignore[arg-type]
        _env_file=None,  # type: ignore[call-arg]
    )


def _request(peer: str | None, *forwarded: str, **other: str) -> Request:
    headers = [(b"x-forwarded-for", value.encode("latin-1")) for value in forwarded]
    headers += [(k.replace("_", "-").encode(), v.encode()) for k, v in other.items()]
    scope: dict[str, Any] = {"type": "http", "headers": headers}
    return Request(scope | {"client": None if peer is None else (peer, 1234)})


def test_no_proxy_is_trusted_by_default() -> None:
    assert Settings(database_url="postgresql+asyncpg://u/u", _env_file=None).trusted_proxies == []  # type: ignore[call-arg]


@pytest.mark.parametrize("peer", ["203.0.113.7", "127.0.0.1"])
def test_a_forwarded_header_is_ignored_without_a_trusted_proxy(peer: str) -> None:
    request = _request(peer, "192.0.2.1", x_real_ip="192.0.2.1", forwarded="for=192.0.2.1")

    assert client_ip(request, _settings()) == peer


def test_a_caller_that_is_not_the_proxy_cannot_use_the_header() -> None:
    assert client_ip(_request("203.0.113.7", "192.0.2.1"), _settings("10.0.0.0/8")) == "203.0.113.7"


@pytest.mark.parametrize(
    ("forwarded", "expected"),
    [
        (["198.51.100.4"], "198.51.100.4"),
        # What the caller sent comes first, what the proxy saw comes last.
        (["192.0.2.1, 198.51.100.4"], "198.51.100.4"),
        (["192.0.2.1", "198.51.100.4"], "198.51.100.4"),
        (["10.9.9.9, 198.51.100.4, 10.0.0.2"], "198.51.100.4"),
        # Unusable: counted as the last hop that is known, never as what the caller wrote.
        (["192.0.2.1, nonsense"], "10.0.0.1"),
        (["192.0.2.1, nonsense, 10.0.0.2"], "10.0.0.2"),
        ([""], "10.0.0.1"),
        ([], "10.0.0.1"),
    ],
)
def test_behind_a_trusted_proxy(forwarded: list[str], expected: str) -> None:
    assert client_ip(_request("10.0.0.1", *forwarded), _settings("10.0.0.0/8")) == expected


@pytest.mark.parametrize(
    ("peer", "expected"),
    [
        ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),
        ("2001:db8:1:2:bbbb::9", "2001:db8:1:2::/64"),
        ("2001:db8:1:3::1", "2001:db8:1:3::/64"),
        ("::ffff:192.0.2.1", "192.0.2.1"),
        ("fe80::1%eth0", "fe80::/64"),
        # Shared by everyone without an address, so it is limited too.
        (None, "unknown"),
        ("testclient", "unknown"),
    ],
)
def test_one_person_is_one_ip(peer: str | None, expected: str) -> None:
    assert client_ip(_request(peer), _settings()) == expected


def test_a_mapped_address_is_recognised_as_the_proxy() -> None:
    request = _request("::ffff:10.0.0.1", "198.51.100.4")

    assert client_ip(request, _settings("10.0.0.0/8")) == "198.51.100.4"


def test_an_invalid_proxy_is_a_config_error() -> None:
    with pytest.raises(ValidationError):
        _settings("cloudfront")

from collections.abc import Iterator

import pytest

from app.agents import graph
from tests.db import migrate, seed, temporary_database


@pytest.fixture
def seen_ids_rule_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """For tests about later steps, which use an id without looking it up first.

    The rule itself is tested, switched on, in tests/agents/test_tool_checks.py and in
    mcp_server/tests/test_risk_flow.py.
    """
    monkeypatch.setattr(graph, "require_seen_ids", lambda values, steps: None)


@pytest.fixture
def empty_database_url() -> Iterator[str]:
    """Create an empty, uniquely named Postgres database and drop it after the test."""
    with temporary_database() as url:
        yield url


@pytest.fixture
def migrated_url(empty_database_url: str) -> str:
    migrate(empty_database_url)
    return empty_database_url


@pytest.fixture
def seeded_url(migrated_url: str) -> str:
    seed(migrated_url)
    return migrated_url

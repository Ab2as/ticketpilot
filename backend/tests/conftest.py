from collections.abc import Iterator

import pytest

from tests.db import migrate, seed, temporary_database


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

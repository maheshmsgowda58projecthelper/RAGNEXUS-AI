"""Tests for Redis connection management."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from backend.redis_client import RedisClient


def test_redis_connection():
    """Verify that the application can connect to Redis."""
    client = RedisClient()

    try:
        assert client.ping() is True
    finally:
        client.close()


def test_redis_ping_returns_boolean():
    """Verify that ping returns a boolean result."""
    client = RedisClient()

    try:
        result = client.ping()
        assert isinstance(result, bool)
        assert result is True
    finally:
        client.close()


@pytest.mark.parametrize(
    "redis_url",
    [
        "http://localhost:6379",
        "ftp://localhost:6379",
        "",
    ],
)
def test_invalid_redis_url_scheme(redis_url):
    """Reject unsupported Redis URL schemes."""
    with pytest.raises(ValueError, match="redis:// or rediss://"):
        RedisClient.validate_url(redis_url)


@pytest.mark.parametrize(
    "redis_url",
    [
        "redis://",
        "rediss://",
    ],
)
def test_redis_url_requires_hostname(redis_url):
    """Reject Redis URLs without a hostname."""
    with pytest.raises(ValueError, match="hostname"):
        RedisClient.validate_url(redis_url)


@pytest.mark.parametrize(
    "redis_url",
    [
        "redis://localhost:invalid",
        "redis://localhost:70000",
    ],
)
def test_redis_url_rejects_invalid_port(redis_url):
    """Reject malformed or out-of-range Redis ports."""
    with pytest.raises(ValueError):
        RedisClient.validate_url(redis_url)


@pytest.mark.parametrize(
    "redis_url",
    [
        "redis://localhost:6379",
        "rediss://example.upstash.io:6379",
    ],
)
def test_valid_redis_urls(redis_url):
    """Accept valid Redis URL schemes and hostnames."""
    RedisClient.validate_url(redis_url)


def test_ping_returns_false_on_redis_error():
    """Return False when Redis connectivity fails."""
    client = RedisClient.__new__(RedisClient)
    client.client = Mock()
    client.client.ping.side_effect = RedisConnectionError("Connection failed")

    assert client.ping() is False


def test_get_client_returns_wrapped_client():
    """Return the underlying client from a wrapper."""
    underlying_client = object()
    wrapper = SimpleNamespace(client=underlying_client)

    assert RedisClient.get_client(wrapper) is underlying_client


def test_get_client_returns_direct_client():
    """Return the original object when it is not a wrapper."""
    direct_client = Mock(spec=[])

    assert RedisClient.get_client(direct_client) is direct_client


def test_close_closes_underlying_client():
    """Close the underlying Redis connection."""
    client = RedisClient.__new__(RedisClient)
    client.client = Mock()

    client.close()

    client.client.close.assert_called_once()


def test_context_manager_closes_client():
    """Close the Redis connection when exiting a context manager."""
    with patch.object(RedisClient, "close") as close_mock:
        client = RedisClient.__new__(RedisClient)

        with client as active_client:
            assert active_client is client

        close_mock.assert_called_once()

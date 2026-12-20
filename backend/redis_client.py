
"""Redis connection management for Upstash."""

import logging
from urllib.parse import urlsplit

import redis
from redis.exceptions import RedisError

from backend.config import get_settings

logger = logging.getLogger(__name__)


class RedisClient:
    """Own a redis-py client connected to Upstash over TLS."""

    def __init__(self, redis_url: str | None = None) -> None:
        """Initialize the Redis client using configured connection settings."""
        settings = get_settings()

        if redis_url is None:
            if settings.redis_url is None:
                raise ValueError("REDIS_URL is not configured.")
            redis_url = settings.redis_url.get_secret_value()

        self.validate_url(redis_url)

        self.client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=settings.redis_connect_timeout,
            socket_timeout=settings.redis_socket_timeout,
            health_check_interval=30,
            retry_on_timeout=True,
        )

    @staticmethod
    def validate_url(redis_url: str) -> None:
        """Validate the Redis URL scheme, hostname, and port."""
        try:
            parsed_url = urlsplit(redis_url)
            hostname = parsed_url.hostname
            port = parsed_url.port
        except ValueError as exc:
            raise ValueError("REDIS_URL is malformed.") from exc

        if parsed_url.scheme not in ("redis", "rediss"):
            raise ValueError("REDIS_URL must use redis:// or rediss://.")

        if not hostname:
            raise ValueError("REDIS_URL must contain a hostname.")

        if port is not None and not 1 <= port <= 65535:
            raise ValueError("REDIS_URL contains an invalid port.")

    @staticmethod
    def get_client(redis_client):
        """Return the underlying Redis client when given a wrapper."""
        client = getattr(redis_client, "client", None)

        if client is not None and not callable(client):
            return client

        return redis_client

    def ping(self) -> bool:
        """Check Redis connectivity and return whether the server responds."""
        try:
            return bool(self.client.ping())
        except RedisError:
            logger.exception("Redis connectivity check failed.")
            return False

    def close(self) -> None:
        """Close the underlying Redis connection."""
        self.client.close()

    def __enter__(self) -> "RedisClient":
        """Return this client when entering a context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Close the Redis connection when leaving the context manager."""
        self.close()

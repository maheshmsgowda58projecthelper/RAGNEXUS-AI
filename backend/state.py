
"""Session identity and lifecycle state management."""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4


DEFAULT_CORPUS_GENERATION = "legacy"


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _normalize_datetime(value: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if not isinstance(value, datetime):
        raise TypeError("Session timestamps must be datetime objects.")

    if value.tzinfo is None:
        raise ValueError("Session timestamps must be timezone-aware.")

    return value.astimezone(timezone.utc)


def _validate_corpus_generation(generation: str) -> str:
    """Validate the active corpus generation identifier."""
    if (
        not isinstance(generation, str)
        or not generation.strip()
        or len(generation) > 128
    ):
        raise ValueError(
            "corpus_generation must be a non-empty string "
            "of at most 128 characters."
        )

    return generation


@dataclass
class SessionState:
    """Track the lifecycle of one user's application session."""

    session_id: str
    created_at: datetime
    last_activity: datetime
    corpus_generation: str = DEFAULT_CORPUS_GENERATION

    def __post_init__(self) -> None:
        """Validate and normalize session state."""
        try:
            self.session_id = str(UUID(self.session_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid session ID") from exc

        self.created_at = _normalize_datetime(self.created_at)
        self.last_activity = _normalize_datetime(self.last_activity)
        self.corpus_generation = _validate_corpus_generation(
            self.corpus_generation
        )

        if self.last_activity < self.created_at:
            raise ValueError(
                "Last activity cannot be earlier than session creation."
            )

    @classmethod
    def create(cls) -> "SessionState":
        """Create a new session with a unique identifier."""
        now = utc_now()

        return cls(
            session_id=str(uuid4()),
            created_at=now,
            last_activity=now,
        )

    def touch(self) -> None:
        """Update the session's last activity timestamp."""
        self.last_activity = utc_now()

    def is_expired(
        self,
        ttl_minutes: int = 30,
        now: datetime | None = None,
    ) -> bool:
        """Check whether the session exceeded its inactivity limit."""
        if (
            isinstance(ttl_minutes, bool)
            or not isinstance(ttl_minutes, int)
            or ttl_minutes < 1
        ):
            raise ValueError("ttl_minutes must be a positive integer.")

        current_time = (
            _normalize_datetime(now)
            if now is not None
            else utc_now()
        )

        expiration_time = self.last_activity + timedelta(
            minutes=ttl_minutes
        )

        return current_time >= expiration_time

    def to_dict(self) -> dict:
        """Convert session state into a JSON-serializable dictionary."""
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        data["last_activity"] = self.last_activity.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "SessionState":
        """Restore session state from a dictionary."""
        if not isinstance(data, dict):
            raise TypeError("Session data must be a dictionary.")

        try:
            return cls(
                session_id=data["session_id"],
                created_at=datetime.fromisoformat(data["created_at"]),
                last_activity=datetime.fromisoformat(
                    data["last_activity"]
                ),
                corpus_generation=data.get(
                    "corpus_generation",
                    DEFAULT_CORPUS_GENERATION,
                ),
            )
        except KeyError as exc:
            raise ValueError(
                f"Missing session field: {exc.args[0]}"
            ) from exc

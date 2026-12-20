
"""Shared exception groups used by backend services."""

COMMON_OPERATION_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
)

COMMON_LOOKUP_ERRORS = (
    KeyError,
    AttributeError,
)

"""Track whether the current control call has attempted a device write."""

from __future__ import annotations

import contextvars

_WRITE_SENT: contextvars.ContextVar[bool] = contextvars.ContextVar("podgo_write_sent", default=False)


def reset():
    """Start a control call with no recorded write. Returns a reset token."""
    return _WRITE_SENT.set(False)


def mark_write_sent() -> None:
    """Record a write that may have reached the device."""
    _WRITE_SENT.set(True)


def write_sent() -> bool:
    return _WRITE_SENT.get()


def restore(token) -> None:
    _WRITE_SENT.reset(token)

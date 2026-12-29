"""Fail closed after an ASIO driver-load failure in this process.

PortAudio's -9999 is an unanticipated host error, not proof of a Windows driver
fault. Do not repeatedly reopen ASIO in the same MCP process: require a process
restart and a short preflight to distinguish process-local state from a
persistent system/driver problem.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import time

log = logging.getLogger(__name__)
_lock = threading.Lock()
_failure: dict | None = None


class AsioDriverLatchedError(RuntimeError):
    """ASIO opens are blocked after a driver-load failure in this process."""


def is_asio_route(route: dict | None) -> bool:
    return bool(route and str(route.get("host", "")).casefold() == "asio")


def is_asio_driver_load_error(exc: BaseException) -> bool:
    """Recognize the reported PortAudio/ASIO driver initialization failure."""
    text = str(exc).casefold()
    return "-9999" in text and (
        "asio" in text or "paerrorcode" in text or "portaudio" in text
    )


def failure_state() -> dict | None:
    """Return a copy of the process-local failure evidence, if latched."""
    with _lock:
        return copy.deepcopy(_failure)


def require_asio_open_allowed(route_or_host: dict | str) -> None:
    """Refuse another ASIO open until this MCP process has been restarted."""
    host = (
        route_or_host.get("host", "")
        if isinstance(route_or_host, dict)
        else route_or_host
    )
    if str(host).casefold() != "asio":
        return
    state = failure_state()
    if state is None:
        return
    raise AsioDriverLatchedError(
        "ASIO is blocked in this MCP process after a PortAudio driver-load "
        "failure; no further stream open, audio retry, or WDM-KS fallback was "
        f"attempted (failure recorded by PID {state['pid']}). Restart MCP, "
        "then run a 2-second ASIO preflight. If "
        "(-9999) recurs after restart, investigate Windows/Line 6 ASIO driver "
        f"state. First failure: {state['error']}"
    )


def latch_asio_driver_load_error(
    route: dict | None, exc: BaseException, *, phase: str | None = None
) -> dict | None:
    """Latch only an ASIO -9999 stream-open failure; never resets PortAudio."""
    global _failure
    if not is_asio_route(route) or not is_asio_driver_load_error(exc):
        return None
    details = {
        "pid": os.getpid(),
        "host": route.get("host"),
        "device": route.get("device"),
        "name": route.get("name"),
        "rate": route.get("rate"),
        "channels": route.get("channels"),
        "phase": phase,
        "failed_at": time.time(),
        "error": str(exc),
    }
    with _lock:
        first_failure = _failure is None
        if first_failure:
            _failure = details
        state = copy.deepcopy(_failure)
    if first_failure:
        log.error("ASIO driver-load failure latched for this process: %s", state)
    return state


def failure_message(state: dict) -> str:
    return (
        f"ASIO driver failed to load (-9999) in MCP PID {state['pid']} "
        f"during {state['phase'] or 'audio stream open'}; further ASIO opens are blocked "
        "in this MCP process to avoid repeating an unstable driver load. No "
        "audio was automatically retried and no WDM-KS fallback was used. "
        "Restart MCP, then run a 2-second ASIO preflight. If the error recurs "
        "after restart, investigate Windows/Line 6 ASIO driver state. "
        f"Original PortAudio error: {state['error']}"
    )

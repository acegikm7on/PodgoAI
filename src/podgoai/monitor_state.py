"""In-process MonitorState cache for the read-only GUI.

Selected block is GUI-local. MCP owns editing_slot / editing_params / chain
params / change events. See docs/monitor-architecture.md.
"""

from __future__ import annotations

import copy
import threading
import time
from typing import Any

_lock = threading.RLock()
_revision = 0
_change_revision = 0
_state: dict[str, Any] = {
    "ok": True,
    "revision": 0,
    "updated_at": 0.0,
    "device": {"connected": False, "identity": None},
    "preset": {},
    "chain": [],
    "snapshots": [],
    "footswitches": [],
    "focus": {"editing_slot": None, "editing_params": []},
    "changes": [],
    "persistence": {
        "stash_dirty": False,
        "device_applied": False,
        "storage_verified": False,
        "freshness": "unknown",
    },
    "agent_action": None,
    "job_busy": False,
}
_CHANGES_MAX = 20
_last_refresh_at = 0.0
_refresh_failures = 0
REFRESH_MIN_S = 2.0
REFRESH_MAX_S = 60.0
REFRESH_FAILURES_BEFORE_DISCONNECT = 3


def snapshot() -> dict[str, Any]:
    with _lock:
        return copy.deepcopy(_state)


def mark_job_busy(busy: bool) -> None:
    with _lock:
        busy = bool(busy)
        if _state.get("job_busy") is busy:
            return
        _state["job_busy"] = busy
        _bump()


def mark_stale(reason: str | None = None) -> None:
    with _lock:
        _state["persistence"]["freshness"] = "stale"
        _state["persistence"]["device_applied"] = False
        if reason:
            _state["agent_action"] = reason
        _bump()


def set_stash_dirty(dirty: bool) -> None:
    with _lock:
        dirty = bool(dirty)
        if bool(_state["persistence"].get("stash_dirty")) is dirty:
            return
        _state["persistence"]["stash_dirty"] = dirty
        _bump()


def set_agent_action(text: str | None) -> None:
    with _lock:
        _state["agent_action"] = text
        _bump()


def record_save(*, ack_ok: bool, storage_verified: bool = False) -> None:
    """Record preset save. Saved badge only when storage_verified is true."""
    with _lock:
        if ack_ok:
            _state["persistence"]["stash_dirty"] = False
            _state["persistence"]["device_applied"] = True
            _state["persistence"]["freshness"] = "device_applied"
        _state["persistence"]["storage_verified"] = bool(storage_verified and ack_ok)
        _bump()


def publish_from_status(
    status: dict[str, Any],
    *,
    stash_dirty: bool = False,
    freshness: str = "device_applied",
    agent_action: str | None = None,
) -> dict[str, Any]:
    """Hydrate cache from status. Does **not** emit change events."""
    with _lock:
        global _last_refresh_at, _refresh_failures
        _last_refresh_at = time.time()
        _refresh_failures = 0
        _state.pop("last_refresh_error", None)
        connected = bool(status.get("ok", True) and status.get("device"))
        identity = status.get("device")
        if not connected and _state["device"].get("connected") and status.get("chain"):
            # A chain was read. A missing identity string is not a disconnect.
            connected = True
            identity = identity or _state["device"].get("identity")
        _state["device"] = {"connected": connected, "identity": identity}
        _state["preset"] = {
            "setlist": status.get("setlist"),
            "slot": status.get("slot"),
            "slot_label": status.get("slot_label"),
            "name": status.get("name"),
            "snapshot": status.get("snapshot"),
            "tempo": status.get("tempo"),
        }
        _state["chain"] = [dict(block) for block in (status.get("chain") or [])]
        _state["snapshots"] = [dict(s) for s in (status.get("snapshots") or [])]
        _state["footswitches"] = [dict(f) for f in (status.get("footswitches") or [])]
        _state["persistence"]["stash_dirty"] = bool(stash_dirty)
        _state["persistence"]["freshness"] = freshness
        if freshness == "device_applied":
            _state["persistence"]["device_applied"] = True
        if agent_action is not None:
            _state["agent_action"] = agent_action
        _bump()
        return snapshot()


def note_write(
    *,
    tool: str,
    slot: int | None = None,
    param: str | None = None,
    before: Any = None,
    after: Any = None,
    result: dict[str, Any] | None = None,
    stash_dirty: bool = True,
) -> None:
    """Apply a successful write to the cache; emit a change event when possible."""
    with _lock:
        # Events only after an explicit successful write — never on missing ok.
        if not isinstance(result, dict) or result.get("ok") is not True:
            return
        _state["agent_action"] = tool
        _state["persistence"]["stash_dirty"] = bool(stash_dirty)
        _state["persistence"]["device_applied"] = True
        _state["persistence"]["freshness"] = "device_applied"
        # Never treat a param write as storage_verified / Saved.
        if slot is not None:
            _state["focus"]["editing_slot"] = int(slot)
            params = list(_state["focus"].get("editing_params") or [])
            if param and param not in params:
                params = ([param] + params)[:8]
            _state["focus"]["editing_params"] = params

        confirmed = after if after is not None else result.get("value")
        prior = before
        if prior is None and slot is not None and param is not None:
            prior = _cached_param(int(slot), param)

        if "chain" in result:
            # Full status body: replace chain; emit one scalar event if from/to known.
            _state["chain"] = [dict(block) for block in (result.get("chain") or [])]
            if slot is not None and param is not None and confirmed is not None:
                _emit_change(int(slot), param, prior, confirmed)
            _bump()
            return

        if slot is not None and param is not None and confirmed is not None:
            _patch_chain_param(int(slot), param, confirmed)
            _emit_change(int(slot), param, prior, confirmed)
        _bump()


def note_refresh_attempt(now: float | None = None) -> None:
    """Reserve the soft-refresh interval before USB work starts."""
    global _last_refresh_at
    with _lock:
        _last_refresh_at = time.time() if now is None else now


def mark_refresh_failed(reason: str | None = None) -> None:
    """A missed USB read keeps the last chain. Disconnect only after repeated misses."""
    global _refresh_failures
    with _lock:
        _refresh_failures += 1
        changed = False
        if _state["persistence"].get("freshness") != "cached":
            _state["persistence"]["freshness"] = "cached"
            changed = True
        if reason:
            _state["last_refresh_error"] = reason
        if (_refresh_failures >= REFRESH_FAILURES_BEFORE_DISCONNECT
                and _state["device"].get("connected")):
            _state["device"]["connected"] = False
            changed = True
        if changed:
            _bump()


def refresh_interval() -> float:
    """Each failed soft refresh holds the pedal lock up to ~10 s; back off."""
    with _lock:
        return min(REFRESH_MAX_S, REFRESH_MIN_S * 2 ** min(_refresh_failures, 6))


def should_soft_refresh(now: float | None = None) -> bool:
    with _lock:
        if _state.get("job_busy"):
            return False
        t = time.time() if now is None else now
        return (t - _last_refresh_at) >= refresh_interval()


def reset_for_tests() -> None:
    with _lock:
        global _revision, _change_revision, _last_refresh_at, _refresh_failures
        _revision = 0
        _change_revision = 0
        _last_refresh_at = 0.0
        _refresh_failures = 0
        _state.clear()
        _state.update(
            {
                "ok": True,
                "revision": 0,
                "updated_at": 0.0,
                "device": {"connected": False, "identity": None},
                "preset": {},
                "chain": [],
                "snapshots": [],
                "footswitches": [],
                "focus": {"editing_slot": None, "editing_params": []},
                "changes": [],
                "persistence": {
                    "stash_dirty": False,
                    "device_applied": False,
                    "storage_verified": False,
                    "freshness": "unknown",
                },
                "agent_action": None,
                "job_busy": False,
            }
        )


def _bump() -> None:
    global _revision
    _revision += 1
    _state["revision"] = _revision
    _state["updated_at"] = time.time()
    _state["ok"] = True


def _emit_change(slot: int, param: str, before: Any, after: Any) -> None:
    """Append a change event. Requires a confirmed ``after``; ``before`` may be None."""
    global _change_revision
    _change_revision += 1
    entry = {
        "revision": _change_revision,
        "slot": slot,
        "param": param,
        "from": before,
        "to": after,
        "timestamp": time.time(),
        "source": "mcp",
    }
    changes = list(_state.get("changes") or [])
    changes.insert(0, entry)
    _state["changes"] = changes[:_CHANGES_MAX]


def _cached_param(slot: int, param: str) -> Any:
    for block in _state.get("chain") or []:
        if block.get("slot") == slot and not block.get("empty"):
            return (block.get("params") or {}).get(param)
    return None


def _patch_chain_param(slot: int, param: str, value: Any) -> None:
    for block in _state.get("chain") or []:
        if block.get("slot") == slot and not block.get("empty"):
            params = dict(block.get("params") or {})
            params[param] = value
            block["params"] = params
            return

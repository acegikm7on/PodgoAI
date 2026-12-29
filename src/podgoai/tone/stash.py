"""Values from before this MCP session's edits, so they can be put back.

This is not a preset backup. It remembers the first value of each parameter,
bypass, and input source the session changes, then writes those values again.
"""

from __future__ import annotations

import contextlib
import contextvars

from podgoai.tone.common import ControlError

_PROTECTED: contextvars.ContextVar[str | None] = contextvars.ContextVar("stash_protected", default=None)


@contextlib.contextmanager
def protected(owner: str):
    """Within ``owner`` (a job worker), user restore history can be neither cleared nor replayed.

    Discarding or rewriting unknown unsaved edits is never a way to unblock a job.
    """
    token = _PROTECTED.set(owner)
    try:
        yield
    finally:
        _PROTECTED.reset(token)


def _refuse(action: str) -> None:
    owner = _PROTECTED.get()
    if owner is not None:
        raise ControlError(f"{owner} may not {action} the user's session edits")


class SessionStash:
    """Original values keyed by control. Later edits of the same control are not stored."""

    def __init__(self) -> None:
        self._items: dict[str, dict] = {}
        self._order: list[str] = []
        self._preset: tuple[int, int] | None = None
        self.suspended = False
        self.revision = 0
        self.dirty = False
        self.untracked_dirty = False

    def remember(self, key: str, entry: dict) -> None:
        if self.suspended:
            return
        self.dirty = True
        self.revision += 1
        if key in self._items:
            return
        self._items[key] = dict(entry)
        self._order.append(key)

    def entries(self) -> list[dict]:
        return [dict(self._items[key]) for key in self._order]

    def clear(self) -> None:
        _refuse("clear")
        self.revision += 1
        self._items.clear()
        self._order.clear()
        self._preset = None
        self.dirty = False
        self.untracked_dirty = False

    def mark_saved(self) -> None:
        """A verified user save permits recall; originals remain available until leaving."""
        self.dirty = False
        self.untracked_dirty = False
        self.revision += 1

    def mark_untracked_edit(self) -> None:
        self.dirty = self.untracked_dirty = True
        self.revision += 1

    def bind_preset(self, setlist: int, slot: int) -> None:
        """Keep every stored value on the preset that was active at the first edit."""
        if self._preset is None:
            self._preset = (setlist, slot)
        elif self._preset != (setlist, slot):
            raise ControlError(
                "restore the session before editing a different preset"
            )

    @property
    def preset(self) -> tuple[int, int] | None:
        return self._preset


def _bind(stash: SessionStash, pedal) -> None:
    if stash.suspended:
        return
    state = pedal.device.active_state()
    stash.bind_preset(state.setlist, state.slot)


def remember_param(stash: SessionStash, pedal, slot, name: str) -> None:
    if stash.suspended:
        return
    _bind(stash, pedal)
    current = pedal.read_param_value(slot, name)
    stash.remember(
        f"param:{current['slot']}:{current['name']}",
        {"kind": "param", **current},
    )


def remember_bypass(stash: SessionStash, pedal, slot) -> None:
    if stash.suspended:
        return
    _bind(stash, pedal)
    current = pedal.read_bypass(slot)
    stash.remember(
        f"bypass:{current['slot']}",
        {"kind": "bypass", **current},
    )


def remember_input_source(stash: SessionStash, pedal) -> None:
    if stash.suspended:
        return
    _bind(stash, pedal)
    current = pedal.read_input_source()
    stash.remember("input", {"kind": "input", **current})


def restore_session(stash: SessionStash, pedal) -> dict:
    """Write the stored originals back. Does not save the preset."""
    _refuse("restore")
    if not stash.entries():
        if stash.untracked_dirty:
            raise ControlError("structural edits are not in restore history; save before recalling")
        return {"ok": True, "restored": 0, "changes": []}
    state = pedal.device.active_state()
    if stash.preset != (state.setlist, state.slot):
        raise ControlError("session values belong to a different preset")
    stash.suspended = True
    try:
        changes = []
        for entry in reversed(stash.entries()):
            kind = entry["kind"]
            if kind == "param":
                result = pedal.set_param(entry["slot"], entry["name"], entry["value"])
            elif kind == "bypass":
                result = pedal.set_bypass(entry["slot"], entry["enabled"])
            elif kind == "input":
                if not entry.get("source"):
                    raise ControlError(
                        f"input source {entry.get('value')} has no label, so it was not restored"
                    )
                result = pedal.set_input_source(entry["source"])
            else:
                raise ControlError(f"cannot restore {kind}")
            if not isinstance(result, dict) or not result.get("ok"):
                raise ControlError(f"session restore failed for {kind}; original values retained")
            changes.append({"kind": kind, "result": result})
        untracked = stash.untracked_dirty
        stash.clear()
        if untracked:
            stash.mark_untracked_edit()
        return {"ok": True, "restored": len(changes), "changes": changes,
                "session_unsaved": stash.dirty}
    finally:
        stash.suspended = False

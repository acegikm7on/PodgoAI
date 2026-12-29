"""Windows default playback device, read and moved off POD Go through Core Audio.

A WDM-KS stream on POD Go can fail with -9996 (Invalid device) while Windows
itself uses POD Go as its default output. This module reads endpoint IDs and
moves only the roles that point at POD Go to another active output. It never
opens an audio stream, never retries audio and records the previous defaults
so they can be put back.
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid

ROLES = ("console", "multimedia", "communications")
HISTORY = "default-output-history.json"


def is_podgo(name):
    return "podgo" in str(name or "").casefold().replace(" ", "")


class CoreAudio:
    """Thin pycaw/comtypes adapter; replaced by a fake in tests."""

    def __enter__(self):
        import comtypes
        self._uninit = False
        try:
            comtypes.CoInitialize()
            self._uninit = True
        except OSError:
            pass
        return self

    def __exit__(self, *exc):
        if self._uninit:
            import comtypes
            comtypes.CoUninitialize()

    def endpoints(self):
        from pycaw.constants import DEVICE_STATE, EDataFlow
        from pycaw.pycaw import AudioUtilities
        found = []
        for device in AudioUtilities.GetAllDevices(EDataFlow.eRender.value, DEVICE_STATE.ACTIVE.value):
            if device.id:
                found.append({"id": device.id, "name": device.FriendlyName or ""})
        return found

    def default(self, role):
        from pycaw.constants import EDataFlow, ERole
        from pycaw.pycaw import AudioUtilities
        try:
            device = AudioUtilities.GetDeviceEnumerator().GetDefaultAudioEndpoint(
                EDataFlow.eRender.value, getattr(ERole, "e" + role.capitalize()).value)
            return device.GetId()
        except Exception:
            return None

    def set_default(self, device_id, role):
        from pycaw.constants import ERole
        from pycaw.pycaw import AudioUtilities
        AudioUtilities.SetDefaultDevice(device_id, [getattr(ERole, "e" + role.capitalize())])


def _history_path():
    from podgoai.record.takes import takes_dir
    return takes_dir() / HISTORY


def _write_history(entry):
    path = _history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_history():
    path = _history_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _snapshot(api):
    endpoints = [{**e, "podgo": is_podgo(e["name"])} for e in api.endpoints()]
    names = {e["id"]: e["name"] for e in endpoints}
    defaults = {}
    for role in ROLES:
        device_id = api.default(role)
        defaults[role] = {"id": device_id, "name": names.get(device_id), "podgo": is_podgo(names.get(device_id))}
    return endpoints, defaults


def status(api=None):
    if sys.platform != "win32" and api is None:
        return {"ok": True, "applicable": False, "endpoints": [], "defaults": {}}
    with (api or CoreAudio()) as core:
        endpoints, defaults = _snapshot(core)
    return {"ok": True, "applicable": True, "endpoints": endpoints, "defaults": defaults,
            "podgo_is_default": any(d["podgo"] for d in defaults.values()),
            "previous": _read_history(), "audio_stream_opened": False}


def move_off_podgo(device_id="", api=None):
    """Point every default role that is POD Go at another active output; verify by readback."""
    with (api or CoreAudio()) as core:
        endpoints, defaults = _snapshot(core)
        moving = [role for role in ROLES if defaults[role]["podgo"]]
        if not moving:
            return {"ok": True, "changed": False, "reason": "default output is not POD Go",
                    "defaults": defaults, "audio_stream_opened": False}
        candidates = [e for e in endpoints if not e["podgo"]]
        if device_id:
            target = next((e for e in candidates if e["id"] == device_id), None)
            if target is None:
                return {"ok": False, "changed": False, "error": "device_id is not an active non-POD Go output",
                        "candidates": candidates}
        elif len(candidates) == 1:
            target = candidates[0]
        else:
            # Prefer the output Windows already uses for another role, then the last chosen one.
            kept = {defaults[role]["id"] for role in ROLES if role not in moving}
            previous = ((_read_history() or {}).get("chosen") or {}).get("id")
            target = (next((e for e in candidates if e["id"] in kept), None)
                      or next((e for e in candidates if e["id"] == previous), None))
            if target is None:
                return {"ok": False, "changed": False, "state": "selection_required",
                        "error": "no other output" if not candidates else "several outputs; pass device_id",
                        "candidates": candidates, "defaults": defaults}
        _write_history({"time": time.time(), "before": defaults, "chosen": target, "roles": moving,
                        "state": "pending"})
        errors = {}
        for role in moving:
            try:
                core.set_default(target["id"], role)
            except Exception as exc:
                errors[role] = str(exc)
        _, after = _snapshot(core)
    verified = all(after[role]["id"] == target["id"] for role in moving)
    _write_history({"time": time.time(), "before": defaults, "chosen": target, "roles": moving,
                    "state": "verified" if verified else "unverified", "after": after, "errors": errors})
    return {"ok": verified, "changed": True, "readback_verified": verified, "roles": moving,
            "target": target, "before": defaults, "after": after, "errors": errors,
            "audio_stream_opened": False, "audio_retry": False,
            "next": "refresh the audio inventory; retry the measurement only on the user's request"}


def restore(api=None):
    """Put back the defaults recorded before the last move; verify by readback."""
    history = _read_history()
    if not history:
        return {"ok": False, "error": "no recorded default output change"}
    with (api or CoreAudio()) as core:
        active = {e["id"] for e in core.endpoints()}
        errors = {}
        for role in history["roles"]:
            previous = history["before"][role]["id"]
            if previous not in active:
                errors[role] = "previous device is not active"
                continue
            try:
                core.set_default(previous, role)
            except Exception as exc:
                errors[role] = str(exc)
        _, after = _snapshot(core)
    verified = not errors and all(after[r]["id"] == history["before"][r]["id"] for r in history["roles"])
    _write_history({**history, "state": "restored" if verified else "restore_unverified",
                    "restored_after": after, "restore_errors": errors})
    return {"ok": verified, "readback_verified": verified, "after": after, "errors": errors,
            "audio_stream_opened": False}

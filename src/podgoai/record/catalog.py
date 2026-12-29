"""User presets for the recorder. The window does not keep USB open."""

from __future__ import annotations

import json
import os
import sys

from podgoai.record.takes import takes_dir
from podgoai.tone.clone import is_work_name
from podgoai.tone.common import slot_label


def catalog_path():
    return takes_dir() / "preset-catalog.json"


def load_catalog() -> list[dict]:
    path = catalog_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return visible_presets(data.get("presets") or [])


def save_catalog(presets) -> None:
    path = catalog_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"presets": visible_presets(presets)}, indent=2),
        encoding="utf-8",
    )


def visible_presets(presets) -> list[dict]:
    """Drop unused New Preset slots and temporary clones. Keep the name that was read."""
    kept = []
    seen = set()
    for item in presets or []:
        name = " ".join(str(item.get("name") or "").split())
        label = str(item.get("slot_label") or "").strip()
        if not name or not label or name == "New Preset" or is_work_name(name):
            continue
        record = {
            "setlist": str(item.get("setlist") or "user"),
            "slot": int(item["slot"]),
            "slot_label": label,
            "name": name,
        }
        key = (record["setlist"], record["slot"])
        if key in seen:
            continue
        seen.add(key)
        kept.append(record)
    return kept


def edit_is_running() -> bool:
    """Check the other editor without opening the pedal or a console window."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if not snapshot or snapshot == wintypes.HANDLE(-1).value:
        return False
    try:
        entry = ProcessEntry()
        entry.dwSize = ctypes.sizeof(ProcessEntry)
        if not kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            return False
        while True:
            name = entry.szExeFile.split("\x00", 1)[0].lower().replace(" ", "")
            if name == "podgoedit.exe":
                return True
            if not kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                return False
    finally:
        kernel32.CloseHandle(snapshot)


def read_user_presets_result() -> dict:
    """Return a fresh catalog or a cache with an explicit connection state."""
    cached = load_catalog()
    if os.environ.get("PODGOAI_SKIP_PRESET_USB") == "1":
        return {"status": "offline", "presets": cached, "message": ""}
    if edit_is_running():
        return {
            "status": "busy", "presets": cached,
            "message": "POD Go Edit is running. Please check for unsaved edits and close it. "
            "It will not be force-closed, and the connection will be rechecked automatically shortly.",
        }
    try:
        from podgoai.pedal.usb_transport import list_devices
        from podgoai.tone.control import PodGoControl

        connected = list_devices()
        if not connected:
            return {
                "status": "disconnected", "presets": cached,
                "message": "Please check POD Go USB connection and power. Will recheck automatically shortly.",
            }
        if len(connected) > 1:
            return {
                "status": "selection_required", "presets": [],
                "message": "Multiple Line 6 devices detected. Audio input can be selected, "
                           "but automatic preset connection is paused until device pairing is confirmed.",
            }
        pedal = PodGoControl()
        try:
            pedal.open()
            listed = pedal.list_presets("user")
            active_state = pedal.device.active_state()
        finally:
            pedal.close()
    except Exception as exc:
        return {
            "status": "error", "presets": cached,
            "message": "Could not read POD Go preset list. If POD Go Edit or another control program is open, "
            "please save and close it or release USB control. Will recheck automatically shortly.",
            "detail": str(exc),
        }
    presets = visible_presets(
        {**item, "setlist": "user"} for item in listed.get("presets", [])
    )
    try:
        save_catalog(presets)
    except OSError as exc:
        return {"status": "error", "presets": presets,
                "message": "Read the preset list, but could not save to the cache file.", "detail": str(exc)}
    active = {
        "setlist": "user" if active_state.setlist == 1 else str(active_state.setlist),
        "slot": active_state.slot,
        "slot_label": slot_label(active_state.slot),
        "name": active_state.name,
    }
    return {"status": "connected", "presets": presets, "message": "", "active": active}


def read_user_presets() -> list[dict]:
    """Compatibility helper for callers that only need the cached/fresh list."""
    return read_user_presets_result()["presets"]

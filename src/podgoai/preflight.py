"""Local Windows setup checks for POD Go USB control and audio.

Read-only: never opens the POD Go vendor interface or an audio stream. Each
check reports pass / warn / fail / unknown / manual with a fix the user (or a
confirmed or standing-consented fix action) can apply. A passing list does not prove the
pedal answers; pedal_response reports the server's last observed USB result.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from typing import Any, Callable

VID_PID = "VID_0E41&PID_4247"
SELECTIVE_SUSPEND = (
    "2a737441-1930-4402-8d77-b2bebba308a3",
    "48e6b7a6-50f5-4782-a5d4-53bb8f07e226",
)
COMPETING_APPS = ("pod go edit", "hx edit", "line 6 updater", "line 6 monkey")
FIX_ACTIONS = ("usb_selective_suspend_off", "default_output_off_podgo", "audio_format_48k_24bit")
CONSENT = "windows-fix-consent.json"


def _check(check_id: str, title: str, status: str, detail: str, fix: str = "",
           fix_action: str | None = None, **extra: Any) -> dict:
    return {"id": check_id, "title": title, "status": status, "detail": detail,
            "fix": fix, "fix_action": fix_action, **extra}


def _run(args: list[str], timeout: float = 10.0) -> str:
    from podgoai.win_process import hidden_kwargs
    done = subprocess.run(args, capture_output=True, timeout=timeout, **hidden_kwargs())
    for encoding in ("utf-8", "mbcs" if sys.platform == "win32" else "latin-1"):
        try:
            return done.stdout.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return done.stdout.decode("latin-1")


# --- Windows device tree -------------------------------------------------

def _cfgmgr():
    import ctypes
    from ctypes import wintypes
    cfg = ctypes.WinDLL("cfgmgr32")
    cfg.CM_Locate_DevNodeW.argtypes = [ctypes.POINTER(wintypes.DWORD), wintypes.LPCWSTR, wintypes.ULONG]
    cfg.CM_Get_Parent.argtypes = [ctypes.POINTER(wintypes.DWORD), wintypes.DWORD, wintypes.ULONG]
    cfg.CM_Get_Device_IDW.argtypes = [wintypes.DWORD, wintypes.LPWSTR, wintypes.ULONG, wintypes.ULONG]
    cfg.CM_Get_DevNode_Registry_PropertyW.argtypes = [
        wintypes.DWORD, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG), ctypes.c_void_p,
        ctypes.POINTER(wintypes.ULONG), wintypes.ULONG]
    cfg.CM_Get_Device_Interface_List_SizeW.argtypes = [
        ctypes.POINTER(wintypes.ULONG), ctypes.c_void_p, wintypes.LPCWSTR, wintypes.ULONG]
    cfg.CM_Get_Device_Interface_ListW.argtypes = [
        ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_void_p, wintypes.ULONG, wintypes.ULONG]
    return cfg


def _present_instances(prefix: str) -> list[str]:
    """Present device instance IDs under Enum\\USB whose key starts with prefix."""
    import ctypes
    from ctypes import wintypes
    import winreg
    cfg = _cfgmgr()
    found = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Enum\USB") as usb:
        index = 0
        while True:
            try:
                name = winreg.EnumKey(usb, index)
            except OSError:
                break
            index += 1
            if name.upper() != prefix.upper():
                continue
            with winreg.OpenKey(usb, name) as device:
                sub = 0
                while True:
                    try:
                        instance = winreg.EnumKey(device, sub)
                    except OSError:
                        break
                    sub += 1
                    device_id = f"USB\\{name}\\{instance}"
                    node = wintypes.DWORD()
                    if cfg.CM_Locate_DevNodeW(ctypes.byref(node), device_id, 0) == 0:
                        found.append(device_id)
    return found


def _service(device_id: str) -> str | None:
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            "SYSTEM\\CurrentControlSet\\Enum\\" + device_id) as key:
            return str(winreg.QueryValueEx(key, "Service")[0])
    except OSError:
        return None


def _port_info(device_id: str) -> dict:
    """Hub/port of a present USB device and whether its connector is USB 3 capable.

    A high-speed device on a USB 3 connector enumerates on the xHCI USB 2 port
    that has a SuperSpeed companion; a USB 2-only connector has none.
    """
    import ctypes
    from ctypes import wintypes
    cfg = _cfgmgr()
    node = wintypes.DWORD()
    if cfg.CM_Locate_DevNodeW(ctypes.byref(node), device_id, 0):
        raise OSError("device node not present")
    port = wintypes.ULONG()
    size = wintypes.ULONG(ctypes.sizeof(port))
    if cfg.CM_Get_DevNode_Registry_PropertyW(node, 0x1D, None, ctypes.byref(port), ctypes.byref(size), 0):
        raise OSError("port address unavailable")
    parent = wintypes.DWORD()
    if cfg.CM_Get_Parent(ctypes.byref(parent), node, 0):
        raise OSError("parent hub unavailable")
    buffer = ctypes.create_unicode_buffer(512)
    cfg.CM_Get_Device_IDW(parent, buffer, 512, 0)
    hub_id = buffer.value
    location = ctypes.create_unicode_buffer(256)
    size = wintypes.ULONG(ctypes.sizeof(location))
    cfg.CM_Get_DevNode_Registry_PropertyW(node, 0x0E, None, location, ctypes.byref(size), 0)
    info = {"hub": hub_id, "port": int(port.value), "location": location.value,
            "root_hub": hub_id.upper().startswith("USB\\ROOT_HUB")}

    class GUID(ctypes.Structure):
        _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]
    hub_guid = GUID(0xF18A0E88, 0xC30C, 0x11D0, (ctypes.c_ubyte * 8)(0x88, 0x15, 0x00, 0xA0, 0xC9, 0x06, 0xBE, 0xD8))
    length = wintypes.ULONG()
    if cfg.CM_Get_Device_Interface_List_SizeW(ctypes.byref(length), ctypes.byref(hub_guid), hub_id, 0):
        raise OSError("hub interface size unavailable")
    paths = ctypes.create_unicode_buffer(max(1, length.value))
    if cfg.CM_Get_Device_Interface_ListW(ctypes.byref(hub_guid), hub_id, paths, length.value, 0):
        raise OSError("hub interface unavailable")
    path = paths.value
    if not path:
        raise OSError("hub interface path empty")

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                   wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                       ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateFileW(path, 0x40000000, 0x2, None, 3, 0, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        raise OSError(f"hub open failed ({ctypes.get_last_error()})")
    try:
        class Connector(ctypes.Structure):
            _fields_ = [("index", wintypes.ULONG), ("actual", wintypes.ULONG), ("props", wintypes.ULONG),
                        ("companion_index", wintypes.USHORT), ("companion_port", wintypes.USHORT),
                        ("link", wintypes.WCHAR * 256)]
        connector = Connector(index=port.value)
        returned = wintypes.DWORD()
        if kernel.DeviceIoControl(handle, 0x220458, ctypes.byref(connector), ctypes.sizeof(connector),
                                  ctypes.byref(connector), ctypes.sizeof(connector), ctypes.byref(returned), None):
            info["usb3_companion_port"] = int(connector.companion_port)
            info["usb3_capable_connector"] = connector.companion_port != 0
            info["user_connectable"] = bool(connector.props & 1)
            info["type_c"] = bool(connector.props & 8)

        class ConnectionV2(ctypes.Structure):
            _fields_ = [("index", wintypes.ULONG), ("length", wintypes.ULONG),
                        ("protocols", wintypes.ULONG), ("flags", wintypes.ULONG)]
        connection = ConnectionV2(index=port.value, length=16, protocols=0x7)
        if kernel.DeviceIoControl(handle, 0x22045C, ctypes.byref(connection), 16,
                                  ctypes.byref(connection), 16, ctypes.byref(returned), None):
            info["port_protocols"] = [n for bit, n in ((1, "1.1"), (2, "2.0"), (4, "3.x")) if connection.protocols & bit]
            info["operating_superspeed"] = bool(connection.flags & 1)
    finally:
        kernel.CloseHandle(handle)
    return info


# --- checks ---------------------------------------------------------------

def check_pedal_enumerated() -> dict:
    title = "POD Go visible on USB"
    from podgoai.pedal.usb_transport import list_devices
    devices = list_devices()
    if not devices:
        return _check("pedal_enumerated", title, "fail", "No POD Go with a vendor interface is visible.",
                      "Power on the POD Go and connect its USB cable directly to the PC.")
    if len(devices) > 1:
        return _check("pedal_enumerated", title, "warn",
                      f"{len(devices)} Line 6 devices are connected; each control needs an explicit bus/address.",
                      "Disconnect the pedals you are not using.",
                      devices=[str(d) for d in devices])
    return _check("pedal_enumerated", title, "pass", str(devices[0]))


def check_control_driver() -> dict:
    title = "Control interface driver (WinUSB)"
    instances = _present_instances(VID_PID + "&MI_00")
    if not instances:
        return _check("control_driver", title, "unknown", "POD Go control interface (MI_00) is not present.",
                      "Connect the POD Go, then check again.")
    services = sorted({_service(i) or "none" for i in instances})
    if all(s.lower() == "winusb" for s in services):
        return _check("control_driver", title, "pass", "MI_00 uses WinUSB.")
    return _check("control_driver", title, "fail", f"MI_00 driver service: {', '.join(services)}.",
                  "Reinstall the Line 6 POD Go driver (installed with POD Go Edit), then reconnect the pedal.")


def check_usb_port() -> dict:
    title = "USB port (USB 2.0, direct)"
    instances = [i for i in _present_instances(VID_PID)]
    if not instances:
        return _check("usb_port", title, "unknown", "POD Go is not present.", "Connect the POD Go, then check again.")
    info = _port_info(instances[0])
    where = info.get("location") or f"port {info['port']}"
    if not info["root_hub"]:
        return _check("usb_port", title, "warn", f"POD Go is behind an external hub ({where}).",
                      "Connect the POD Go directly to a rear USB 2.0 port on the PC.", port=info)
    capable = info.get("usb3_capable_connector")
    if capable is None:
        return _check("usb_port", title, "unknown", f"Connected directly ({where}); connector type unknown.",
                      "If the port is blue or marked SS, move the cable to a USB 2.0 port.", port=info)
    if capable:
        return _check("usb_port", title, "warn",
                      f"Connected directly to a USB 3 capable connector ({where}).",
                      "Line 6 users report fewer dropouts on a USB 2.0 port. Move the cable to a "
                      "rear USB 2.0 (usually black) port, then check again.", port=info)
    return _check("usb_port", title, "pass", f"Connected directly to a USB 2.0 connector ({where}).", port=info)


def selective_suspend_state() -> dict:
    out = _run(["powercfg", "/q", "SCHEME_CURRENT", *SELECTIVE_SUSPEND])
    values = re.findall(r":\s*0x([0-9a-fA-F]{8})", out)
    if len(values) < 2:
        raise OSError("powercfg output was not recognized")
    return {"ac": int(values[-2], 16), "dc": int(values[-1], 16)}


def check_selective_suspend() -> dict:
    title = "USB selective suspend"
    state = selective_suspend_state()
    on = [k.upper() for k, v in state.items() if v]
    if not on:
        return _check("usb_selective_suspend", title, "pass", "Disabled on AC and battery.")
    return _check("usb_selective_suspend", title, "warn", f"Enabled on {' and '.join(on)} power.",
                  "Disable USB selective suspend in the current power plan.",
                  fix_action="usb_selective_suspend_off")


def _process_names() -> list[str]:
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_void_p), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("priority", ctypes.c_long), ("flags", wintypes.DWORD),
                    ("exe", wintypes.WCHAR * 260)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel.CreateToolhelp32Snapshot(0x2, 0)
    if snapshot in (None, wintypes.HANDLE(-1).value):
        raise OSError("process snapshot failed")
    names = []
    try:
        entry = Entry(size=ctypes.sizeof(Entry))
        ok = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            names.append(entry.exe)
            ok = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    return names


def check_competing_apps() -> dict:
    title = "No other Line 6 control app"
    names = sorted({n for n in _process_names() if any(app in n.lower() for app in COMPETING_APPS)})
    if names:
        return _check("competing_apps", title, "fail", "Running: " + ", ".join(names),
                      "Close these apps; only one program can hold the POD Go USB interface.")
    return _check("competing_apps", title, "pass", "POD Go Edit / HX Edit / Line 6 Updater are not running.")


def check_default_output() -> dict:
    title = "Windows default output is not POD Go"
    from podgoai.record import default_output
    status = default_output.status()
    if not status.get("applicable"):
        return _check("default_output", title, "unknown", "Not applicable on this platform.")
    if status.get("podgo_is_default"):
        roles = [r for r, d in status["defaults"].items() if d.get("podgo")]
        return _check("default_output", title, "warn",
                      f"POD Go is the Windows default output for: {', '.join(roles)}. "
                      "Measurement streams can then fail with -9996.",
                      "Move those default roles to another output (restorable).",
                      fix_action="default_output_off_podgo")
    return _check("default_output", title, "pass", "Another device is the Windows default output.")


def check_audio_format() -> dict:
    title = "POD Go audio format 24-bit / 48 kHz"
    manual = ("Sound settings > POD Go (playback and recording) > Properties > Advanced: "
              "select 24 bit, 48000 Hz and Apply.")
    from podgoai.record import audio_format
    status = audio_format.status()
    rows = status.get("endpoints") or []
    if not status.get("applicable") or not rows:
        return _check("audio_format", title, "manual",
                      "No active POD Go endpoint format could be read; confirm it by hand.", manual)
    def describe(row):
        fmt = row.get("format")
        shown = f"{fmt['valid_bits']}-bit / {fmt['rate']} Hz" if fmt else "unreadable"
        return f"{row['flow']} {shown}"
    detail = ", ".join(describe(r) for r in rows)
    if any(r.get("format") is None for r in rows):
        return _check("audio_format", title, "manual", detail, manual, endpoints=rows)
    if status["all_meet_target"]:
        return _check("audio_format", title, "pass", detail, endpoints=rows)
    return _check("audio_format", title, "warn", detail,
                  "Set POD Go playback and recording to 24-bit / 48 kHz (restorable).",
                  fix_action="audio_format_48k_24bit", endpoints=rows)


def check_pedal_response(last: dict | None) -> dict:
    title = "POD Go answers the control handshake"
    if not last:
        return _check("pedal_response", title, "unknown", "No USB result observed yet.",
                      "Ask the agent for podgo_status, then check again.")
    if last.get("connected"):
        return _check("pedal_response", title, "pass", "The last status read succeeded.")
    error = str(last.get("error") or "")
    if not error:
        return _check("pedal_response", title, "unknown", "No USB result observed yet.",
                      "Ask the agent for podgo_status, then check again.")
    if "timed out" in error.lower() or "10060" in error:
        fix = ("The pedal is visible but does not answer. Unplug and replug the USB cable, "
               "or switch the POD Go off and on.")
    elif "access denied" in error.lower() or "claim" in error.lower():
        fix = "Another program holds the interface. Close POD Go Edit and check again."
    elif "no line 6 device" in error.lower():
        fix = "Connect and power on the POD Go."
    else:
        fix = "Unplug and replug the USB cable, then check again."
    return _check("pedal_response", title, "fail", error, fix)


CHECKS: tuple[Callable[[], dict], ...] = (
    check_pedal_enumerated, check_control_driver, check_usb_port, check_competing_apps,
    check_selective_suspend, check_default_output, check_audio_format,
)


def run(last_usb: dict | None = None) -> dict:
    """Run every check in order; a check that raises becomes unknown."""
    results = []
    if sys.platform != "win32":
        return {"ok": False, "applicable": False, "checks": [], "checked_at": time.time()}
    for check in CHECKS:
        try:
            results.append(check())
        except Exception as exc:
            name = check.__name__.removeprefix("check_")
            results.append(_check(name, name.replace("_", " "), "unknown", f"Check failed: {exc}"))
    results.append(check_pedal_response(last_usb))
    counts = {s: sum(1 for r in results if r["status"] == s)
              for s in ("pass", "warn", "fail", "unknown", "manual")}
    return {"ok": counts["fail"] == 0, "applicable": True, "counts": counts,
            "checks": results, "standing_consent": standing_consent(), "checked_at": time.time()}


def _consent_path():
    from podgoai.record.takes import takes_dir
    return takes_dir() / CONSENT


def standing_consent() -> list[str]:
    """Fix actions the user allowed once for all later calls; unreadable means none."""
    try:
        import json
        stored = json.loads(_consent_path().read_text(encoding="utf-8"))
        return [a for a in stored.get("actions", []) if a in FIX_ACTIONS]
    except (OSError, ValueError, AttributeError):
        return []


def remember_consent(actions: list[str]) -> list[str]:
    import json
    import os
    unknown = [a for a in actions if a not in FIX_ACTIONS]
    if unknown:
        raise ValueError("fix must be one of: " + ", ".join(FIX_ACTIONS))
    merged = sorted(set(standing_consent()) | set(actions))
    path = _consent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps({"actions": merged, "updated": time.time()}, indent=2),
                         encoding="utf-8")
    os.replace(temporary, path)
    if standing_consent() != merged:
        raise OSError("standing consent read back differently from what was written")
    return merged


def apply_all(allowed: list[str], last_usb: dict | None = None) -> dict:
    """Apply each pending fix whose action is allowed; one attempt each, then re-check."""
    before = run(last_usb)
    pending = [c["fix_action"] for c in before["checks"]
               if c["status"] == "warn" and c.get("fix_action") in allowed]
    applied = {action: apply_fix(action) for action in pending}
    after = run(last_usb)
    return {"ok": all(r.get("ok") for r in applied.values()), "applied": applied,
            "skipped": [c["fix_action"] for c in before["checks"]
                        if c["status"] == "warn" and c.get("fix_action")
                        and c["fix_action"] not in allowed],
            "after": after}


def apply_fix(action: str) -> dict:
    """Apply one fix the user explicitly confirmed; verified by readback."""
    if action == "usb_selective_suspend_off":
        before = selective_suspend_state()
        errors = []
        for flag in ("/setacvalueindex", "/setdcvalueindex"):
            done = subprocess.run(["powercfg", flag, "SCHEME_CURRENT", *SELECTIVE_SUSPEND, "0"],
                                  capture_output=True, timeout=10, **_hidden())
            if done.returncode:
                errors.append(f"{flag} exit {done.returncode}")
        subprocess.run(["powercfg", "/setactive", "SCHEME_CURRENT"], capture_output=True, timeout=10, **_hidden())
        after = selective_suspend_state()
        verified = after == {"ac": 0, "dc": 0}
        return {"ok": verified, "action": action, "before": before, "after": after,
                "readback_verified": verified, "errors": errors,
                **({} if verified else {"next": "Run the same powercfg change from an administrator terminal."})}
    if action == "default_output_off_podgo":
        from podgoai.record import default_output
        return {"action": action, **default_output.move_off_podgo()}
    if action == "audio_format_48k_24bit":
        from podgoai.record import audio_format
        return {"action": action, **audio_format.set_target()}
    raise ValueError("fix must be one of: " + ", ".join(FIX_ACTIONS))


def _hidden() -> dict:
    from podgoai.win_process import hidden_kwargs
    return hidden_kwargs()

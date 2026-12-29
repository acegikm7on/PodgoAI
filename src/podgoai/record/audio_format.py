"""Windows shared-mode format of the POD Go endpoints, read and set through Core Audio.

Reads the device format Windows stores for each active POD Go playback and
recording endpoint without opening an audio stream. Setting uses the same
undocumented policy interface as the Sound control panel; it is one attempt per
endpoint, verified by readback, and the previous formats are recorded so they
can be put back. It never opens or retries audio.
"""
from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import time
import uuid

RATE = 48000
BITS = 24
HISTORY = "audio-format-history.json"
_PCM = "{00000001-0000-0010-8000-00AA00389B71}"
_FLOAT = "{00000003-0000-0010-8000-00AA00389B71}"


def is_podgo(name):
    return "podgo" in str(name or "").casefold().replace(" ", "")


def parse(raw: bytes) -> dict:
    """WAVEFORMATEX / WAVEFORMATEXTENSIBLE bytes as a plain dict."""
    tag, channels, rate, avg, align, bits, extra = struct.unpack_from("<HHIIHHH", raw)
    fmt = {"tag": tag, "channels": channels, "rate": rate, "bits": bits, "block_align": align,
           "valid_bits": bits, "channel_mask": None, "subformat": None}
    if tag == 0xFFFE and extra >= 22 and len(raw) >= 40:
        fmt["valid_bits"], fmt["channel_mask"] = struct.unpack_from("<HI", raw, 18)
        fmt["subformat"] = _guid_text(raw[24:40])
    return fmt


def build(channels: int, rate: int, bits: int, valid_bits: int, channel_mask: int, subformat: str) -> bytes:
    align = channels * bits // 8
    return struct.pack("<HHIIHHHHI", 0xFFFE, channels, rate, rate * align, align, bits, 22,
                       valid_bits, channel_mask) + _guid_bytes(subformat)


def _guid_text(raw: bytes) -> str:
    return "{" + str(uuid.UUID(bytes_le=bytes(raw))).upper() + "}"


def _guid_bytes(text: str) -> bytes:
    return uuid.UUID(text.strip("{}")).bytes_le


def meets_target(fmt: dict | None) -> bool:
    return bool(fmt) and fmt["rate"] == RATE and fmt["valid_bits"] == BITS and (
        fmt["subformat"] in (None, _PCM) and fmt["tag"] in (1, 0xFFFE))


class CoreAudio:
    """Thin comtypes adapter; replaced by a fake in tests."""

    def __enter__(self):
        import comtypes
        from comtypes import COMMETHOD, GUID, IUnknown
        from ctypes import HRESULT, POINTER
        from ctypes.wintypes import BOOL, LPCWSTR
        from pycaw.constants import CLSID_CPolicyConfigClient

        class IPolicyConfigFormat(IUnknown):
            # Windows 7+ IPolicyConfig vtable order; pycaw leaves these slots unnamed.
            _iid_ = GUID("{f8679f50-850a-41cf-9c72-430f290290c8}")
            _methods_ = (
                COMMETHOD([], HRESULT, "GetMixFormat", (["in"], LPCWSTR, "id"),
                          (["out"], POINTER(ctypes.c_void_p), "fmt")),
                COMMETHOD([], HRESULT, "GetDeviceFormat", (["in"], LPCWSTR, "id"),
                          (["in"], BOOL, "default"), (["out"], POINTER(ctypes.c_void_p), "fmt")),
                COMMETHOD([], HRESULT, "ResetDeviceFormat", (["in"], LPCWSTR, "id")),
                COMMETHOD([], HRESULT, "SetDeviceFormat", (["in"], LPCWSTR, "id"),
                          (["in"], ctypes.c_void_p, "endpoint"), (["in"], ctypes.c_void_p, "mix")),
            )

        self._uninit = False
        try:
            comtypes.CoInitialize()
            self._uninit = True
        except OSError:
            pass
        self._policy = comtypes.CoCreateInstance(CLSID_CPolicyConfigClient, IPolicyConfigFormat,
                                                 comtypes.CLSCTX_ALL)
        return self

    def __exit__(self, *exc):
        self._policy = None
        if self._uninit:
            import comtypes
            comtypes.CoUninitialize()

    def endpoints(self):
        from pycaw.constants import DEVICE_STATE, EDataFlow
        from pycaw.pycaw import AudioUtilities
        found = []
        for flow, name in ((EDataFlow.eRender, "playback"), (EDataFlow.eCapture, "recording")):
            for device in AudioUtilities.GetAllDevices(flow.value, DEVICE_STATE.ACTIVE.value):
                if device.id:
                    found.append({"id": device.id, "name": device.FriendlyName or "", "flow": name})
        return found

    def _read(self, pointer):
        try:
            size = 18 + struct.unpack("<H", ctypes.string_at(pointer + 16, 2))[0]
            return ctypes.string_at(pointer, size)
        finally:
            ctypes.windll.ole32.CoTaskMemFree(ctypes.c_void_p(pointer))

    def device_format(self, device_id):
        return self._read(self._policy.GetDeviceFormat(device_id, False))

    def mix_format(self, device_id):
        return self._read(self._policy.GetMixFormat(device_id))

    def set_format(self, device_id, endpoint: bytes, mix: bytes):
        a = ctypes.create_string_buffer(endpoint, len(endpoint))
        b = ctypes.create_string_buffer(mix, len(mix))
        self._policy.SetDeviceFormat(device_id, ctypes.addressof(a), ctypes.addressof(b))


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


def _snapshot(core):
    rows = []
    for endpoint in core.endpoints():
        if not is_podgo(endpoint["name"]):
            continue
        row = dict(endpoint)
        try:
            row["format"] = parse(core.device_format(endpoint["id"]))
        except Exception as exc:
            row["format"], row["error"] = None, str(exc)[:200]
        row["meets_target"] = meets_target(row["format"])
        rows.append(row)
    return rows


def status(api=None):
    if sys.platform != "win32" and api is None:
        return {"ok": True, "applicable": False, "endpoints": []}
    with (api or CoreAudio()) as core:
        rows = _snapshot(core)
    return {"ok": True, "applicable": True, "endpoints": rows, "target": {"rate": RATE, "bits": BITS},
            "all_meet_target": bool(rows) and all(r["meets_target"] for r in rows),
            "audio_stream_opened": False}


def set_target(api=None):
    """Set every POD Go endpoint that differs to 24-bit/48 kHz PCM; verify by readback."""
    with (api or CoreAudio()) as core:
        before = _snapshot(core)
        if not before:
            return {"ok": False, "changed": False, "error": "no active POD Go audio endpoint",
                    "audio_stream_opened": False}
        changing = [r for r in before if not r["meets_target"] and r["format"]]
        unreadable = [r for r in before if not r["format"]]
        if not changing:
            return {"ok": not unreadable, "changed": False, "endpoints": before,
                    "reason": "already 24-bit/48 kHz" if not unreadable else "format unreadable",
                    "audio_stream_opened": False}
        _write_history({"time": time.time(), "state": "pending",
                        "before": [{k: r[k] for k in ("id", "name", "flow", "format")} for r in changing]})
        errors = {}
        for row in changing:
            fmt = row["format"]
            mask = fmt["channel_mask"] or (0x3 if fmt["channels"] == 2 else 0x4)
            try:
                core.set_format(row["id"],
                                build(fmt["channels"], RATE, BITS, BITS, mask, _PCM),
                                build(fmt["channels"], RATE, 32, 32, mask, _FLOAT))
            except Exception as exc:
                errors[row["id"]] = str(exc)[:200]
        after = _snapshot(core)
    verified = not unreadable and all(r["meets_target"] for r in after)
    _write_history({"time": time.time(), "state": "verified" if verified else "unverified",
                    "before": [{k: r[k] for k in ("id", "name", "flow", "format")} for r in changing],
                    "after": after, "errors": errors})
    result = {"ok": verified, "changed": True, "readback_verified": verified,
              "before": before, "after": after, "errors": errors,
              "audio_stream_opened": False, "audio_retry": False}
    if not verified:
        result["next"] = ("Sound settings > POD Go (playback and recording) > Properties > Advanced: "
                          "select 24 bit, 48000 Hz and Apply.")
    return result


def restore(api=None):
    """Put back the formats recorded before the last change; verify by readback."""
    history = _read_history()
    if not history:
        return {"ok": False, "error": "no recorded audio format change"}
    with (api or CoreAudio()) as core:
        errors = {}
        for row in history["before"]:
            fmt = row["format"]
            mask = fmt["channel_mask"] or (0x3 if fmt["channels"] == 2 else 0x4)
            try:
                core.set_format(row["id"],
                                build(fmt["channels"], fmt["rate"], fmt["bits"], fmt["valid_bits"], mask,
                                      fmt["subformat"] or _PCM),
                                build(fmt["channels"], fmt["rate"], 32, 32, mask, _FLOAT))
            except Exception as exc:
                errors[row["id"]] = str(exc)[:200]
        after = {r["id"]: r["format"] for r in _snapshot(core)}
    verified = not errors and all(
        after.get(r["id"]) and after[r["id"]]["rate"] == r["format"]["rate"]
        and after[r["id"]]["valid_bits"] == r["format"]["valid_bits"] for r in history["before"])
    _write_history({**history, "state": "restored" if verified else "restore_unverified",
                    "restored_after": after, "restore_errors": errors})
    return {"ok": verified, "readback_verified": verified, "after": after, "errors": errors,
            "audio_stream_opened": False}

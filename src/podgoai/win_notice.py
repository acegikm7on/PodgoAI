"""Short Windows desktop notices without spawning a console."""

from __future__ import annotations

import logging
import sys

log = logging.getLogger(__name__)

NOTICE_SECONDS = 3
_ICONS = {"info": 0x00000040, "warning": 0x00000030}


def show_notice(
    message: str,
    title: str = "POD Go",
    *,
    seconds: int = NOTICE_SECONDS,
    icon: str = "info",
) -> bool:
    """Show a timed MessageBox when MessageBoxTimeoutW is available.

    Returns True when a popup was shown. If the timeout API is missing, skip the
    popup and leave durable job/USB events for status/Monitor instead.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        user32 = ctypes.windll.user32
        timeout = getattr(user32, "MessageBoxTimeoutW", None)
        if timeout is None:
            log.info("MessageBoxTimeoutW unavailable; skipping desktop notice: %s", title)
            return False
        timeout.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint,
            ctypes.c_ushort,
            ctypes.c_uint,
        ]
        timeout.restype = ctypes.c_int
        # icon | MB_SETFOREGROUND | MB_TOPMOST
        flags = _ICONS.get(icon, _ICONS["info"]) | 0x00010000 | 0x00040000
        timeout(None, message, title, flags, 0, max(1, int(seconds)) * 1000)
        return True
    except Exception:
        log.exception("desktop notice failed")
        return False

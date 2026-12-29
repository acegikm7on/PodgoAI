"""Launch the read-only Monitor (requires MCP server already running)."""

from __future__ import annotations

import ctypes
import logging
import os
import sys

log = logging.getLogger(__name__)

_MONITOR_SLOT = "Local\\PodgoAI-Monitor"
_monitor_slot = None


def claim_monitor_slot() -> bool:
    """One Monitor window per user session."""
    global _monitor_slot
    if sys.platform != "win32":
        if _monitor_slot is not None:
            return False
        _monitor_slot = object()
        return True
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.CreateMutexW(None, False, _MONITOR_SLOT)
    if not handle:
        raise OSError("CreateMutexW failed for Monitor")
    if ctypes.get_last_error() == 183:
        kernel32.CloseHandle(handle)
        return False
    _monitor_slot = handle
    return True


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    url = "http://127.0.0.1:8765/monitor/state"
    theme_choice = "system"
    for arg in args:
        if arg.startswith("http"):
            url = arg
        elif arg in ("light", "dark", "system"):
            theme_choice = arg
    if not claim_monitor_slot():
        print("PodgoAI Monitor is already running.", file=sys.stderr)
        return 0
    # Test runs set this so Qt has no screen. A user launch must show a real window.
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and not os.environ.get("PYTEST_CURRENT_TEST"):
        os.environ.pop("QT_QPA_PLATFORM", None)
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            "PodgoAI Monitor needs PySide6. Install with: pip install -e \".[ui]\"",
            file=sys.stderr,
        )
        return 1
    from .window import MonitorWindow

    app = QApplication(sys.argv if argv is None else [sys.argv[0], *args])
    app.setApplicationName("PodgoAI Monitor")
    window = MonitorWindow(url=url, theme_choice=theme_choice)
    window.show()
    window.raise_()
    window.activateWindow()
    if sys.platform == "win32":
        hwnd = int(window.winId())
        user32 = ctypes.windll.user32
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
    print(
        "PodgoAI Monitor is read-only. MCP must be running at "
        "http://127.0.0.1:8765 — this window never opens USB.",
        flush=True,
    )
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

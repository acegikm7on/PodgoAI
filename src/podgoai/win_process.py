"""Start Windows console tools without a flashing console window."""

from __future__ import annotations

import subprocess
import sys


def hidden_kwargs() -> dict:
    """Hide conhost for powershell/tasklist-style children. GUI windows are unaffected."""
    if sys.platform != "win32":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": startupinfo,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }

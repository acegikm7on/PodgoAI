"""Tell the person at the PC to replug the pedal when USB will not open."""

from __future__ import annotations

import logging
import os
import sys
import time
import threading

from podgoai.pedal.usb_transport import failure_kind

log = logging.getLogger(__name__)

_last_prompt = 0.0
_prompt_guard = threading.Lock()
_prompt_active = False
_PROMPT_GAP_SECONDS = 30

_CAUSE = {
    "not found": "POD Go is not visible on USB.",
    "interface held": "Another program is holding the POD Go USB interface.",
    "no answer": "POD Go is visible, but not responding.",
    "other": "POD Go USB connection failed.",
}


def replug_message(exc: BaseException) -> str:
    """English text for the replug dialog."""
    cause = _CAUSE[failure_kind(exc)]
    return (
        f"{cause}\n\n"
        "Please close control software such as POD Go Edit.\n"
        "If it still does not connect, unplug and replug the USB cable.\n"
        "Even without closing this notice, MCP returns an error and can accept the next request.\n\n"
        f"{exc}"
    )


def offer_replug(exc: BaseException) -> bool:
    """Queue one notice without waiting for user input; never block the caller."""
    global _last_prompt
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("PODGOAI_NO_USB_POPUP") == "1":
        return False
    if sys.platform != "win32":
        log.warning("USB reconnect prompt is only shown on Windows: %s", exc)
        return False
    global _prompt_active
    with _prompt_guard:
        now = time.monotonic()
        if _prompt_active or now - _last_prompt < _PROMPT_GAP_SECONDS:
            return False
        _last_prompt = now
        _prompt_active = True
    message = replug_message(exc)
    log.error("USB reconnect notice pid=%s kind=%s: %s", os.getpid(), failure_kind(exc), exc)

    def show():
        global _prompt_active
        try:
            from podgoai.win_notice import show_notice
            show_notice(message, "POD Go USB", icon="warning")
        except Exception:
            log.exception("USB notice could not be displayed")
        finally:
            with _prompt_guard:
                _prompt_active = False
    try:
        threading.Thread(target=show, name="podgo-usb-notice", daemon=True).start()
    except Exception:
        with _prompt_guard:
            _prompt_active = False
        log.exception("USB notice thread could not start")
        return False
    return True

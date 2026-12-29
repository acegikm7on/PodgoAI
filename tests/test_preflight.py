import sys

import pytest

from podgoai import monitor_state as ms
from podgoai import preflight


@pytest.fixture(autouse=True)
def _windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    ms.reset_for_tests()
    yield
    ms.reset_for_tests()


def test_run_orders_checks_and_turns_exceptions_into_unknown(monkeypatch):
    def ok():
        return preflight._check("a", "A", "pass", "fine")

    def warn():
        return preflight._check("b", "B", "warn", "meh", "do it", fix_action="usb_selective_suspend_off")

    def check_broken():
        raise OSError("boom")

    monkeypatch.setattr(preflight, "CHECKS", (ok, warn, check_broken))
    result = preflight.run({"connected": True})
    assert [c["id"] for c in result["checks"]] == ["a", "b", "broken", "pedal_response"]
    assert result["checks"][2]["status"] == "unknown"
    assert "boom" in result["checks"][2]["detail"]
    assert result["counts"] == {"pass": 2, "warn": 1, "fail": 0, "unknown": 1, "manual": 0}
    assert result["ok"] is True


def test_selective_suspend_parses_localized_powercfg(monkeypatch):
    out = ("    가능한 설정 색인: 000\n    가능한 설정 이름: 사용 안 함\n"
           "    현재 AC 전원 설정 색인: 0x00000001\n    현재 DC 전원 설정 색인: 0x00000000\n")
    monkeypatch.setattr(preflight, "_run", lambda *a, **k: out)
    check = preflight.check_selective_suspend()
    assert check["status"] == "warn"
    assert check["fix_action"] == "usb_selective_suspend_off"
    assert "AC" in check["detail"] and "DC" not in check["detail"]


@pytest.mark.parametrize("error,needle", [
    ("Handshake failed after 5 attempts: bulk read failure: [Errno 10060] Operation timed out", "replug"),
    ("Could not claim the POD Go vendor interface ... Access denied", "POD Go Edit"),
    ("No Line 6 device with a vendor interface found", "power on"),
])
def test_pedal_response_names_the_physical_fix(error, needle):
    check = preflight.check_pedal_response({"connected": False, "error": error})
    assert check["status"] == "fail"
    assert needle.lower() in check["fix"].lower()


def test_pedal_response_unknown_without_observation():
    assert preflight.check_pedal_response(None)["status"] == "unknown"


def test_successful_status_clears_last_refresh_error():
    from podgoai import mcp as mcp_mod
    ms.mark_refresh_failed("bulk read failure: [Errno 10060] Operation timed out")
    assert mcp_mod._last_usb_result() == {"connected": False,
                                          "error": "bulk read failure: [Errno 10060] Operation timed out"}
    ms.publish_from_status({"ok": True, "device": "POD Go", "chain": []})
    assert mcp_mod._last_usb_result() == {"connected": True}


def test_apply_fix_rejects_unknown_action():
    with pytest.raises(ValueError):
        preflight.apply_fix("reset_everything")


def test_audio_format_check_offers_fix_only_when_readable_and_different(monkeypatch):
    from podgoai.record import audio_format
    rows = [{"flow": "playback", "format": {"rate": 44100, "valid_bits": 24}, "meets_target": False}]
    monkeypatch.setattr(audio_format, "status", lambda: {
        "applicable": True, "endpoints": rows, "all_meet_target": False})
    check = preflight.check_audio_format()
    assert check["status"] == "warn" and check["fix_action"] == "audio_format_48k_24bit"
    rows[0] = {"flow": "playback", "format": None, "meets_target": False}
    assert preflight.check_audio_format()["status"] == "manual"


def test_standing_consent_round_trip_and_apply_all(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    assert preflight.standing_consent() == []
    assert preflight.remember_consent(["default_output_off_podgo"]) == ["default_output_off_podgo"]
    with pytest.raises(ValueError):
        preflight.remember_consent(["reset_everything"])
    state = {"warn": True}

    def check():
        status = "warn" if state["warn"] else "pass"
        return preflight._check("default_output", "D", status, "x", fix_action="default_output_off_podgo")

    def other():
        return preflight._check("usb_selective_suspend", "U", "warn", "x",
                                fix_action="usb_selective_suspend_off")

    applied = []
    monkeypatch.setattr(preflight, "CHECKS", (check, other))
    monkeypatch.setattr(preflight, "apply_fix",
                        lambda a: (applied.append(a), state.update(warn=False), {"ok": True})[-1])
    result = preflight.apply_all(preflight.standing_consent(), {"connected": True})
    assert applied == ["default_output_off_podgo"]
    assert result["skipped"] == ["usb_selective_suspend_off"]
    assert result["after"]["standing_consent"] == ["default_output_off_podgo"]


def test_setup_dialog_renders_checklist(monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLabel
    from podgoai.monitor import setup_check
    from podgoai.ui_theme import resolve_theme

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(setup_check.SetupCheckDialog, "refresh", lambda self: None)
    dialog = setup_check.SetupCheckDialog("http://127.0.0.1:1/monitor/preflight", resolve_theme("light"))
    dialog.show_result({"counts": {"warn": 1, "fail": 0}, "checks": [
        preflight._check("usb_port", "USB port", "warn", "USB 3 connector", "Move to USB 2.0"),
        preflight._check("control_driver", "Driver", "pass", "WinUSB", "hidden when passing"),
    ]})
    texts = [label.text() for label in dialog.findChildren(QLabel)]
    assert "1 item(s) to fix" in texts
    assert "Move to USB 2.0" in texts
    assert "hidden when passing" not in texts
    dialog.close()
    app.processEvents()

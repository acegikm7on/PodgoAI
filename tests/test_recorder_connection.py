"""Catalog recovery and tag editing without opening USB or audio streams."""
import threading
import time

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton
import numpy as np

from podgoai.record import catalog, gui
from podgoai.record.takes import find_take


def preset(name="Example Preset"):
    return {"setlist": "user", "slot": 0, "slot_label": "01A", "name": name}


def window(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setenv("PODGOAI_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setattr(gui, "list_input_devices", lambda: [])
    catalog.save_catalog([preset()])
    return gui.RecorderWindow()


def test_no_extra_buttons_and_click_again_or_escape_returns_to_next(tmp_path, monkeypatch, app):
    w = window(tmp_path, monkeypatch)
    assert not {"Next take", "Reload"}.intersection(b.text() for b in w.findChildren(QPushButton))
    w._pills[0].setChecked(True)
    take = w.finish_take(np.zeros((800, 2), dtype=np.float32), 800)
    w._select(take["id"])
    w._pills[0].setChecked(False)
    assert find_take(take["id"])["presets"] == []
    w._select(take["id"])
    assert w._assign_take is None
    assert w._pills[0].isChecked()  # Pending tags were not overwritten.
    w._select(take["id"])
    QTest.keyClick(w, Qt.Key.Key_Escape)
    assert w._assign_take is None
    w.close()


def test_old_names_remain_visible_after_catalog_changes(tmp_path, monkeypatch, app):
    w = window(tmp_path, monkeypatch)
    w._pills[0].setChecked(True)
    take = w.finish_take(np.zeros((800, 2), dtype=np.float32), 800)
    w._apply_catalog([preset("Renamed")])
    w._select(take["id"])
    assert w._pills[0].text() == "[01A] Example Preset"
    w._apply_catalog([])
    assert w._pills[0].isChecked()
    assert w._pills[0].text() == "[01A] Example Preset"
    assert find_take(take["id"])["presets"][0]["name"] == "Example Preset"
    w.close()


def test_worker_result_is_delivered_on_gui_thread_and_retries_are_serial(tmp_path, monkeypatch, app):
    w = window(tmp_path, monkeypatch)
    app.processEvents()  # Complete the skipped startup refresh first.
    monkeypatch.delenv("PODGOAI_SKIP_PRESET_USB", raising=False)
    entered, release = threading.Event(), threading.Event()
    calls = []
    def read():
        calls.append(threading.get_ident())
        entered.set()
        release.wait(2)
        return {"status": "connected", "presets": [preset("Fresh")], "message": ""}
    monkeypatch.setattr(gui, "read_user_presets_result", read)
    w._refresh_presets()
    assert entered.wait(1)
    w._refresh_presets()
    assert len(calls) == 1
    release.set()
    deadline = time.monotonic() + 3
    while w._catalog_busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert not w._catalog_busy
    assert w._pills[0].text() == "[01A] Fresh"
    assert w._catalog_timer.interval() == 60000
    w.transport.set_mode("recording")
    w._refresh_presets()
    assert len(calls) == 1
    assert w._catalog_timer.interval() == 15000
    w.close()


def test_one_notice_per_failure_episode_and_recovery(tmp_path, monkeypatch, app):
    w = window(tmp_path, monkeypatch)
    failed = {"status": "busy", "presets": [preset()], "message": "Please close POD Go Edit."}
    w._catalog_received(failed)
    dialog = w._connection_dialog
    assert dialog.isVisible()
    dialog.close()
    w._catalog_received(failed)
    assert not dialog.isVisible()
    assert w._catalog_timer.interval() == 30000
    w._catalog_received({"status": "connected", "presets": [preset()], "message": ""})
    assert w._connection_dialog is None
    assert w.catalog_status.text() == ""
    w.close()


def test_edit_busy_or_unplugged_does_not_claim_usb(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.delenv("PODGOAI_SKIP_PRESET_USB", raising=False)
    catalog.save_catalog([preset()])
    monkeypatch.setattr(catalog, "edit_is_running", lambda: True)
    from podgoai.pedal import usb_transport
    def forbidden():
        raise AssertionError("Must not access USB when Edit is running")
    monkeypatch.setattr(usb_transport, "list_devices", forbidden)
    result = catalog.read_user_presets_result()
    assert result["status"] == "busy"
    assert result["presets"] == [preset()]
    monkeypatch.setattr(catalog, "edit_is_running", lambda: False)
    monkeypatch.setattr(usb_transport, "list_devices", lambda: [])
    assert catalog.read_user_presets_result()["status"] == "disconnected"

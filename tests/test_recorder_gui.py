"""The recorder window is a hold-to-record button and a take list."""

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QMenu,
    QPlainTextEdit,
    QSpinBox,
    QWidget,
)

from podgoai.record.capture import follow_level  # noqa: E402
from podgoai.record.gui import (  # noqa: E402
    HOLD_MS,
    RecorderWindow,
    TransportButton,
    _rounded_polygon,
    hold_ratio,
)
from podgoai.record.takes import list_takes, read_wav  # noqa: E402



def test_menu_choices_return_the_next_time_the_tool_opens(tmp_path, monkeypatch, app):
    monkeypatch.setenv("PODGOAI_SETTINGS", str(tmp_path / "recorder.json"))
    first = RecorderWindow()
    assert first._on_top is True
    assert first.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
    first._choose_theme("dark")
    first._choose_on_top(False)
    first.close()
    second = RecorderWindow()
    assert second._theme_choice == "dark"
    assert second._dark is True
    assert second._on_top is False
    assert not (second.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    second.close()


def test_file_keys_and_english_menus(tmp_path, monkeypatch, app):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setenv("PODGOAI_SETTINGS", str(tmp_path / "recorder.json"))
    window = RecorderWindow()
    widgets = [window._column.itemAt(i).widget() for i in range(window._column.count())]
    assert widgets.index(window.scroll) < widgets.index(window.error)
    settings = QMenu()
    window._fill_settings(settings)
    assert [action.text() for action in settings.actions() if action.menu()] == ["Theme"]
    theme = next(action.menu() for action in settings.actions() if action.menu())
    assert [action.text() for action in theme.actions()] == ["System", "Light", "Dark"]
    assert "Always on Top" in [action.text() for action in settings.actions()]
    meta = window.finish_take(np.zeros((800, 2), dtype=np.float32), 8000)
    assert meta is not None
    files = QMenu()
    window._fill_file_menu(files, meta["id"])
    assert [action.text() for action in files.actions()] == ["Rename", "Delete"]
    played = []
    window._play_selected = lambda: played.append("play")
    QTest.keyPress(window, Qt.Key.Key_Space)
    assert window.transport._timer.isActive()
    QTest.keyRelease(window, Qt.Key.Key_Space)
    assert played == ["play"]
    QTest.keyClick(window, Qt.Key.Key_F2)
    editor = window._rows[0]._editor
    assert editor is not None
    editor.setText("Intro")
    editor.editingFinished.emit()
    assert window._rows[0].label.text() == "Intro"
    QTest.keyClick(window, Qt.Key.Key_Delete)
    assert window.row_count() == 0
    window.close()


def test_double_click_renames_and_an_unchanged_click_cancels(tmp_path, monkeypatch, app):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setenv("PODGOAI_SETTINGS", str(tmp_path / "recorder.json"))
    window = RecorderWindow()
    window.show()
    window.finish_take(np.zeros((400, 2), dtype=np.float32), 8000)
    app.processEvents()
    row = window._rows[0]
    original = row.label.text()
    QTest.mouseDClick(row, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(24, 20))
    assert row._editor is not None
    outside = row._editor.mapToGlobal(QPoint(-30, -30))
    window._dismiss_rename_at(outside)
    assert row._editor is None
    assert row.label.text() == original
    assert list_takes()[0].get("name") is None
    window.close()


def test_play_icon_tip_is_rounded():
    path = _rounded_polygon([QPointF(46, 36), QPointF(46, 96), QPointF(98, 66)], 10)
    assert path.elementCount() > 6
    assert not path.contains(QPointF(98, 66))
    assert path.contains(QPointF(70, 66))


def test_hold_fills_exactly_at_three_seconds():
    assert hold_ratio(0) == 0
    assert hold_ratio(HOLD_MS // 2) == 0.5
    assert hold_ratio(HOLD_MS) == 1
    assert hold_ratio(HOLD_MS + 500) == 1


def test_level_rises_quickly_and_falls_more_slowly():
    assert follow_level(0.0, 0.8) > 0.4
    assert follow_level(0.8, 0.0) < 0.8


def test_tempo_updates_do_not_reset_the_blink_clock(app):
    host = QWidget()
    button = TransportButton(host)
    button.set_mode("recording")
    clock = button._blink.interval()
    button.set_bpm(80)
    button.set_bpm(132)
    assert button._blink.isActive()
    assert button._blink.interval() == clock == 16
    assert "132" in button.toolTip()
    host.close()


def _click(widget) -> None:
    pos = QPointF(60, 60)
    app = QApplication.instance()
    app.sendEvent(widget, QMouseEvent(
        QEvent.Type.MouseButtonPress,
        pos,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    ))
    app.sendEvent(widget, QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        pos,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    ))


def test_finish_take_lists_the_file_and_delete_removes_it(tmp_path, monkeypatch, app):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    window = RecorderWindow()
    assert window.transport.instant is True
    assert window.findChildren(QSpinBox) == []
    flags = window.error.textInteractionFlags()
    assert flags & Qt.TextInteractionFlag.TextSelectableByMouse
    assert window.findChildren(QPlainTextEdit) == []
    rate = 4000
    meta = window.finish_take(np.zeros((rate, 2), dtype=np.float32), rate)
    assert meta is not None
    assert window.row_count() == 1
    assert window.selected_id() == meta["id"]
    assert window.transport.instant is False
    window._delete(meta["id"])
    assert window.row_count() == 0
    assert window.transport.instant is True
    assert list_takes() == []
    window.close()


def test_empty_list_records_on_click_and_a_take_still_needs_a_hold(app):
    window = RecorderWindow()
    button = TransportButton(window)
    started = []
    played = []
    button.held.connect(lambda: started.append("record"))
    button.tapped.connect(lambda: played.append("play"))
    button.set_instant(True)
    _click(button)
    assert started == ["record"]
    assert played == []
    button.set_mode("idle")
    button.set_instant(False)
    _click(button)
    assert started == ["record"]
    assert played == ["play"]
    window.close()


def test_finish_take_keeps_a_margin_around_the_sound(tmp_path, monkeypatch, app):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    window = RecorderWindow()
    rate = 1000
    samples = np.zeros((5000, 2), dtype=np.float32)
    samples[2000:2300, 1] = 0.25
    meta = window.finish_take(samples, rate)
    assert meta is not None
    audio, read_rate = read_wav(Path(meta["path"]))
    assert read_rate == rate
    hits = np.flatnonzero(np.abs(audio[:, 1]) > 0.1)
    assert hits[0] == pytest.approx(1500, abs=40)
    assert audio.shape[0] - (hits[-1] + 1) == pytest.approx(5000, abs=40)
    window.close()


def test_pills_tag_the_next_take_and_edit_only_the_selected_take(tmp_path, monkeypatch, app):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setenv("PODGOAI_SETTINGS", str(tmp_path / "recorder.json"))
    from podgoai.record.catalog import save_catalog
    from podgoai.record.takes import find_take

    save_catalog(
        [
            {"setlist": "user", "slot": 0, "slot_label": "01A", "name": "Example Preset"},
            {"setlist": "user", "slot": 1, "slot_label": "01B", "name": "Second Preset"},
            {"setlist": "user", "slot": 3, "slot_label": "01D", "name": "New Preset"},
        ]
    )
    window = RecorderWindow()
    window.show()
    app.processEvents()
    assert window.minimumWidth() >= 500
    assert [pill.text() for pill in window._pills] == ["[01A] Example Preset", "[01B] Second Preset"]
    assert window.assign_caption.text() == "Next take"
    for pill in window._pills:
        pill.setChecked(True)
    rate = 800
    first = window.finish_take(np.zeros((rate, 2), dtype=np.float32), rate)
    assert first is not None
    assert [item["slot_label"] for item in first["presets"]] == ["01A", "01B"]
    assert window._rows[0].tag_labels() == ["01A", "01B"]
    assert "Example Preset" not in "".join(window._rows[0].tag_labels())
    row_colors = [
        pill.styleSheet().split("background:")[1].split(";")[0]
        for pill in window._rows[0].tags.pills
    ]
    assert row_colors[0] != row_colors[1]
    assert window._pills[0].color.name() == row_colors[0]
    assert window._pills[1].color.name() == row_colors[1]
    window._rows[0].selected.emit(first["id"])
    assert window.assign_caption.text().startswith("Selected take")
    window._pills[1].setChecked(False)
    assert [item["name"] for item in find_take(first["id"])["presets"]] == ["Example Preset"]
    assert window._rows[0].tag_labels() == ["01A"]
    window._edit_next_recording()
    assert window.assign_caption.text() == "Next take"
    assert [pill.isChecked() for pill in window._pills] == [True, True]
    second = window.finish_take(np.zeros((rate, 2), dtype=np.float32), rate)
    assert second is not None
    assert [item["slot_label"] for item in second["presets"]] == ["01A", "01B"]
    assert [item["name"] for item in find_take(first["id"])["presets"]] == ["Example Preset"]
    window.close()


def test_a_wip_clone_stays_off_the_list_and_the_next_take_keeps_the_source(
    tmp_path, monkeypatch, app
):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setenv("PODGOAI_SETTINGS", str(tmp_path / "recorder.json"))
    from podgoai.record.catalog import save_catalog

    save_catalog(
        [
            {"setlist": "user", "slot": 0, "slot_label": "01A", "name": "Example Preset"},
            {"setlist": "user", "slot": 1, "slot_label": "01B", "name": "Second Preset"},
            {
                "setlist": "user",
                "slot": 2,
                "slot_label": "01C",
                "name": "WIP 01A level-check",
            },
        ]
    )
    window = RecorderWindow()
    window.show()
    app.processEvents()
    assert [pill.text() for pill in window._pills] == ["[01A] Example Preset", "[01B] Second Preset"]
    window._inherit_from_active(
        {"name": "WIP 01A level-check", "slot": 2, "slot_label": "01C"}
    )
    assert [pill.isChecked() for pill in window._pills] == [True, False]
    window._pills[1].setChecked(True)
    window._inherit_from_active(
        {"name": "WIP 01A level-check", "slot": 2, "slot_label": "01C"}
    )
    assert [pill.isChecked() for pill in window._pills] == [True, True]
    window._inherit_from_active(
        {"name": "WIP 01A tuning-check-decay", "slot": 4, "slot_label": "02A"}
    )
    assert [pill.isChecked() for pill in window._pills] == [True, False]
    rate = 400
    meta = window.finish_take(np.zeros((rate, 2), dtype=np.float32), rate)
    assert meta is not None
    assert [item["slot_label"] for item in meta["presets"]] == ["01A"]
    assert window._rows[0].tag_labels() == ["01A"]
    window.close()


def test_mini_tags_scroll_and_leave_the_trash_in_place(tmp_path, monkeypatch, app):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setenv("PODGOAI_SETTINGS", str(tmp_path / "recorder.json"))
    from podgoai.record.gui import preset_color

    window = RecorderWindow()
    window.resize(560, 340)
    window.show()
    app.processEvents()
    meta = window.finish_take(np.zeros((400, 2), dtype=np.float32), 400)
    assert meta is not None
    row = window._rows[0]
    app.processEvents()
    trash_x = row.trash.geometry().x()
    assert trash_x > 80
    many = [
        {
            "setlist": "user",
            "slot": index,
            "slot_label": f"{index // 4 + 1:02d}{'ABCD'[index % 4]}",
            "name": f"Name {index}",
        }
        for index in range(16)
    ]
    row.set_tags(many)
    app.processEvents()
    assert row.trash.geometry().x() == trash_x
    assert row.tag_labels() == [item["slot_label"] for item in many]
    assert all("Name" not in label for label in row.tag_labels())
    assert row.tags.horizontalScrollBar().maximum() > 0
    assert len({preset_color({"slot": index}).name() for index in range(8)}) == 8
    window.close()

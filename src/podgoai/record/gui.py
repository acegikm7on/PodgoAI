"""A round record button and a take list. The pedal stays closed."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QElapsedTimer, QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QBrush,
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from podgoai.record.capture import ChannelPlayer, Recorder
from podgoai.record.catalog import load_catalog, read_user_presets_result
from podgoai.record.devices import (list_input_devices, podgo_inputs, refresh_input_devices,
                                   input_identity, select_input, input_problem)
from podgoai.record.takes import (
    assign_presets,
    delete_take,
    list_takes,
    read_wav,
    take_presets,
    rename_take,
    store_take,
    trim_edge_silence,
)
from podgoai.record.tempo import PREFER_BPM, beat_half_ms, choose_tempo
from podgoai.tone.clone import parse_work_name, source_preset
from podgoai.ui_theme import PALETTES, system_dark as _system_dark

HOLD_MS = 3000
TAP_MS = 250
TAKE_ROW_HEIGHT = 44
VISIBLE_TAKES = 3
ICON_ALPHA = 200
# USB 3 is the dry guitar. USB 1 is the processed tone. Numbers here start at 0.
DI_CHANNEL = 2
TONE_CHANNEL = 0


def hold_ratio(elapsed_ms: int, hold_ms: int = HOLD_MS) -> float:
    """0 at the press, 1 when the ring has gone exactly once around."""
    if hold_ms <= 0:
        return 1.0
    return min(1.0, max(0.0, elapsed_ms / hold_ms))


class TransportButton(QWidget):
    """Tap to play, hold three seconds to record, tap again to stop.

    With no takes, one click records immediately.
    """

    tapped = Signal()
    held = Signal()
    stop_requested = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFixedSize(132, 132)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Play or record")
        self.mode = "idle"
        self.instant = False
        self._pressed = False
        self._committed = False
        self._ratio = 0.0
        self._blink_on = True
        self._bpm = PREFER_BPM
        self._elapsed = QElapsedTimer()
        self._blink_clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._blink = QTimer(self)
        self._blink.setTimerType(Qt.TimerType.PreciseTimer)
        self._blink.setInterval(16)
        self._blink.timeout.connect(self._blink_tick)

    def set_instant(self, instant: bool) -> None:
        self.instant = instant
        if self.mode == "idle":
            self.setAccessibleName("Record" if instant else "Play or record")
            self.setToolTip("Click to record" if instant else "Click to play, hold 3s to record")
        self.update()

    def set_bpm(self, bpm: float) -> None:
        if self.mode != "recording":
            return
        self._bpm = min(200.0, max(40.0, float(bpm)))
        self.setToolTip(f"Approx. {self._bpm:.0f} BPM, click to stop")

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._pressed = False
        self._committed = False
        self._ratio = 0.0
        self._timer.stop()
        if mode == "recording":
            self._blink_on = True
            self._bpm = PREFER_BPM
            self._blink_clock.start()
            self._blink.start()
        else:
            self._blink.stop()
        if mode == "playing":
            self.setToolTip("Click to stop")
            self.setAccessibleName("Stop")
        elif mode == "recording":
            self.setToolTip(f"Approx. {self._bpm:.0f} BPM, click to stop")
            self.setAccessibleName("Stop")
        else:
            self.setAccessibleName("Record" if self.instant else "Play or record")
            self.setToolTip("Click to record" if self.instant else "Click to play, hold 3s to record")
        self.update()

    def _tick(self) -> None:
        if not self._pressed or self._committed:
            self._timer.stop()
            return
        elapsed = int(self._elapsed.elapsed())
        self._ratio = hold_ratio(elapsed)
        if elapsed >= HOLD_MS:
            self._committed = True
            self._timer.stop()
            self._ratio = 1.0
            self.held.emit()
        self.update()

    def _blink_tick(self) -> None:
        if self.mode != "recording":
            self._blink.stop()
            return
        if self._blink_clock.elapsed() < beat_half_ms(self._bpm):
            return
        self._blink_on = not self._blink_on
        self._blink_clock.start()
        self.update()

    def press_hold(self) -> None:
        """Start the same gesture as pressing the button."""
        if self.mode in ("recording", "playing"):
            self.stop_requested.emit()
            return
        if self.mode == "idle" and self.instant:
            self.held.emit()
            return
        self._pressed = True
        self._committed = False
        self._ratio = 0.0
        self._elapsed.start()
        self._timer.start()
        self.update()

    def release_hold(self) -> None:
        """Release the gesture. A short press plays."""
        if not self._pressed:
            return
        elapsed = int(self._elapsed.elapsed()) if self._elapsed.isValid() else 0
        committed = self._committed
        self._pressed = False
        if committed:
            return
        self._timer.stop()
        self._ratio = 0.0
        self.update()
        if elapsed <= TAP_MS and self.mode == "idle":
            self.tapped.emit()

    def cancel_hold(self) -> None:
        self._pressed = False
        self._committed = False
        self._timer.stop()
        self._ratio = 0.0
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self.press_hold()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._pressed:
            super().mouseReleaseEvent(event)
            return
        if not self.rect().contains(event.position().toPoint()):
            self.cancel_hold()
            event.accept()
            return
        self.release_hold()
        event.accept()

    def paintEvent(self, _event) -> None:
        theme = getattr(self.window(), "theme", PALETTES["light"])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(8, 8, 116, 116)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme["row"]))
        painter.drawEllipse(bounds)

        ring = bounds.adjusted(4, 4, -4, -4)
        track = QPen(QColor(theme["track"]), 5)
        track.setStyle(Qt.PenStyle.CustomDashLine)
        track.setDashPattern([1.6, 1.5])
        track.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(track)
        painter.drawEllipse(ring)

        if self._ratio > 0 or self.mode == "recording":
            pen = QPen(_with_alpha(theme["record"], ICON_ALPHA), 5)
            pen.setStyle(Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([1.6, 1.5])
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setDashOffset(-self._ratio * 12)
            painter.setPen(pen)
            if self.mode == "recording" or self._ratio >= 1:
                painter.drawEllipse(ring)
            else:
                span = -int(round(self._ratio * 360 * 16))
                painter.drawArc(ring, 90 * 16, span)

        painter.setPen(Qt.PenStyle.NoPen)
        if self.mode == "recording":
            if self._blink_on:
                _paint_disc(painter, theme["record"], ICON_ALPHA)
            return
        if self.mode == "playing":
            _paint_square(painter, theme["ink"], ICON_ALPHA)
            return
        if self.instant:
            _paint_disc(painter, theme["record"], ICON_ALPHA)
            return
        _paint_play(painter, theme["play"], ICON_ALPHA)


# One set for both themes. Mid, low-chroma earth tones stay visible on the
# cream ground and on the near-black ground, and the cream ink stays readable.
PRESET_COLORS = (
    "#6e5b52",
    "#5e6554",
    "#5a6168",
    "#655c68",
    "#6a5c48",
    "#556864",
    "#6a5560",
    "#5f5c50",
    "#6b604f",
    "#4f5c66",
    "#66584e",
    "#586056",
    "#645868",
    "#5c564c",
    "#6a6258",
    "#52605a",
)


def preset_color(preset: dict) -> QColor:
    """One stable color per preset slot. The same slot keeps the same color."""
    slot = int(preset.get("slot") or 0)
    return QColor(PRESET_COLORS[slot % len(PRESET_COLORS)])


def _ink_on(color: QColor) -> str:
    return "#241910" if color.lightness() >= 140 else "#f6efe6"


class TagStrip(QScrollArea):
    """Index pills for one take. Extra pills scroll sideways; the row width stays put."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("tags")
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(30)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidgetResizable(False)
        self._host = QWidget()
        self._host.setObjectName("tagHost")
        self._row = QHBoxLayout(self._host)
        self._row.setContentsMargins(0, 2, 0, 2)
        self._row.setSpacing(4)
        self.setWidget(self._host)
        self.pills: list[QLabel] = []
        self.viewport().installEventFilter(self)

    def sizeHint(self) -> QSize:
        return QSize(72, 30)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, 30)

    def set_presets(self, presets) -> None:
        while self._row.count():
            item = self._row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.pills = []
        for preset in presets or []:
            label = str(preset.get("slot_label") or "").strip()
            if not label:
                continue
            color = preset_color(preset)
            pill = QLabel(label, self._host)
            pill.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            pill.setStyleSheet(
                "QLabel {"
                f"background:{color.name()}; color:{_ink_on(color)};"
                "border:0; border-radius:8px; padding:1px 6px; font-size:11px;"
                "}"
            )
            pill.setMinimumWidth(pill.fontMetrics().horizontalAdvance(label) + 16)
            self._row.addWidget(pill)
            self.pills.append(pill)
        spacing = self._row.spacing()
        margins = self._row.contentsMargins()
        width = margins.left() + margins.right()
        if self.pills:
            width += sum(pill.minimumWidth() for pill in self.pills)
            width += spacing * (len(self.pills) - 1)
        self._host.setFixedWidth(max(width, 1))
        self._host.setFixedHeight(26)
        self.horizontalScrollBar().setValue(0)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.viewport() and event.type() == QEvent.Type.Wheel:
            delta = event.angleDelta().x() or event.angleDelta().y()
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - delta)
            return True
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event) -> None:
        row = self.parent()
        if isinstance(row, TakeRow) and event.button() == Qt.MouseButton.LeftButton:
            row.selected.emit(row.take_id)
            event.accept()
            return
        super().mousePressEvent(event)


class TrashButton(QWidget):
    clicked = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFixedSize(32, 32)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Delete")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        theme = getattr(self.window(), "theme", PALETTES["light"])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = _with_alpha(theme["muted"], 170)
        pen = QPen(color, 1.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(10, 12, 22, 12)
        painter.drawLine(13, 12, 14, 9)
        painter.drawLine(19, 12, 18, 9)
        painter.drawLine(14, 9, 18, 9)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(11, 13, 10, 10), 1.2, 1.2)
        painter.drawLine(15, 15, 15, 20)
        painter.drawLine(17, 15, 17, 20)


class TakeRow(QWidget):
    selected = Signal(str)
    deleted = Signal(str)
    renamed = Signal(str, str)
    edit_requested = Signal(str)

    def __init__(self, take_id: str, label: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.take_id = take_id
        self.setObjectName("take")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(TAKE_ROW_HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.label = QLabel(label, self)
        self.label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self.tags = TagStrip(self)
        self.trash = TrashButton(self)
        self.trash.clicked.connect(lambda: self.deleted.emit(self.take_id))
        self._editor: QLineEdit | None = None
        self._rename_closed = False
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 0, 6, 0)
        row.setSpacing(8)
        row.addWidget(self.label, 0)
        row.addWidget(self.tags, 1)
        row.addWidget(self.trash, 0)

    def set_tags(self, presets) -> None:
        self.tags.set_presets(presets)

    def tag_labels(self) -> list[str]:
        return [pill.text() for pill in self.tags.pills]

    def start_rename(self) -> None:
        if self._editor is not None:
            return
        editor = QLineEdit(self.label.text(), self)
        editor.setGeometry(self.label.geometry())
        if editor.width() < 20:
            editor.setGeometry(12, 8, max(20, self.width() - 48), self.height() - 16)
        editor.selectAll()
        editor.installEventFilter(self)
        self._editor = editor
        self._rename_closed = False
        editor.editingFinished.connect(self._finish_rename)
        editor.show()
        editor.setFocus()

    def eventFilter(self, watched, event) -> bool:
        if watched is self._editor and event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Escape:
                self._close_editor(commit=False)
                return True
        return super().eventFilter(watched, event)

    def _finish_rename(self) -> None:
        self._close_editor(commit=True)

    def _close_editor(self, commit: bool) -> None:
        editor = self._editor
        if editor is None or self._rename_closed:
            return
        self._rename_closed = True
        text = editor.text().strip()
        previous = self.label.text()
        self._editor = None
        editor.deleteLater()
        if commit and text and text != previous:
            self.renamed.emit(self.take_id, text)
        window = self.window()
        if window is not None:
            window.setFocus()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.take_id)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if not self.trash.geometry().contains(event.position().toPoint()):
                self.edit_requested.emit(self.take_id)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def set_selected(self, selected: bool) -> None:
        theme = getattr(self.window(), "theme", PALETTES["light"])
        color = theme["selected"] if selected else theme["row"]
        self.setStyleSheet(
            f"QWidget#take {{ background:{color}; border-bottom:1px solid {theme['line']}; }}"
        )
        self.label.setStyleSheet(f"color:{theme['ink']}; background:transparent; border:0;")
        self.tags.setStyleSheet(
            "QScrollArea#tags, QWidget#tagHost { background:transparent; border:0; }"
            "QScrollBar:horizontal { height:6px; background:transparent; margin:0; }"
            "QScrollBar::handle:horizontal {"
            f"background:{theme['muted']}; border-radius:3px; min-width:16px;"
            "}"
            "QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width:0; height:0; }"
            "QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background:transparent; }"
        )


class RecorderWindow(QWidget):
    """Play, hold to record, and a list of takes. Channels stay on the POD Go."""

    catalog_ready = Signal(object)
    audio_ready = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("recorder")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setWindowTitle("PodgoAI")
        self.setMinimumWidth(500)
        self.resize(560, 340)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.theme = dict(PALETTES["light"])
        self._dark = False
        self._theme_choice = "system"
        self._on_top = True
        self._load_settings()
        self._apply_on_top(self._on_top)
        self._device: dict | None = None
        self._audio_devices = []
        self._audio_busy = False
        self._audio_failures = 0
        self._audio_fault = False
        self._require_audio_choice = False
        self.audio_ready.connect(self._audio_received)
        self._recorder: Recorder | None = None
        self._player = ChannelPlayer()
        self._selected: str | None = None
        self._rows: list[TakeRow] = []
        self._pending: list[dict] = []
        self._inherit_key: tuple[str, str] | None = None
        self._assign_take: str | None = None
        self._pills: list[QPushButton] = []
        self._catalog_alive = True
        self._catalog_busy = False
        self._catalog_state = ""
        self._connection_dialog = None
        self._catalog_signature = None
        self._catalog_presets = []
        self.catalog_ready.connect(self._catalog_received)

        self.transport = TransportButton(self)
        self.transport.tapped.connect(self._play_selected)
        self.transport.held.connect(self._begin_recording)
        self.transport.stop_requested.connect(self._stop)

        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.error.setCursor(Qt.CursorShape.IBeamCursor)
        self.error.hide()

        self.list_host = QWidget()
        self.list_layout = QVBoxLayout(self.list_host)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.list_host)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setFixedHeight(TAKE_ROW_HEIGHT * VISIBLE_TAKES)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll = scroll

        column_host = QWidget()
        self._column = QVBoxLayout(column_host)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(4)
        self.record_hint = QLabel("Hold 3s to record", self)
        self.record_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.audio_choice = QComboBox(self)
        self.audio_choice.setAccessibleName("POD Go to record")
        self.audio_choice.activated.connect(self._choose_audio)
        self.audio_status = QLabel("", self)
        self.audio_status.setWordWrap(True)
        self.audio_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.audio_status.setCursor(Qt.CursorShape.IBeamCursor)
        self._column.addWidget(self.audio_choice)
        self._column.addWidget(self.audio_status)
        self._column.addWidget(self.record_hint)
        self._column.addWidget(self.transport, 0, Qt.AlignmentFlag.AlignHCenter)
        self._column.addWidget(scroll, 0, Qt.AlignmentFlag.AlignTop)
        self._column.addWidget(self.error)

        self.assign_caption = QLabel("Next take")
        self.assign_caption.setToolTip("Click a past take again or press Esc to return to next take selection.")
        self.catalog_status = QLabel("")
        self.catalog_status.setWordWrap(True)
        self.catalog_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.catalog_status.setCursor(Qt.CursorShape.IBeamCursor)
        self.pill_host = QWidget()
        self.pill_layout = QVBoxLayout(self.pill_host)
        self.pill_layout.setContentsMargins(0, 0, 0, 0)
        self.pill_layout.setSpacing(6)
        self.pill_layout.addStretch(1)
        pill_scroll = QScrollArea()
        pill_scroll.setWidgetResizable(True)
        pill_scroll.setWidget(self.pill_host)
        pill_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        pill_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        pill_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pill_scroll = pill_scroll
        preset_column = QWidget()
        preset_column.setFixedWidth(220)
        preset_layout = QVBoxLayout(preset_column)
        preset_layout.setContentsMargins(8, 0, 0, 0)
        preset_layout.setSpacing(6)
        preset_layout.addWidget(self.assign_caption)
        preset_layout.addWidget(pill_scroll, 1)
        preset_layout.addWidget(self.catalog_status)
        self.preset_column = preset_column

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 8, 8, 6)
        layout.setSpacing(0)
        layout.addWidget(column_host, 1)
        layout.addWidget(preset_column, 0)

        self._arm_menu(self)
        self._arm_menu(self.transport)
        self._arm_menu(scroll)
        QApplication.styleHints().colorSchemeChanged.connect(self.apply_theme)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self._load_device()
        self._audio_timer = QTimer(self)
        self._audio_timer.setSingleShot(True)
        self._audio_timer.timeout.connect(self._refresh_audio)
        if os.environ.get("PODGOAI_SKIP_PRESET_USB") != "1":
            self._audio_timer.start(5000)
        self.reload_takes()
        self._apply_catalog(load_catalog())
        self.apply_theme()
        self._catalog_timer = QTimer(self)
        self._catalog_timer.setSingleShot(True)
        self._catalog_timer.timeout.connect(self._refresh_presets)
        QTimer.singleShot(0, self._refresh_presets)
        self._watch = QTimer(self)
        self._watch.setInterval(80)
        self._watch.timeout.connect(self._watch_playback)
        self._tempo_bpm: float | None = None
        self._meter = QTimer(self)
        self._meter.setInterval(500)
        self._meter.timeout.connect(self._follow_tempo)
        self.adjustSize()

    def selected_id(self) -> str | None:
        return self._selected

    def row_count(self) -> int:
        return len(self._rows)

    def _arm_menu(self, widget: QWidget) -> None:
        widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        widget.customContextMenuRequested.connect(
            lambda pos, source=widget: self._show_theme_menu(source.mapToGlobal(pos))
        )

    def _show_theme_menu(self, global_pos, take_id: str | None = None) -> None:
        menu = QMenu(self)
        if take_id is not None:
            self._fill_file_menu(menu, take_id)
            menu.addSeparator()
        self._fill_settings(menu)
        menu.exec(global_pos)

    def _fill_file_menu(self, menu: QMenu, take_id: str) -> None:
        rename = QAction("Rename", menu)
        rename.triggered.connect(lambda _checked=False, name=take_id: self._begin_rename(name))
        delete = QAction("Delete", menu)
        delete.triggered.connect(lambda _checked=False, name=take_id: self._delete(name))
        menu.addAction(rename)
        menu.addAction(delete)

    def _fill_settings(self, menu: QMenu) -> None:
        theme_menu = menu.addMenu("Theme")
        group = QActionGroup(theme_menu)
        group.setExclusive(True)
        for key, label in (("system", "System"), ("light", "Light"), ("dark", "Dark")):
            action = QAction(label, theme_menu)
            action.setCheckable(True)
            action.setChecked(self._theme_choice == key)
            action.triggered.connect(lambda _checked=False, name=key: self._choose_theme(name))
            group.addAction(action)
            theme_menu.addAction(action)
        on_top = QAction("Always on Top", menu)
        on_top.setCheckable(True)
        on_top.setChecked(self._on_top)
        on_top.triggered.connect(self._choose_on_top)
        menu.addAction(on_top)
        reconnect = menu.addAction("Rescan audio connections")
        reconnect.setEnabled(self.transport.mode == "idle" and not self._audio_busy)
        reconnect.triggered.connect(self._retry_audio)

    def _choose_theme(self, name: str) -> None:
        self._theme_choice = name
        self.apply_theme()
        self._save_settings()

    def _choose_on_top(self, on_top: bool) -> None:
        self._apply_on_top(bool(on_top))
        self._save_settings()

    def _apply_on_top(self, on_top: bool) -> None:
        self._on_top = on_top
        visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on_top)
        if visible:
            self.show()

    def _load_settings(self) -> None:
        path = _settings_path()
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        theme = data.get("theme")
        if theme in ("system", "light", "dark"):
            self._theme_choice = theme
        if "on_top" in data:
            self._on_top = bool(data["on_top"])

    def _save_settings(self) -> None:
        path = _settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"theme": self._theme_choice, "on_top": self._on_top}, indent=2),
            encoding="utf-8",
        )

    def apply_theme(self, *_args) -> None:
        if self._theme_choice == "system":
            dark = _system_dark()
        else:
            dark = self._theme_choice == "dark"
        self._dark = dark
        self.theme = dict(PALETTES["dark" if dark else "light"])
        theme = self.theme
        self.setStyleSheet(
            f"""
            QWidget#recorder {{
                background:{theme['ground']};
                color:{theme['ink']};
                font-family:'Segoe UI','Malgun Gothic';
                font-size:14px;
            }}
            QLabel {{ background:transparent; }}
            QMenu {{
                background:{theme['row']};
                color:{theme['ink']};
                border:1px solid {theme['line']};
                padding:6px;
            }}
            QMenu::item {{ padding:6px 22px; }}
            QMenu::item:selected {{ background:{theme['selected']}; }}
            QLineEdit {{
                background:{theme['row']};
                color:{theme['ink']};
                border:1px solid {theme['line']};
                padding:0 4px;
            }}
            QScrollArea {{ background:{theme['ground']}; border:0; }}
            """
        )
        self.error.setStyleSheet(f"color:{theme['record']}; padding:4px 12px 2px 12px;")
        self.list_host.setStyleSheet(f"background:{theme['ground']};")
        self.scroll.viewport().setStyleSheet(f"background:{theme['ground']};")
        self.pill_host.setStyleSheet(f"background:{theme['ground']};")
        self.pill_scroll.viewport().setStyleSheet(f"background:{theme['ground']};")
        self.assign_caption.setStyleSheet(
            f"color:{theme['muted']}; background:transparent; font-size:12px;"
        )
        self._style_pills()
        for row in self._rows:
            row.set_selected(row.take_id == self._selected)
        self.transport.update()
        self.update()
        self._match_titlebar()

    def closeEvent(self, event) -> None:
        self._catalog_alive = False
        self._catalog_timer.stop()
        self._audio_timer.stop()
        if self._connection_dialog is not None:
            self._connection_dialog.close()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        super().closeEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.setFocus()
        QTimer.singleShot(0, self._match_titlebar)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._edit_next_recording()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.transport.press_hold()
            event.accept()
            return
        if event.isAutoRepeat():
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key.Key_F2:
            self._begin_rename()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Delete and self._selected:
            self._delete(self._selected)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.transport.release_hold()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def _match_titlebar(self) -> None:
        _match_titlebar(
            self,
            self._dark,
            self.theme["ground"],
            self.theme["ink"],
            self.theme.get("edge", self.theme["ink"]),
        )

    def _load_device(self) -> None:
        try:
            self._apply_audio_devices(list_input_devices())
        except Exception as exc:
            self._device = None
            self.audio_status.setText(f"Audio device lookup failed: {exc}")

    def _apply_audio_devices(self, devices) -> None:
        matches = podgo_inputs(devices)
        old = self._audio_devices
        signature = lambda ds: [(d['index'], input_identity(d)) for d in ds]
        changed = signature(old) != signature(matches)
        previous = self._device
        if changed and len(old) > 1:
            self._require_audio_choice = True
            if previous and sum(input_identity(d) == input_identity(previous) for d in old) > 1:
                previous = None
        # Retain an explicit duplicate-name choice ONLY while topology is unchanged.
        if not changed and previous in matches:
            chosen = previous
        else:
            chosen = select_input(devices, previous, self._require_audio_choice)
        self._audio_devices = matches
        self._device = chosen
        self.audio_choice.blockSignals(True)
        self.audio_choice.clear()
        self.audio_choice.addItem("Select POD Go to record", None)
        for d in matches:
            self.audio_choice.addItem(f"{d['name']} · {d['host']} · Input {d['index']}", d)
        self.audio_choice.setCurrentIndex(matches.index(chosen) + 1 if chosen else 0)
        self.audio_choice.blockSignals(False)
        self.audio_choice.setVisible(len(matches) > 1 or self._require_audio_choice)
        self.audio_status.setText(
            "POD Go audio input recognized · 48 kHz" if chosen else input_problem(devices))
        if changed and old:
            self._pending = []
            self._inherit_key = None
            if self._assign_take is None:
                for pill in self._pills:
                    pill.setChecked(False)

    def _choose_audio(self, index: int) -> None:
        if self.transport.mode != "idle" or self._audio_busy:
            current = self._audio_devices.index(self._device) + 1 if self._device in self._audio_devices else 0
            self.audio_choice.setCurrentIndex(current)
            return
        self._device = self.audio_choice.itemData(index)
        self._require_audio_choice = True
        self._pending = []
        self._inherit_key = None
        if self._assign_take is None:
            for pill in self._pills:
                pill.setChecked(False)
        self.audio_status.setText("Selected POD Go audio input recognized" if self._device
                                  else "Please select a POD Go to record.")

    def _retry_audio(self) -> None:
        # A stream-open failure is latched. Only a user-requested scan clears it;
        # background recovery must never keep reopening a failing audio stream.
        self._audio_fault = False
        self._audio_failures = 0
        self._refresh_audio()

    def _refresh_audio(self) -> None:
        if not self._catalog_alive or self._audio_busy:
            return
        if self.transport.mode != "idle" or self._audio_fault:
            self._audio_timer.start(5000)
            return
        # Inactive output streams can still hold PortAudio resources.
        self._player.stop()
        if self._recorder is not None:
            return
        import threading
        self._audio_busy = True
        self.audio_choice.setEnabled(False)

        def work():
            try:
                result = {"devices": refresh_input_devices()}
            except Exception as exc:
                result = {"error": str(exc)}
            try:
                self.audio_ready.emit(result)
            except RuntimeError:
                pass

        threading.Thread(target=work, daemon=True).start()

    @Slot(object)
    def _audio_received(self, result) -> None:
        self._audio_busy = False
        if not self._catalog_alive:
            return
        self.audio_choice.setEnabled(True)
        if 'error' in result:
            self._apply_audio_devices([])
            self._audio_failures += 1
            self.audio_status.setText(f"Audio device lookup failed: {result['error']}")
        else:
            self._apply_audio_devices(result['devices'])
            self._audio_failures = 0 if self._device else min(self._audio_failures + 1, 4)
        delay = 30000 if self._device else min(30000, 2000 * 2 ** min(self._audio_failures, 4))
        self._audio_timer.start(delay)

    def _show_error(self, text: str) -> None:
        self.error.setText(text)
        self.error.setVisible(bool(text))

    def reload_takes(self, select: str | None = None) -> None:
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._rows = []
        takes = list_takes()
        if select is None:
            select = self._selected
        if select not in {take["id"] for take in takes}:
            select = takes[-1]["id"] if takes else None
        self._selected = select
        for take in takes:
            row = TakeRow(take["id"], _take_label(take), self.list_host)
            row.set_tags(take.get("presets") or [])
            row.selected.connect(self._select)
            row.deleted.connect(self._delete)
            row.renamed.connect(self._apply_rename)
            row.edit_requested.connect(self._begin_rename)
            row.set_selected(take["id"] == self._selected)
            self._arm_file_menu(row, take["id"])
            self._arm_file_menu(row.trash, take["id"])
            self.list_layout.addWidget(row)
            self._rows.append(row)
        self.transport.set_instant(not self._rows)

    def _arm_file_menu(self, widget: QWidget, take_id: str) -> None:
        widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        widget.customContextMenuRequested.connect(
            lambda pos, source=widget, name=take_id: self._show_theme_menu(
                source.mapToGlobal(pos),
                name,
            )
        )

    def _select(self, take_id: str) -> None:
        if self._assign_take == take_id:
            self._edit_next_recording()
            return
        self._selected = take_id
        self._assign_take = take_id
        for row in self._rows:
            row.set_selected(row.take_id == take_id)
        self.assign_caption.setText("Selected take · click again to clear")
        self._apply_catalog(self._catalog_presets)
        self.transport.update()
        self.setFocus()

    def _edit_next_recording(self) -> None:
        self._assign_take = None
        self.assign_caption.setText("Next take")
        for row in self._rows:
            row.set_selected(False)
        self._apply_catalog(self._catalog_presets)
        self.setFocus()

    def _refresh_presets(self) -> None:
        if not self._catalog_alive or self._catalog_busy:
            return
        if os.environ.get("PODGOAI_SKIP_PRESET_USB") == "1":
            self._apply_catalog(load_catalog())
            return
        if self.transport.mode in ("recording", "playing"):
            self._catalog_timer.start(15000)
            return
        import threading

        self._catalog_busy = True

        def work() -> None:
            try:
                result = read_user_presets_result()
            except Exception as exc:
                result = {"status": "error", "presets": load_catalog(),
                          "message": "Could not read preset list. Please check if another control program is using USB.",
                          "detail": str(exc)}
            try:
                self.catalog_ready.emit(result)
            except RuntimeError:
                pass  # The window was destroyed while the worker was finishing.

        threading.Thread(target=work, daemon=True).start()

    @Slot(object)
    def _catalog_received(self, result) -> None:
        self._catalog_busy = False
        if not self._catalog_alive:
            return
        status = result["status"]
        previous = self._catalog_state
        self._catalog_state = status
        signature = json.dumps(result["presets"], sort_keys=True, ensure_ascii=False)
        if signature != self._catalog_signature:
            self._apply_catalog(result["presets"])
        self._inherit_from_active(result.get("active") if len(self._audio_devices) == 1 else None)
        message = result.get("message", "")
        self.catalog_status.setText("" if status in ("connected", "offline") else "Showing cached presets · rechecking automatically")
        self.catalog_status.setToolTip(message)
        if status in ("connected", "offline"):
            if self._connection_dialog is not None:
                self._connection_dialog.close()
                self._connection_dialog = None
            pass  # Audio discovery has its own independent recovery timer.
        elif status != previous:
            if self._connection_dialog is None:
                self._connection_dialog = QMessageBox(self)
                self._connection_dialog.setWindowTitle("POD Go Connection Check")
                self._connection_dialog.setIcon(QMessageBox.Icon.Information)
                self._connection_dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
                self._connection_dialog.setModal(False)
            self._connection_dialog.setText(message)
            self._connection_dialog.setDetailedText(result.get("detail", ""))
            self._connection_dialog.show()
            self._connection_dialog_token = getattr(self, "_connection_dialog_token", 0) + 1
            token = self._connection_dialog_token

            def close_notice(expected=token):
                dialog = self._connection_dialog
                if expected == getattr(self, "_connection_dialog_token", None) and dialog is not None:
                    dialog.close()
                    if self._connection_dialog is dialog:
                        self._connection_dialog = None

            QTimer.singleShot(3000, close_notice)
        # One worker at a time; no retry loops or resets inside a failed read.
        self._catalog_timer.start(30000 if status != "connected" else 60000)

    def _apply_catalog(self, presets) -> None:
        if not self._catalog_alive:
            return
        self._catalog_signature = json.dumps(presets, sort_keys=True, ensure_ascii=False)
        self._catalog_presets = list(presets)
        shown = self._shown_presets()
        saved = {(str(p.get("setlist") or "user"), int(p["slot"])): p for p in shown}
        display = []
        for preset in presets:
            key = (str(preset.get("setlist") or "user"), int(preset["slot"]))
            historical = saved.pop(key, preset)
            display.append(historical if self._assign_take is not None else preset)
        display.extend(saved.values())
        while self.pill_layout.count():
            item = self.pill_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._pills = []
        for preset in display:
            pill = QPushButton(f"[{preset['slot_label']}] {preset['name']}", self.pill_host)
            pill.setCheckable(True)
            pill.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.preset = preset
            pill.toggled.connect(lambda _checked, source=pill: self._toggle_pill(source))
            self.pill_layout.addWidget(pill)
            self._pills.append(pill)
        self.pill_layout.addStretch(1)
        self._sync_pills()
        self._style_pills()

    def _style_pills(self) -> None:
        theme = self.theme
        for pill in self._pills:
            color = preset_color(pill.preset)
            pill.color = color
            ink = _ink_on(color)
            pill.setStyleSheet(
                "QPushButton {"
                f"background:{color.name()}; color:{ink};"
                f"border:1px solid {color.name()}; border-radius:12px;"
                "padding:4px 10px; text-align:left;"
                "}"
                "QPushButton:checked {"
                f"background:{color.name()}; color:{ink};"
                f"border:2px solid {theme['ink']};"
                "}"
            )

    def _inherit_from_active(self, active) -> None:
        """A temporary clone keeps the source preset's tag on the next take."""
        if not active:
            return
        parsed = parse_work_name(active.get("name") or "")
        if parsed is None or not parsed["source_label"]:
            self._inherit_key = None
            return
        key = (parsed["source_label"], parsed["subject"])
        if key == self._inherit_key:
            return
        source = source_preset(self._catalog_presets, parsed["source_label"])
        if source is None:
            return
        self._inherit_key = key
        self._pending = [source]
        if self._assign_take is None:
            self._sync_pills()

    def _shown_presets(self) -> list[dict]:
        if self._assign_take is None:
            return list(self._pending)
        try:
            return take_presets(self._assign_take)
        except FileNotFoundError:
            return []

    def _sync_pills(self) -> None:
        chosen = {
            (str(item.get("setlist") or "user"), int(item["slot"]))
            for item in self._shown_presets()
            if item.get("slot") is not None
        }
        for pill in self._pills:
            preset = pill.preset
            key = (str(preset.get("setlist") or "user"), int(preset["slot"]))
            pill.blockSignals(True)
            pill.setChecked(key in chosen)
            pill.blockSignals(False)

    def _toggle_pill(self, _pill) -> None:
        chosen = [pill.preset for pill in self._pills if pill.isChecked()]
        if self._assign_take is None:
            self._pending = chosen
            return
        assign_presets(self._assign_take, chosen)
        for row in self._rows:
            if row.take_id == self._assign_take:
                row.set_tags(chosen)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.MouseButtonPress and self._rows:
            self._dismiss_rename_at(event.globalPosition().toPoint())
        return super().eventFilter(watched, event)

    def _dismiss_rename_at(self, global_pos) -> None:
        for row in list(self._rows):
            editor = row._editor
            if editor is None:
                continue
            if editor.rect().contains(editor.mapFromGlobal(global_pos)):
                return
            typed = editor.text().strip()
            row._close_editor(commit=bool(typed) and typed != row.label.text().strip())
            return

    def _begin_rename(self, take_id: str | None = None) -> None:
        chosen = take_id or self._selected
        if not chosen:
            return
        self._select(chosen)
        for row in self._rows:
            if row.take_id == chosen:
                row.start_rename()
                return

    def _apply_rename(self, take_id: str, name: str) -> None:
        try:
            rename_take(take_id, name)
        except Exception as exc:  # noqa: BLE001 — keep the old name on a bad write
            self._show_error(str(exc))
            return
        self._show_error("")
        self.reload_takes(select=take_id)

    def _delete(self, take_id: str) -> None:
        if self.transport.mode == "playing" and self._selected == take_id:
            self._stop_playback()
        try:
            delete_take(take_id)
        except Exception as exc:  # noqa: BLE001 — keep the list if the file is locked
            self._show_error(str(exc))
            return
        if self._selected == take_id:
            self._selected = None
        self._show_error("")
        self.reload_takes()

    def _play_selected(self) -> None:
        if self._audio_busy:
            self._show_error("Checking audio connection. Please try again shortly.")
            return
        if self.transport.mode != "idle" or self._selected is None:
            return
        take = next((item for item in list_takes() if item["id"] == self._selected), None)
        if take is None:
            return
        try:
            samples, samplerate = read_wav(Path(take["path"]))
            self._player.start(samples, samplerate, _tone_index(samples))
        except Exception as exc:  # noqa: BLE001 — playback stays in the one error line
            self._show_error(str(exc))
            return
        self._show_error("")
        self.transport.set_mode("playing")
        self._watch.start()

    def _watch_playback(self) -> None:
        if self.transport.mode != "playing":
            self._watch.stop()
            return
        if not self._player.active:
            self.transport.set_mode("idle")
            self._watch.stop()

    def _stop_playback(self) -> None:
        self._player.stop()
        self._watch.stop()
        self.transport.set_mode("idle")

    def _begin_recording(self) -> None:
        if self._audio_busy or self._audio_fault:
            self.transport.set_mode("idle")
            self._show_error("Stopped due to connection check or audio error. Please check the connection.")
            return
        if self.transport.mode == "playing":
            self._stop_playback()
        if self._device is None:
            self.transport.set_mode("idle")
            self._show_error(self.audio_status.text())
            return
        try:
            self._recorder = Recorder(
                int(self._device["index"]),
                DI_CHANNEL,
                TONE_CHANNEL,
                samplerate=48000,
            )
            self._recorder.start()
        except Exception as exc:  # noqa: BLE001 — the button returns to idle
            if self._recorder is not None:
                try:
                    self._recorder.stop()
                except Exception:
                    pass
            self._recorder = None
            self._audio_fault = True
            self.transport.set_mode("idle")
            self._show_error(f"Recording start failed · auto-retry stopped: {exc}")
            return
        self._show_error("")
        self._tempo_bpm = None
        self.transport.set_mode("recording")
        self._meter.start()

    def _follow_tempo(self) -> None:
        recorder = self._recorder
        if self.transport.mode != "recording" or recorder is None:
            self._meter.stop()
            return
        if not recorder.running:
            self._stop()
            self._audio_fault = True
            self._show_error("Recording connection interrupted. Please check the take list. Not restarting automatically.")
            return
        bpm = choose_tempo(recorder.recent(8), recorder.samplerate, self._tempo_bpm)
        if bpm is None:
            return
        self._tempo_bpm = bpm
        self.transport.set_bpm(bpm)

    def _stop(self) -> None:
        self._meter.stop()
        if self.transport.mode == "playing":
            self._stop_playback()
            return
        if self._recorder is not None and self._recorder.active:
            recorder = self._recorder
            samples, samplerate = recorder.stop()
            self._recorder = None
            self.transport.set_mode("idle")
            saved = self.finish_take(samples, samplerate)
            if recorder.last_stop_error:
                self._audio_fault = True
                outcome = "received audio saved" if saved else "no audio to save"
                self._show_error(f"Recording connection interrupted · {outcome}: {recorder.last_stop_error}")
            return
        self.transport.set_mode("idle")

    def finish_take(self, samples: np.ndarray, samplerate: int) -> dict | None:
        """Store the stereo buffer and add it to the list."""
        if samples.size == 0:
            self._show_error("Recording is empty.")
            return None
        samples = trim_edge_silence(np.asarray(samples, dtype=np.float32), samplerate)
        if samples.size == 0:
            self._show_error("Recording is empty.")
            return None
        device_name = "POD Go"
        if self._device is not None:
            device_name = f"{self._device['name']} [{self._device['host']}]"
        meta = store_take(
            samples,
            samplerate,
            device=device_name,
            di_channel=DI_CHANNEL + 1,
            tone_channel=TONE_CHANNEL + 1,
            presets=self._pending,
        )
        self._show_error("")
        self._selected = meta["id"]
        self.reload_takes(select=meta["id"])
        self._edit_next_recording()
        return meta


def _with_alpha(color: str, alpha: int) -> QColor:
    ink = QColor(color)
    ink.setAlpha(alpha)
    return ink


def _tone(color: str, lift: int, alpha: int) -> QColor:
    ink = QColor(color)
    if lift >= 0:
        ink = ink.lighter(100 + lift)
    else:
        ink = ink.darker(100 - lift)
    ink.setAlpha(alpha)
    return ink


def _paint_disc(painter: QPainter, color: str, alpha: int) -> None:
    rect = QRectF(42, 42, 48, 48)
    light = QRadialGradient(rect.left() + 16, rect.top() + 14, rect.width() * 0.85)
    light.setColorAt(0.0, _tone(color, 62, alpha))
    light.setColorAt(0.38, _tone(color, 12, alpha))
    light.setColorAt(1.0, _tone(color, -28, max(30, int(alpha * 0.9))))
    painter.setBrush(QBrush(light))
    painter.drawEllipse(rect)
    painter.setBrush(QColor(255, 248, 236, max(8, int(alpha * 0.2))))
    painter.drawEllipse(QRectF(rect.left() + 13, rect.top() + 8, 16, 9))


def _paint_square(painter: QPainter, color: str, alpha: int) -> None:
    rect = QRectF(43, 43, 46, 46)
    face = QLinearGradient(rect.topLeft(), rect.bottomRight())
    face.setColorAt(0.0, _tone(color, 48, alpha))
    face.setColorAt(0.45, _tone(color, 6, alpha))
    face.setColorAt(1.0, _tone(color, -22, max(30, int(alpha * 0.92))))
    painter.setBrush(QBrush(face))
    painter.drawRoundedRect(rect, 5, 5)
    painter.setBrush(QColor(255, 250, 242, max(8, int(alpha * 0.16))))
    painter.drawRoundedRect(QRectF(rect.left() + 8, rect.top() + 5, 20, 6), 2, 2)


def _rounded_polygon(points: list[QPointF], radius: float) -> QPainterPath:
    """A polygon whose corners are quadratic curves instead of sharp tips."""
    path = QPainterPath()
    count = len(points)
    if count < 3 or radius <= 0:
        return path
    starts: list[QPointF] = []
    ends: list[QPointF] = []
    for index, corner in enumerate(points):
        to_previous = points[(index - 1) % count] - corner
        to_next = points[(index + 1) % count] - corner
        length_previous = math.hypot(to_previous.x(), to_previous.y())
        length_next = math.hypot(to_next.x(), to_next.y())
        if length_previous == 0 or length_next == 0:
            starts.append(QPointF(corner))
            ends.append(QPointF(corner))
            continue
        trim = min(radius, length_previous / 2, length_next / 2)
        starts.append(corner + to_previous * (trim / length_previous))
        ends.append(corner + to_next * (trim / length_next))
    path.moveTo(starts[0])
    for index, corner in enumerate(points):
        path.quadTo(corner, ends[index])
        path.lineTo(starts[(index + 1) % count])
    path.closeSubpath()
    return path


def _paint_play(painter: QPainter, color: str, alpha: int) -> None:
    shape = _rounded_polygon([QPointF(46, 36), QPointF(46, 96), QPointF(98, 66)], 10)
    face = QLinearGradient(QPointF(46, 36), QPointF(98, 96))
    face.setColorAt(0.0, _tone(color, 58, alpha))
    face.setColorAt(0.42, _tone(color, 8, alpha))
    face.setColorAt(1.0, _tone(color, -26, max(30, int(alpha * 0.9))))
    painter.setBrush(QBrush(face))
    painter.drawPath(shape)
    painter.setBrush(QColor(255, 252, 244, max(8, int(alpha * 0.18))))
    painter.drawPath(_rounded_polygon([
        QPointF(52, 44),
        QPointF(52, 58),
        QPointF(66, 51),
    ], 2.5))


def _colorref(color: str) -> int:
    ink = QColor(color)
    return ink.red() | (ink.green() << 8) | (ink.blue() << 16)


def _settings_path() -> Path:
    override = os.environ.get("PODGOAI_SETTINGS")
    if override:
        return Path(override)
    root = os.environ.get("LOCALAPPDATA", str(Path.home()))
    return Path(root) / "PodgoAI" / "recorder.json"


def _match_titlebar(widget: QWidget, dark: bool, caption: str, text: str, edge: str) -> None:
    """Paint the Windows caption to match the window. Light stays the system bar."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        hwnd = int(widget.winId())
        dwm = ctypes.WinDLL("dwmapi")

        def put(attribute: int, value: int) -> None:
            packed = ctypes.c_uint(value & 0xFFFFFFFF)
            dwm.DwmSetWindowAttribute(
                hwnd,
                attribute,
                ctypes.byref(packed),
                ctypes.sizeof(packed),
            )

        put(20, 1 if dark else 0)
        if dark:
            put(35, _colorref(caption))
            put(36, _colorref(text))
            put(34, _colorref(edge))
            return
        put(35, 0xFFFFFFFF)
        put(36, 0xFFFFFFFF)
        put(34, 0xFFFFFFFF)
    except Exception:
        return


def _tone_index(samples: np.ndarray) -> int:
    """Right side of a DI/tone pair. A raw four-channel take keeps USB 1 first."""
    if samples.ndim != 2 or samples.shape[1] < 2:
        return 0
    if samples.shape[1] >= 4:
        return 0
    return 1


def _take_label(take: dict) -> str:
    name = str(take.get("name") or "").strip()
    if name:
        return name
    created = str(take.get("created") or take["id"]).replace("T", " ")
    return created[:16]


def main() -> int:
    import sys

    app = QApplication.instance() or QApplication(sys.argv)
    window = RecorderWindow()
    window.show()
    return app.exec()

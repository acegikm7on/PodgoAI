"""The dedicated A/B window for two stored output measurements.

Plays the same window the band graph is computed from. Reports process start,
window display and audio readiness as separate facts in SESSION.ready.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from podgoai.record.ab import THEME, CompareWindow, PairPlayer

COLOR_A = "#ffb454"
COLOR_B = "#4fd1c5"
CENTERS = ("31.25", "62.5", "125", "250", "500", "1k", "2k", "4k", "8k", "16k")


def db_text(value, unit=" dBFS"):
    return "n/a" if value is None else f"{value:.2f}{unit}"


def delta_text(value):
    return "n/a" if value is None else f"{value:+.2f} dB"


class Ready:
    """Stage markers for the MCP side. Each stage is written only once it is true."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.data = {"process_started": None, "window_visible": None, "audio_ready": None,
                     "stream_opened": False, "output_device": None, "audio_error": None}

    def mark(self, **fields):
        self.data.update(fields)
        if self.path is None:
            return
        temporary = self.path.with_name(self.path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            temporary.write_text(json.dumps(self.data), encoding="utf-8")
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def stage(self, name, **fields):
        self.mark(**{name: time.time()}, **fields)


class BandChart(QWidget):
    """Ten POD Go graphic-EQ bands of the playing window, A and B overlaid."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 190)
        self._series = {"a": [], "b": []}

    def set_bands(self, bands_a, bands_b):
        self._series = {"a": list(bands_a), "b": list(bands_b)}
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(THEME["row"]))
        left, right, top, bottom = 38, 10, 10, 24
        area = QRectF(left, top, self.width() - left - right, self.height() - top - bottom)
        values = [v for series in self._series.values() for v in series if v is not None]
        painter.setPen(QPen(QColor(THEME["line"]), 1))
        painter.drawRect(area)
        if not values:
            painter.setPen(QColor(THEME["muted"]))
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, "no band data")
            return
        low, high = min(values) - 3.0, max(values) + 3.0
        span = max(high - low, 1.0)

        def point(index, value):
            x = area.left() + area.width() * (index + 0.5) / len(CENTERS)
            return QPointF(x, area.bottom() - area.height() * (value - low) / span)

        painter.setPen(QColor(THEME["muted"]))
        for step in range(5):
            value = low + span * step / 4
            y = area.bottom() - area.height() * step / 4
            painter.drawText(QRectF(0, y - 8, left - 4, 16), Qt.AlignmentFlag.AlignRight, f"{value:.0f}")
            painter.setPen(QPen(QColor(THEME["line"]), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(QColor(THEME["muted"]))
        for index, label in enumerate(CENTERS):
            x = area.left() + area.width() * (index + 0.5) / len(CENTERS)
            painter.drawText(QRectF(x - 24, area.bottom() + 4, 48, 16), Qt.AlignmentFlag.AlignCenter, label)
        for side, color in (("a", COLOR_A), ("b", COLOR_B)):
            pen = QPen(QColor(color), 2)
            painter.setPen(pen)
            previous = None
            for index, value in enumerate(self._series[side]):
                if value is None:
                    previous = None
                    continue
                current = point(index, value)
                if previous is not None:
                    painter.drawLine(previous, current)
                painter.setBrush(QColor(color))
                painter.drawEllipse(current, 3, 3)
                previous = current


class OutputCompareWindow(CompareWindow):
    """A and B loop the measured window. The graph shows the band energy of that window."""

    def __init__(self, record, arrays, rate, choice_path, ready=None):
        inputs = record["inputs"]
        super().__init__(arrays["a_0"], arrays["b_0"], rate, choice_path)
        self._record = record
        self._arrays = arrays
        self._rate = rate
        self._ready = ready or Ready(None)
        self._input = 0
        self._reported = False
        self.setWindowTitle("A/B · Measured outputs")
        self.setMinimumSize(460, 440)
        self.setMaximumSize(16777215, 16777215)
        self.resize(460, 460)
        layout = self.layout()
        self._header = QLabel()
        self._header.setTextFormat(Qt.TextFormat.PlainText)
        layout.insertWidget(0, self._header)
        self._chooser = None
        if len(inputs) > 1:
            self._chooser = QComboBox()
            for index, item in enumerate(inputs):
                self._chooser.addItem(f"Input {index + 1} · {item['take_id']}")
            self._chooser.currentIndexChanged.connect(self.select_input)
            layout.insertWidget(1, self._chooser)
        self._mode = "raw"
        self._segment_start = None  # None plays the measured window
        controls = QWidget()
        row = QHBoxLayout(controls)
        row.setContentsMargins(0, 0, 0, 0)
        self._mode_box = QComboBox()
        self._mode_box.addItem("Measured levels", "raw")
        self._mode_box.addItem("Level matched", "normalized")
        self._mode_box.currentIndexChanged.connect(lambda i: self.set_mode(self._mode_box.itemData(i)))
        self._start_box = QDoubleSpinBox()
        self._start_box.setDecimals(1)
        self._start_box.setSingleStep(0.5)
        self._start_box.setSuffix(" s")
        self._start_box.valueChanged.connect(self.set_segment)
        row.addWidget(self._mode_box)
        row.addWidget(self._start_box)
        layout.insertWidget(layout.count() - 1, controls)
        self._gain = QLabel()
        self._gain.setTextFormat(Qt.TextFormat.PlainText)
        self._gain.setWordWrap(True)
        layout.insertWidget(layout.count() - 1, self._gain)
        self._applied = {"mode": "raw", "gain_a_db": 0.0, "gain_b_db": 0.0}
        self._chart = BandChart()
        layout.insertWidget(layout.count() - 1, self._chart)
        self._stats = QLabel()
        self._stats.setTextFormat(Qt.TextFormat.PlainText)
        self._stats.setWordWrap(True)
        layout.insertWidget(layout.count() - 1, self._stats)
        self._buttons["a"].setText("A")
        self._buttons["b"].setText("B")
        self._next_button.setText("Finish comparison")
        self.show_input(0)

    @property
    def current_input(self):
        return self._record["inputs"][self._input]

    def show_input(self, index):
        item = self._record["inputs"][index]
        self._input = index
        self._segment_start = None
        full = item.get("full_seconds", item["window"]["seconds"])
        self._start_box.blockSignals(True)
        self._start_box.setRange(0.0, max(0.0, full - item["window"]["seconds"]))
        self._start_box.setValue(item["window"]["start_seconds"])
        self._start_box.setEnabled(f"a_full_{index}" in self._arrays)
        self._start_box.blockSignals(False)
        self._chart.set_bands(list(item["a"]["bands_db"].values()), list(item["b"]["bands_db"].values()))
        labels = self._record["labels"]
        a, b, d = item["a"], item["b"], item["b_minus_a"]
        note = "" if item["alignment_verified"] else "\nTime alignment is unverified. Playback uses the recorded output without delay correction."
        if self._record.get("interpretation"):
            note += "\n" + self._record["interpretation"]
        self._stats.setText(
            f"{labels['a']}: RMS {db_text(a['rms_dbfs'])} · Peak {db_text(a['peak_dbfs'])}\n"
            f"{labels['b']}: RMS {db_text(b['rms_dbfs'])} · Peak {db_text(b['peak_dbfs'])}\n"
            f"B−A: Window RMS {delta_text(d['window_rms_db'])} · Full-take RMS {delta_text(d['full_take_rms_db'])}"
            f" · Window starts at {item['window']['start_seconds']:.2f} s{note}")
        self._load()

    def set_mode(self, mode):
        self._mode = mode
        self._load()

    def set_segment(self, start_seconds):
        """Replay the same chosen segment on both sides; measured numbers stay as recorded."""
        self._segment_start = float(start_seconds)
        self._load()

    def _segment(self):
        index, item = self._input, self.current_input
        if self._segment_start is None:
            return self._arrays[f"a_{index}"], self._arrays[f"b_{index}"], item.get("normalized_playback")
        length = round(item["window"]["seconds"] * self._rate)
        start = round(self._segment_start * self._rate)
        a = self._arrays[f"a_full_{index}"][start:start + length]
        b = self._arrays[f"b_full_{index}"][start:start + length]
        return a, b, None

    def _load(self):
        from podgoai.record.output_listen import ListenError, playback_buffers
        a, b, gains = self._segment()
        try:
            play_a, play_b, applied = playback_buffers(a, b, self._mode, gains)
        except ListenError as error:
            play_a, play_b, applied = playback_buffers(a, b, "raw")
            applied["unavailable"] = str(error)
        self._player.halt()
        self._playing = None
        self._player.set_buffers(play_a, play_b, self._rate)
        self._applied = applied
        labels, item = self._record["labels"], self.current_input
        mode = "Level matched" if applied["mode"] == "normalized" else "Measured levels"
        where = ("measurement window" if self._segment_start is None else f"window at {self._segment_start:.1f} s")
        self._header.setText(f"{labels['a']}   ↔   {labels['b']}   |   {mode} · "
                             f"{item['window']['seconds']:.1f} s loop · {where}")
        if applied["mode"] == "raw":
            text = "Playback gain: none (measured levels)"
            if applied.get("unavailable"):
                text += " · Level matching unavailable: one side has no measurable level"
        else:
            text = f"Playback gain: A {applied['gain_a_db']:+.2f} dB · B {applied['gain_b_db']:+.2f} dB"
            if applied["common_attenuation_db"] < 0:
                text += f" (includes {applied['common_attenuation_db']:+.2f} dB on both sides to preserve peak headroom)"
        self._gain.setText(text + "\nGain affects playback only. Recordings and measurements stay unchanged.")
        self._paint()

    def select_input(self, index):
        self.show_input(int(index))

    def _paint(self):
        super()._paint()
        for side, color in (("a", COLOR_A), ("b", COLOR_B)):
            button = self._buttons.get(side)
            if button is not None and side != self._playing:
                button.setStyleSheet(button.styleSheet() + f"border-bottom:3px solid {color};")

    def _write(self, preference):
        if self._wrote:
            return
        self._wrote = True
        self._choice_path.write_text(json.dumps({
            "session_id": self._record["session_id"], "preference": preference,
            "input_id": self.current_input["input_id"], "preset_adopted": False,
            "playback": {**self._applied, "segment_start_seconds": self._segment_start},
            "purpose": "output_ab_listening"}), encoding="utf-8")

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self.report_ready)

    def report_ready(self):
        """Window display and audio readiness, each only when observed."""
        if self._reported or not (self.isVisible() and self.width() > 0 and self.height() > 0):
            return
        self._reported = True
        self._ready.stage("window_visible")
        try:
            from podgoai.record.devices import find_podgo_listen_output, list_output_devices
            device = find_podgo_listen_output(list_output_devices())
            if device is None:
                raise RuntimeError("POD Go USB 1/2 playback output not found")
        except Exception as error:
            self._ready.mark(audio_error=str(error))
            return
        self._ready.stage("audio_ready", output_device={"index": device["index"], "name": device["name"],
                                                         "host": device["host"]}, stream_opened=False)


def load_session(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    bundle = Path(record["bundle"])
    if bundle.parent.resolve() != path.parent.resolve():
        raise ValueError("bundle must belong to the session directory")
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != record["bundle_sha256"]:
        raise ValueError("A/B audio bundle changed")
    with np.load(bundle, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "samplerate"}
        rate = int(data["samplerate"])
    return record, arrays, rate


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("usage: python -m podgoai.record.output_ab SESSION.json")
    path = Path(args[0])
    ready = Ready(path.with_suffix(".ready.json"))
    ready.stage("process_started")
    try:
        record, arrays, rate = load_session(path)
        app = QApplication.instance() or QApplication(sys.argv)
        window = OutputCompareWindow(record, arrays, rate, path.with_suffix(".choice.json"), ready)
    except Exception as error:
        path.with_suffix(".error.json").write_text(json.dumps({"error": str(error), "stage": "startup"}), encoding="utf-8")
        raise
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

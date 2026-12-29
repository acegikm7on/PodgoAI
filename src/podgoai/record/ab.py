"""A window that loops two renders of one DI. Click A or B to change the tone."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

# Cool ink, separate from the recorder's warm paper.
FADE_SECONDS = 0.01
THEME = {
    "ground": "#10161c",
    "ink": "#e7eef4",
    "muted": "#8ea3b3",
    "line": "#24323c",
    "row": "#182229",
    "play": "#3c8dff",
    "next": "#1c2a33",
}


def press_side(playing: str | None, chosen: str) -> str | None:
    """The playing side after a click. The same side stops. The playhead stays."""
    if playing == chosen:
        return None
    return chosen


def fill_loop(samples: np.ndarray, position: int, frames: int) -> tuple[np.ndarray, int]:
    """Read `frames` from a looping buffer. The returned position is where it stopped."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    length = int(audio.size)
    out = np.zeros(frames, dtype=np.float32)
    if length <= 0 or frames <= 0:
        return out, 0
    pos = position % length
    filled = 0
    while filled < frames:
        count = min(frames - filled, length - pos)
        out[filled:filled + count] = audio[pos:pos + count]
        filled += count
        pos = 0 if pos + count >= length else pos + count
    return out, pos


def crossfade(
    outgoing: np.ndarray,
    incoming: np.ndarray,
    fade_left: int,
    fade_samples: int,
) -> tuple[np.ndarray, int]:
    """Linear mix on the listen output. The stored renders stay unchanged."""
    left = np.asarray(outgoing, dtype=np.float32).reshape(-1)
    right = np.asarray(incoming, dtype=np.float32).reshape(-1)
    mixed = right.copy()
    if fade_left <= 0 or fade_samples <= 0 or mixed.size == 0:
        return mixed, 0
    count = min(int(mixed.size), int(fade_left))
    index = np.arange(count, dtype=np.float32)
    keep = (float(fade_left) - index) / float(fade_samples)
    mixed[:count] = left[:count] * keep + right[:count] * (1.0 - keep)
    return mixed, int(fade_left) - count


class PairPlayer:
    """One playhead looping both renders. A click changes the tone, not the place."""

    def __init__(self) -> None:
        self._samples: dict[str, np.ndarray] = {}
        self._side = "a"
        self._settled = "a"
        self._fade_from = "a"
        self._fade_to = "a"
        self._fade_left = 0
        self._pos = 0
        self._rate = 48000
        self._stream = None
        self._lock = threading.Lock()

    def set_buffers(self, tone_a: np.ndarray, tone_b: np.ndarray, samplerate: int) -> None:
        self.halt()
        left = np.ascontiguousarray(tone_a, dtype=np.float32).reshape(-1)
        right = np.ascontiguousarray(tone_b, dtype=np.float32).reshape(-1)
        length = max(left.size, right.size, 1)
        if left.size < length:
            left = np.pad(left, (0, length - left.size))
        if right.size < length:
            right = np.pad(right, (0, length - right.size))
        self._samples = {"a": left[:length], "b": right[:length]}
        self._rate = samplerate
        self._side = "a"
        self._settled = "a"
        self._fade_from = "a"
        self._fade_to = "a"
        self._fade_left = 0
        self._pos = 0

    def press(self, side: str) -> str | None:
        if side not in self._samples:
            raise ValueError("side must be a or b")
        with self._lock:
            playing = self._side if self.active else None
            nxt = press_side(playing, side)
            if nxt is not None:
                self._side = nxt
            running = self.active
        if nxt is None:
            self.halt()
            return None
        if not running:
            with self._lock:
                self._settled = nxt
                self._fade_from = nxt
                self._fade_to = nxt
                self._fade_left = 0
            self._open()
        return nxt

    def halt(self) -> None:
        """Stop the sound and keep the playhead."""
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

    @property
    def active(self) -> bool:
        stream = self._stream
        return stream is not None and stream.active

    @property
    def side(self) -> str:
        return self._side

    @property
    def position(self) -> int:
        with self._lock:
            return self._pos

    def _open(self) -> None:
        import sounddevice as sd

        self.halt()
        from podgoai.record.devices import list_output_devices, find_podgo_listen_output
        from podgoai.record.reamp import resample
        output=find_podgo_listen_output(list_output_devices())
        if output is None:
            raise RuntimeError('POD Go USB playback output not found. Please check the connection.')
        if self._rate != 48000:
            for side,audio in self._samples.items():
                self._samples[side]=resample(audio,self._rate,48000)
            self._pos=round(self._pos*48000/self._rate)
            self._rate=48000
        # Explicit per-stream routing leaves Windows/other apps on PC speakers.
        self._stream = sd.OutputStream(
            device=output['index'],
            extra_settings=sd.WasapiSettings(exclusive=False),
            samplerate=self._rate,
            channels=2,
            dtype="float32",
            callback=self._on_frames,
        )
        try:
            self._stream.start()
        except Exception:
            self.halt()
            raise

    def _on_frames(self, outdata, frames, _time, _status) -> None:
        with self._lock:
            piece = self._render(frames)
        outdata[:, 0] = piece
        outdata[:, 1] = piece

    def _render(self, frames: int) -> np.ndarray:
        """Loop the active tone. A side change fades the listen output for 10 ms."""
        side = self._side
        current = self._samples.get(side)
        if current is None or current.size == 0:
            return np.zeros(frames, dtype=np.float32)
        fade_n = max(1, int(round(self._rate * FADE_SECONDS)))
        if self._fade_left > 0 and side == self._fade_from:
            self._fade_left = 0
            self._settled = side
        elif self._fade_left > 0 and side != self._fade_to:
            self._fade_left = fade_n
            self._fade_to = side
        if self._fade_left > 0:
            incoming, pos = fill_loop(current, self._pos, frames)
            outgoing, _same = fill_loop(self._samples[self._fade_from], self._pos, frames)
            piece, self._fade_left = crossfade(outgoing, incoming, self._fade_left, fade_n)
            self._pos = pos
            if self._fade_left <= 0:
                self._settled = side
            return piece
        if side != self._settled:
            incoming, pos = fill_loop(current, self._pos, frames)
            outgoing, _same = fill_loop(self._samples[self._settled], self._pos, frames)
            self._fade_from = self._settled
            self._fade_to = side
            piece, self._fade_left = crossfade(outgoing, incoming, fade_n, fade_n)
            self._pos = pos
            if self._fade_left <= 0:
                self._settled = side
            return piece
        piece, self._pos = fill_loop(current, self._pos, frames)
        return piece


class CompareWindow(QWidget):
    """A and B loop one performance. Next reports the side that is playing."""

    def __init__(self, tone_a: np.ndarray, tone_b: np.ndarray, samplerate: int, choice_path: Path) -> None:
        super().__init__()
        self.setWindowTitle("A/B")
        self.setFixedSize(196, 132)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self._choice_path = choice_path
        self._wrote = False
        self._player = PairPlayer()
        self._player.set_buffers(tone_a, tone_b, samplerate)
        self._playing: str | None = None
        self.setStyleSheet(f"background:{THEME['ground']}; color:{THEME['ink']};")

        self._buttons: dict[str, QPushButton] = {}
        row = QHBoxLayout()
        row.setSpacing(6)
        for side in ("a", "b"):
            button = QPushButton(side.upper())
            button.setFixedHeight(64)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, name=side: self._press(name))
            self._buttons[side] = button
            row.addWidget(button)

        nxt = QPushButton("Next")
        nxt.setFixedHeight(32)
        nxt.setCursor(Qt.CursorShape.PointingHandCursor)
        nxt.clicked.connect(self._next)
        self._next_button = nxt

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        layout.addLayout(row)
        layout.addWidget(nxt)
        self._paint()
        self._match_titlebar()

    def _match_titlebar(self) -> None:
        if sys.platform != "win32":
            return
        try:
            import ctypes

            from PySide6.QtGui import QColor

            hwnd = int(self.winId())
            dwm = ctypes.WinDLL("dwmapi")

            def colorref(hex_color: str) -> int:
                color = QColor(hex_color)
                return color.red() | (color.green() << 8) | (color.blue() << 16)

            def put(attribute: int, value: int) -> None:
                packed = ctypes.c_uint(value & 0xFFFFFFFF)
                dwm.DwmSetWindowAttribute(
                    hwnd,
                    attribute,
                    ctypes.byref(packed),
                    ctypes.sizeof(packed),
                )

            put(20, 1)
            put(35, colorref(THEME["ground"]))
            put(36, colorref(THEME["ink"]))
            put(34, colorref(THEME["line"]))
        except Exception:
            return

    def _press(self, side: str) -> None:
        try:
            self._playing = self._player.press(side)
        except Exception as error:
            self._playing=None
            self._choice_path.with_suffix('.error.json').write_text(json.dumps({'error':str(error),'output':'POD Go USB 1/2','windows_default_changed':False}),encoding='utf-8')
            from PySide6.QtCore import QTimer
            from PySide6.QtWidgets import QMessageBox
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle('A/B Playback')
            box.setText(str(error))
            QTimer.singleShot(3000, box.accept)
            box.exec()
        self._paint()

    def _preference(self) -> str | None:
        if self._playing is not None and self._player.active:
            return self._playing
        return None

    def _next(self) -> None:
        preference=self._preference()
        try:
            self._player.halt()
            self._write(preference)
        finally:
            self.close()

    def _write(self, preference: str | None) -> None:
        if self._wrote:
            return
        self._wrote = True
        self._choice_path.write_text(
            json.dumps({"preference": preference}),
            encoding="utf-8",
        )

    def _paint(self) -> None:
        for name, button in self._buttons.items():
            if name == self._playing:
                fill = THEME["play"]
                ink = "#f4f8ff"
            else:
                fill = THEME["row"]
                ink = THEME["ink"]
            button.setStyleSheet(
                f"background:{fill}; color:{ink}; border:1px solid {THEME['line']};"
                "border-radius:6px; font-size:20px; padding:0;"
            )
        self._next_button.setStyleSheet(
            f"background:{THEME['next']}; color:{THEME['muted']};"
            f"border:1px solid {THEME['line']}; border-radius:6px; font-size:13px; padding:0;"
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._match_titlebar()

    def closeEvent(self, event) -> None:
        try:
            self._player.halt()
        finally:
            if not self._wrote:
                self._write(None)
            super().closeEvent(event)


def load_compare(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    from podgoai.record.takes import read_wav

    audio, rate = read_wav(path)
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("A/B file needs tone A and tone B")
    return audio[:, 0], audio[:, 1], rate


def choice_path_for(wav: Path) -> Path:
    return wav.with_name(wav.stem + ".choice.json")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m podgoai.record.ab FILE.wav", file=sys.stderr)
        return 2
    wav = Path(args[0])
    tone_a, tone_b, rate = load_compare(wav)
    app = QApplication.instance() or QApplication(sys.argv)
    window = CompareWindow(tone_a, tone_b, rate, choice_path_for(wav))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

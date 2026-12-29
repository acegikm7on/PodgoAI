"""Setup check dialog: the server's local USB/audio checklist, read-only."""

from __future__ import annotations

import threading
from typing import Any

from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .client import fetch_preflight

MARKS = {"pass": "✔", "warn": "!", "fail": "✖", "unknown": "?", "manual": "☐"}
RECHECK_MS = 15000


class _Fetcher(QObject):
    done = Signal(dict)


class SetupCheckDialog(QDialog):
    """Ordered checklist; re-checks on demand and every 15 s while open."""

    def __init__(self, url: str, theme: dict[str, str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("PodgoAI Setup check")
        self.resize(560, 560)
        self._url = url
        self._theme = theme
        self._busy = False
        self._fetcher = _Fetcher()
        self._fetcher.done.connect(self.show_result)

        self._summary = QLabel("Checking…")
        self._recheck = QPushButton("Check again")
        self._recheck.clicked.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(self._summary, 1)
        top.addWidget(self._recheck)

        self._host = QWidget()
        self._list = QVBoxLayout(self._host)
        self._list.setContentsMargins(0, 0, 0, 0)
        self._list.setSpacing(6)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(self._host)

        note = QLabel("Fix one item, then check again. Setting changes are applied by the "
                      "agent only after you agree; this window never changes settings.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {theme['muted']}; font-size: 11px;")

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addWidget(scroll, 1)
        root.addWidget(note)
        self.setStyleSheet(f"QDialog {{ background: {theme['ground']}; color: {theme['ink']};"
                           " font-family: 'Segoe UI', 'Malgun Gothic'; font-size: 12px; }")

        self._timer = QTimer(self)
        self._timer.setInterval(RECHECK_MS)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    def refresh(self) -> None:
        if self._busy:
            return
        self._busy = True
        self._recheck.setEnabled(False)
        self._summary.setText("Checking…")
        threading.Thread(target=lambda: self._fetcher.done.emit(fetch_preflight(self._url)),
                         name="monitor-preflight", daemon=True).start()

    def show_result(self, result: dict[str, Any]) -> None:
        self._busy = False
        self._recheck.setEnabled(True)
        while self._list.count():
            item = self._list.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        checks = result.get("checks") or []
        if not checks:
            self._summary.setText("Setup check unavailable: " + str(result.get("error") or "no checks"))
            return
        counts = result.get("counts") or {}
        todo = sum(counts.get(k, 0) for k in ("fail", "warn"))
        self._summary.setText("All checks passed" if not todo else f"{todo} item(s) to fix")
        for check in checks:
            self._list.addWidget(self._row(check))
        self._list.addStretch(1)

    def _row(self, check: dict[str, Any]) -> QFrame:
        t = self._theme
        status = check.get("status", "unknown")
        color = {"pass": t["badge_ok"], "warn": t["badge_warn"], "fail": t["record"]}.get(status, t["muted"])
        card = QFrame()
        card.setStyleSheet(f"QFrame {{ background: {t['row']}; border: 1px solid {t['line']};"
                           " border-radius: 5px; }")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(3)
        head = QHBoxLayout()
        mark = QLabel(MARKS.get(status, "?"))
        mark.setStyleSheet(f"color: {color}; font-size: 14px; font-weight: 700; border: none;")
        title = QLabel(str(check.get("title") or check.get("id")))
        title.setStyleSheet(f"color: {t['ink']}; font-weight: 700; border: none;")
        state = QLabel(status.upper())
        state.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 700; border: none;")
        head.addWidget(mark)
        head.addWidget(title, 1)
        head.addWidget(state)
        layout.addLayout(head)
        for text, style in ((check.get("detail"), t["muted"]),
                            (check.get("fix") if status != "pass" else "", t["ink"])):
            if text:
                label = QLabel(str(text))
                label.setWordWrap(True)
                label.setTextInteractionFlags(Qt.TextSelectableByMouse)
                label.setStyleSheet(f"color: {style}; font-size: 11px; border: none;")
                layout.addWidget(label)
        return card

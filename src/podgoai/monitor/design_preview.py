"""Compact Monitor UI design preview. No MCP or USB connection.

  python -m podgoai.monitor.design_preview
  python -m podgoai.monitor.design_preview dark
"""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from podgoai.monitor.widgets import (
    FootswitchBar,
    INSPECTOR_ROW_GAP,
    INSPECTOR_ROW_H,
    footswitch_comparison_rows,
)
from podgoai.ui_theme import (
    category_accent,
    category_dimmed,
    category_tint,
    resolve_theme,
    themed_led_color,
)

CARD_MIN_W, CARD_H = 90, 56

BLOCKS = [
    {"slot": 0, "podgo_name": "Fassel", "category": "Wah", "bypass": "EXP Toe", "enabled": False, "params": {"Position": 0.5, "Level": 0.7}},
    {"slot": 1, "podgo_name": "Scream 808", "category": "Dist", "bypass": "FS5", "enabled": True, "params": {"Drive": 0.4, "Tone": 0.55, "Level": 0.6}},
    {"slot": 2, "podgo_name": "Simple EQ", "category": "EQ", "bypass": "FS1", "enabled": True, "params": {"Gain": 0.5, "Frequency": 0.4, "Q": 0.3}},
    {"slot": 3, "podgo_name": "Tube Drive", "category": "Dist", "bypass": "FS6", "enabled": False, "params": {"Drive": 0.5, "Level": 0.5}},
    {"slot": 4, "podgo_name": "FX Loop 1", "category": "Send/Return", "bypass": "FS2", "enabled": True, "params": {"Send": 0.5, "Return": 0.5}},
    {"slot": 5, "podgo_name": "Del Sol 300", "category": "Amp", "bypass": "", "enabled": False, "params": {"Drive": 0.4, "Bass": 0.5, "Mid": 0.5, "Treble": 0.55, "Presence": 0.4, "Master": 0.5}},
    {"slot": 6, "podgo_name": "2x12 Double C12N", "category": "Cab", "bypass": "", "enabled": False, "params": {"Level": 0.5}},
    {"slot": 7, "podgo_name": "Volume", "category": "Vol", "bypass": "EXP Toe", "enabled": True, "params": {"Volume": 0.7}},
    {"slot": 8, "podgo_name": "Vintage Digital", "category": "Delay", "bypass": "FS4", "enabled": True, "params": {
        "Time": 0.375, "Feedback": 0.32, "Mix": 0.25, "Scale": 1.0,
        "Low Cut": 0.12, "High Cut": 0.52, "Trails": True, "Level": 0.5,
    }},
    {"slot": 9, "podgo_name": "Dynamic Plate", "category": "Reverb", "bypass": "FS3", "enabled": True, "params": {"Decay": 0.4, "Mix": 0.3, "Predelay": 0.2}},
]

SNAPSHOTS = [
    {"index": 0, "name": "Rhythm", "valid": True, "color": 2},
    {"index": 1, "name": "Solo", "valid": True, "color": 8},
    {"index": 2, "name": "Ambient", "valid": True, "color": 5},
    {"index": 3, "name": "Delay", "valid": True, "color": 6},
]

FOOTSWITCHES = [
    {
        "id": "FS1", "label": "EQ", "color": 0,
        "bypass_slots": [2], "bypass_names": ["Simple EQ"], "controls": [],
        "assignments": [
            {"slot": 2, "kind": "bypass", "name": "Simple EQ", "off": False, "on": True, "mapping": "led_equals_enabled"},
        ],
    },
    {
        "id": "FS2", "label": "Loop", "color": 0,
        "bypass_slots": [4], "bypass_names": ["FX Loop 1"], "controls": [],
        "assignments": [
            {"slot": 4, "kind": "bypass", "name": "FX Loop 1", "off": False, "on": True, "mapping": "led_equals_enabled"},
        ],
    },
    {
        "id": "FS3", "label": "Verb", "color": 0,
        "bypass_slots": [9], "bypass_names": ["Dynamic Plate"], "controls": [],
        "assignments": [
            {"slot": 9, "kind": "bypass", "name": "Dynamic Plate", "off": False, "on": True, "mapping": "led_equals_enabled"},
        ],
    },
    {
        "id": "FS4", "label": "Delay", "color": 0,
        "bypass_slots": [8], "bypass_names": ["Vintage Digital"], "controls": [],
        "assignments": [
            {"slot": 8, "kind": "bypass", "name": "Vintage Digital", "off": False, "on": True, "mapping": "led_equals_enabled"},
        ],
    },
    {
        "id": "FS5", "label": "Drive", "color": 0,
        "bypass_slots": [1], "bypass_names": ["Scream 808"],
        "controls": [{"slot": 1, "block": "Scream 808", "param": "Level", "min": 0.2, "max": 0.7}],
        "assignments": [
            {"slot": 1, "kind": "bypass", "name": "Scream 808", "off": False, "on": True, "mapping": "led_equals_enabled"},
            {"slot": 1, "kind": "parameter", "name": "Scream 808", "param": "Level", "min": 0.2, "max": 0.7, "mapping": "controller_endpoints"},
        ],
    },
    {
        "id": "FS6", "label": "Solo", "color": 0,
        "bypass_slots": [3], "bypass_names": ["Tube Drive"],
        "controls": [
            {"slot": 8, "block": "Vintage Digital", "param": "Mix", "min": 0.1, "max": 0.45},
            {"slot": 9, "block": "Dynamic Plate", "param": "Decay", "min": 0.2, "max": 0.8},
            {"slot": 2, "block": "Simple EQ", "param": "Gain", "min": 0.0, "max": 0.5},
        ],
        "assignments": [
            {"slot": 3, "kind": "bypass", "name": "Tube Drive", "off": False, "on": True, "mapping": "led_equals_enabled"},
            {"slot": 8, "kind": "parameter", "name": "Vintage Digital", "param": "Mix", "min": 0.1, "max": 0.45, "mapping": "controller_endpoints"},
            {"slot": 9, "kind": "parameter", "name": "Dynamic Plate", "param": "Decay", "min": 0.2, "max": 0.8, "mapping": "controller_endpoints"},
            {"slot": 2, "kind": "parameter", "name": "Simple EQ", "param": "Gain", "min": 0.0, "max": 0.5, "mapping": "controller_endpoints"},
        ],
    },
    {"id": "FS7", "label": "FS7", "color": 0, "bypass_slots": [], "bypass_names": [], "controls": [], "assignments": []},
    {"id": "FS8", "label": "FS8", "color": 0, "bypass_slots": [], "bypass_names": [], "controls": [], "assignments": []},
    {
        "id": "EXP Toe", "label": "Multiple", "color": 0,
        "bypass_slots": [0, 7], "bypass_names": ["Fassel", "Volume"], "controls": [],
        "assignments": [
            {"slot": 0, "kind": "bypass", "name": "Fassel", "off": False, "on": True, "mapping": "led_equals_enabled"},
            {"slot": 7, "kind": "bypass", "name": "Volume", "off": False, "on": True, "mapping": "led_equals_enabled"},
        ],
    },
]


class ParamCell(QFrame):
    def __init__(self, name: str, value: str, fraction: float | None, theme: dict, accent: str):
        super().__init__()
        self.setObjectName("paramCell")
        self.setStyleSheet(
            f"QFrame#paramCell {{ background: {theme['row']}; border: 1px solid {theme['line']};"
            f" border-radius: 5px; }}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 6, 9, 6)
        layout.setSpacing(6)
        top = QHBoxLayout()
        title = QLabel(name)
        title.setStyleSheet(f"color: {theme['muted']}; font-size: 11px; border: none;")
        number = QLabel(value)
        number.setAlignment(Qt.AlignRight)
        number.setStyleSheet(
            f"color: {theme['ink']}; font-size: 12px; font-weight: 600; border: none;"
        )
        top.addWidget(title)
        top.addStretch()
        top.addWidget(number)
        layout.addLayout(top)
        if fraction is not None:
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(round(fraction * 1000))
            bar.setTextVisible(False)
            bar.setFixedHeight(4)
            bar.setStyleSheet(
                f"QProgressBar {{ background: {theme['bar_track']}; border: none; border-radius: 2px; }}"
                f"QProgressBar::chunk {{ background: {accent}; border-radius: 2px; }}"
            )
            layout.addWidget(bar)
        else:
            layout.addSpacing(4)


def _fmt_param(value: object) -> tuple[str, float | None]:
    if isinstance(value, bool):
        return ("On" if value else "Off", None)
    if isinstance(value, (int, float)):
        number = float(value)
        if 0.0 <= number <= 1.0:
            return (f"{number * 100:.0f}%", number)
        return (f"{number:g}", max(0.0, min(1.0, number)))
    return (str(value), None)


class CompactMonitor(QWidget):
    def __init__(self, theme_choice: str = "light") -> None:
        super().__init__()
        self.theme = resolve_theme(theme_choice)
        self.selected = 8
        self.editing = 8
        t = self.theme
        self.setWindowTitle(f"PodgoAI Monitor · Design Preview ({theme_choice})")
        self.resize(1040, 520)
        self.setMinimumSize(720, 400)
        self.setObjectName("monitor")
        self.setStyleSheet(
            f"QWidget#monitor {{ background: {t['ground']}; font-family: 'Segoe UI','Malgun Gothic'; }}"
            "QLabel { background: transparent; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(10)
        conn = QLabel("● Connected")
        conn.setStyleSheet(f"color:{t['badge_ok']}; font-size:12px; font-weight:600;")
        slot = QLabel("01A")
        slot.setStyleSheet(f"color:{t['muted']}; font-size:12px;")
        preset = QLabel("Example Preset")
        preset.setStyleSheet(f"color:{t['ink']}; font-size:22px; font-weight:700;")
        snap = QLabel("Rhythm")
        snap.setStyleSheet(f"color:{t['record']}; font-size:13px; font-weight:600;")
        badges = QLabel("APPLIED")
        badges.setStyleSheet(f"color:{t['muted']}; font-size:11px; font-weight:600;")
        follow = QCheckBox("Follow Agent")
        follow.setChecked(True)
        follow.setStyleSheet(f"color:{t['muted']}; font-size:11px;")
        title = QHBoxLayout()
        title.setSpacing(8)
        title.addWidget(slot)
        title.addWidget(preset)
        title.addWidget(snap)
        title.addStretch(1)
        header.addWidget(conn)
        header.addLayout(title, 1)
        header.addWidget(badges)
        header.addWidget(follow)
        root.addLayout(header)

        snaps = QHBoxLayout()
        snaps.setSpacing(6)
        for i, snap_info in enumerate(SNAPSHOTS):
            lab = QLabel(snap_info["name"])
            lab.setAlignment(Qt.AlignCenter)
            lab.setMinimumSize(84, 30)
            lab.setMaximumHeight(30)
            color = themed_led_color(snap_info["color"], t)
            active = i == 0
            bg = t["selected"] if active else t["row"]
            weight = "700" if active else "600"
            lab.setStyleSheet(
                f"QLabel {{ color:{t['ink']}; background:{bg}; border:2px solid {color};"
                f" border-radius:4px; padding:4px 8px; font-size:12px; font-weight:{weight}; }}"
            )
            snaps.addWidget(lab)
        snaps.addStretch()
        root.addLayout(snaps)

        self.chain_scroll = QScrollArea()
        self.chain_scroll.setFrameShape(QFrame.NoFrame)
        self.chain_scroll.setFixedHeight(CARD_H + 8)
        self.chain_scroll.setWidgetResizable(True)
        self.chain_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.chain_scroll.setStyleSheet("QScrollArea { background:transparent; border:none; }")
        self.chain_host = QWidget()
        self.chain_row = QHBoxLayout(self.chain_host)
        self.chain_row.setContentsMargins(0, 0, 0, 0)
        self.chain_row.setSpacing(4)
        self.chain_scroll.setWidget(self.chain_host)
        root.addWidget(self.chain_scroll)

        body = QHBoxLayout()
        body.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(4)
        self.inspector_title = QLabel()
        self.inspector_title.setStyleSheet(f"color:{t['ink']}; font-size:13px; font-weight:600;")
        mode = QLabel("READ ONLY")
        mode.setStyleSheet(f"color:{t['muted']}; font-size:11px;")
        section = QHBoxLayout()
        section.addWidget(self.inspector_title, 1)
        section.addWidget(mode)
        left.addLayout(section)
        self.param_host = QWidget()
        self.param_grid = QGridLayout(self.param_host)
        self.param_grid.setContentsMargins(0, 0, 0, 0)
        self.param_grid.setVerticalSpacing(INSPECTOR_ROW_GAP)
        self._capacity = max(len(b.get("params") or {}) for b in BLOCKS)
        natural = self._capacity * INSPECTOR_ROW_H + max(0, self._capacity - 1) * INSPECTOR_ROW_GAP
        self.param_scroll = QScrollArea()
        self.param_scroll.setWidgetResizable(True)
        self.param_scroll.setFrameShape(QFrame.NoFrame)
        self.param_scroll.setFixedHeight(natural)
        self.param_scroll.setWidget(self.param_host)
        left.addWidget(self.param_scroll, 0)
        left.addStretch(1)

        self.footswitches = FootswitchBar()
        self.footswitches.apply_theme(t)
        self.footswitches.set_footswitches(FOOTSWITCHES, chain=BLOCKS)

        body.addLayout(left, 3)
        body.addWidget(self.footswitches, 7)
        root.addLayout(body, 1)
        self.refresh()

    def refresh(self) -> None:
        t = self.theme
        while self.chain_row.count():
            item = self.chain_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for i, block in enumerate(BLOCKS):
            accent = category_accent(block["category"], t)
            if not block["enabled"]:
                accent = category_dimmed(accent)
            bg = category_tint(t, accent, mix=0.08)
            border = t["line"]
            border_w = 1
            ink = t["ink"] if block["enabled"] else t["muted"]
            # Preview approximation: solid = user select, dashed CSS ≈ agent focus.
            if i == self.selected and i == self.editing:
                border = t["ink"]
                border_w = 2
                bg = t["selected"]
                border_style = "solid"
            elif i == self.selected:
                border = t["ink"]
                border_w = 2
                bg = t["selected"]
                border_style = "solid"
            elif i == self.editing:
                border = accent
                border_w = 2
                border_style = "dashed"
            else:
                border_style = "solid"
            button = QPushButton(block["podgo_name"])
            button.setMinimumWidth(CARD_MIN_W)
            button.setFixedHeight(CARD_H)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet(
                f"QPushButton {{ background: {bg}; color: {ink};"
                f" border: {border_w}px {border_style} {border}; border-top: 3px solid {accent};"
                f" border-radius: 4px; font-size: 12px; font-weight: 700; padding: 4px; }}"
                f"QPushButton:hover {{ border-color: {accent}; }}"
            )
            button.clicked.connect(lambda _=False, index=i: self.select(index))
            self.chain_row.addWidget(button, 1)
        n = len(BLOCKS)
        gap = self.chain_row.spacing()
        self.chain_host.setMinimumWidth(n * CARD_MIN_W + max(0, n - 1) * gap)
        self.chain_host.setMinimumHeight(CARD_H)

        while self.param_grid.count():
            item = self.param_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        block = BLOCKS[self.selected]
        accent = category_accent(block["category"], t)
        title = f"{block['podgo_name']}   /   {block['category'].upper()}"
        if self.selected == self.editing:
            title += "   ·   AGENT"
        self.inspector_title.setText(title)
        params = list((block.get("params") or {}).items())
        for index, (param_name, raw) in enumerate(params):
            text, fraction = _fmt_param(raw)
            cell = ParamCell(param_name, text, fraction, t, accent)
            cell.setFixedHeight(INSPECTOR_ROW_H)
            self.param_grid.addWidget(cell, index, 0)
        used = len(params) * INSPECTOR_ROW_H + max(0, len(params) - 1) * INSPECTOR_ROW_GAP
        natural = self._capacity * INSPECTOR_ROW_H + max(0, self._capacity - 1) * INSPECTOR_ROW_GAP
        filler_h = max(0, natural - used)
        if filler_h:
            filler = QWidget()
            filler.setFixedHeight(filler_h)
            self.param_grid.addWidget(filler, len(params), 0)
        self.param_grid.setColumnStretch(0, 1)

    def select(self, index: int) -> None:
        self.selected = index
        self.refresh()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    theme = "light"
    for arg in args:
        if arg in ("light", "dark", "system"):
            theme = arg
    app = QApplication(sys.argv if argv is None else [sys.argv[0], *args])
    app.setStyle("Fusion")
    assert any(r["kind"] == "parameter" for r in footswitch_comparison_rows(FOOTSWITCHES[5]))
    window = CompactMonitor(theme_choice=theme)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

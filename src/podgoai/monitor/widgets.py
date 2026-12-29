"""Warm-minimal Monitor widgets: dense chain, grid params, quiet chrome."""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QPropertyAnimation,
    QTimer,
    Qt,
    Signal,
    Property,
)
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from podgoai.ui_theme import (
    PALETTES,
    category_accent,
    category_dimmed,
    category_tint,
    footswitch_accent,
    themed_led_color,
)

CARD_MIN_W, CARD_H = 90, 56
_ACCENT_BAR_H = 3
INSPECTOR_ROW_H = 30
INSPECTOR_ROW_GAP = 6


def _fmt_ctrl_value(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number - round(number)) < 1e-6:
        return str(int(round(number)))
    text = f"{number:.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _enabled_label(value: Any) -> str:
    if value is True:
        return "On"
    if value is False:
        return "Off"
    return "—"


def footswitch_comparison_rows(entry: dict[str, Any]) -> list[dict[str, str]]:
    """Rows for FS Off/On comparison. Parameter endpoints are not claimed as Off/On."""
    rows: list[dict[str, str]] = []
    raw = list(entry.get("assignments") or [])
    if raw:
        for item in raw:
            kind = str(item.get("kind") or "")
            if kind == "bypass":
                title = str(item.get("name") or f"#{item.get('slot', '?')}")
                rows.append(
                    {
                        "kind": "bypass",
                        "title": title,
                        "off": _enabled_label(item.get("off")),
                        "on": _enabled_label(item.get("on")),
                        "note": "",
                    }
                )
            elif kind == "parameter":
                name = str(item.get("name") or f"#{item.get('slot', '?')}")
                param = str(item.get("param") or "param")
                lo = item.get("min")
                hi = item.get("max")
                if lo is not None and hi is not None:
                    note = f"{_fmt_ctrl_value(lo)} ↔ {_fmt_ctrl_value(hi)}"
                else:
                    note = "endpoints unknown"
                rows.append(
                    {
                        "kind": "parameter",
                        "title": f"{name} · {param}",
                        "off": "—",
                        "on": "—",
                        "note": note,
                    }
                )
        return rows

    # Legacy fallback from bypass_names / controls.
    for name in entry.get("bypass_names") or []:
        rows.append(
            {
                "kind": "bypass",
                "title": str(name),
                "off": "Off",
                "on": "On",
                "note": "",
            }
        )
    for control in entry.get("controls") or []:
        block = str(control.get("block") or f"#{control.get('slot', '?')}")
        param = str(control.get("param") or "param")
        lo, hi = control.get("min"), control.get("max")
        note = (
            f"{_fmt_ctrl_value(lo)} ↔ {_fmt_ctrl_value(hi)}"
            if lo is not None and hi is not None
            else ""
        )
        rows.append(
            {
                "kind": "parameter",
                "title": f"{block} · {param}",
                "off": "—",
                "on": "—",
                "note": note,
            }
        )
    return rows


# Backward-compatible name used by earlier tests / preview.
def footswitch_assignment_rows(entry: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for item in footswitch_comparison_rows(entry):
        if item["kind"] == "bypass":
            detail = f"Bypass  {item['off']} → {item['on']}"
        elif item.get("note"):
            detail = item["note"]
        else:
            detail = "Parameter"
        rows.append({"kind": item["kind"], "title": item["title"], "detail": detail})
    return rows


def block_product_name(block: dict[str, Any]) -> str:
    """Name as shown on the POD Go / Edit product UI."""
    for key in ("podgo_name", "display_name", "model"):
        value = block.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "?"


def resolve_block_category(block: dict[str, Any]) -> str | None:
    if block.get("empty"):
        return None
    cat = block.get("category")
    if isinstance(cat, str) and cat:
        return cat
    model = block.get("model")
    if isinstance(model, str) and model:
        try:
            from podgoai.preset import catalog

            return catalog.display_category(model)
        except Exception:
            return None
    return None


class BlockCard(QFrame):
    """Name-only tile. User select = solid border; agent focus = marching dashes."""

    clicked = Signal(int)

    def __init__(self, slot: int, parent=None) -> None:
        super().__init__(parent)
        self.slot = slot
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumWidth(CARD_MIN_W)
        self.setFixedHeight(CARD_H)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._title = QLabel("")
        self._title.setAlignment(Qt.AlignCenter)
        self._title.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4 + _ACCENT_BAR_H, 4, 4)
        layout.setSpacing(0)
        layout.addWidget(self._title, 1)
        self._level = "normal"
        self._empty = False
        self._bypassed = False
        self._category: str | None = None
        self._accent = "#8C827A"
        self._theme = dict(PALETTES["light"])
        self._dash_offset = 0.0
        self._dash_timer = QTimer(self)
        self._dash_timer.setInterval(50)
        self._dash_timer.timeout.connect(self._tick_dash)
        self._apply_style()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.slot)
        super().mousePressEvent(event)

    def apply_theme(self, theme: dict[str, str]) -> None:
        self._theme = theme
        self._refresh_accent()
        self._apply_style()

    def set_block(self, block: dict[str, Any], *, level: str, badge: str = "") -> None:
        del badge
        self._level = level
        self._empty = bool(block.get("empty"))
        self._bypassed = False
        if self._empty:
            self._category = None
            self._title.setText("")
        else:
            self._category = resolve_block_category(block)
            self._title.setText(block_product_name(block))
            self._bypassed = not bool(block.get("enabled", True))
        self._refresh_accent()
        visual = (self._empty, self._bypassed, self._title.text(), level, self._accent)
        if visual != getattr(self, "_visual", None):
            self._visual = visual
            self._apply_style()
        self._sync_dash_timer()

    def _refresh_accent(self) -> None:
        if self._empty:
            self._accent = self._theme["line"]
            return
        accent = category_accent(self._category, self._theme)
        if self._bypassed:
            accent = category_dimmed(accent)
        self._accent = accent

    def _sync_dash_timer(self) -> None:
        want = (not self._empty) and self._level in ("agent", "editing", "both")
        if want and not self._dash_timer.isActive():
            self._dash_timer.start()
        elif not want and self._dash_timer.isActive():
            self._dash_timer.stop()

    def _tick_dash(self) -> None:
        self._dash_offset = (self._dash_offset + 1.5) % 18.0
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if self._empty:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(0, 0, self.width(), _ACCENT_BAR_H, QColor(self._accent))

        level = self._level
        if level == "editing":
            level = "agent"
        if level not in ("selected", "agent", "both"):
            return

        t = self._theme
        outer = self.rect().adjusted(1, 1, -1, -1)
        painter.setBrush(Qt.NoBrush)

        if level in ("selected", "both"):
            pen = QPen(QColor(t["ink"]), 2)
            pen.setStyle(Qt.SolidLine)
            painter.setPen(pen)
            painter.drawRoundedRect(outer, 4, 4)

        if level in ("agent", "both"):
            pen = QPen(QColor(self._accent), 2)
            pen.setStyle(Qt.DashLine)
            pen.setDashOffset(self._dash_offset)
            painter.setPen(pen)
            inset = outer.adjusted(3, 3, -3, -3) if level == "both" else outer.adjusted(1, 1, -1, -1)
            painter.drawRoundedRect(inset, 3 if level == "both" else 4, 3 if level == "both" else 4)

    def _apply_style(self) -> None:
        t = self._theme
        if self._empty:
            bg, border, ink = t["line"], t["line"], t["muted"]
        else:
            bg = category_tint(t, self._accent, mix=0.08)
            border = t["line"]
            ink = t["muted"] if self._bypassed else t["ink"]
            if self._level in ("selected", "both"):
                bg = t["selected"]
            # Focus rings are drawn in paintEvent (solid / marching dashes).
        self.setStyleSheet(
            f"BlockCard {{ background: {bg}; border: 1px solid {border}; border-radius: 4px; }}"
        )
        self._title.setStyleSheet(
            f"color: {ink}; font-size: 12px; font-weight: 700; background: transparent;"
        )


class ChainStrip(QWidget):
    """Horizontal signal chain — equal-width cards across available space."""

    block_selected = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cards: dict[int, BlockCard] = {}
        self._order: list[int] = []
        self._theme = dict(PALETTES["light"])
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setFixedHeight(CARD_H + 8)
        self._scroll = scroll
        self._row = QWidget()
        self._layout = QHBoxLayout(self._row)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self._layout.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        scroll.setWidget(self._row)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self.setFixedHeight(CARD_H + 10)

    def apply_theme(self, theme: dict[str, str]) -> None:
        self._theme = theme
        self._scroll.setStyleSheet("QScrollArea { background: transparent; border: 0; }")
        self._row.setStyleSheet("background: transparent;")
        for card in self._cards.values():
            card.apply_theme(theme)

    def set_chain(
        self,
        chain: list[dict[str, Any]],
        *,
        selected: int | None,
        editing: int | None,
        recent_slots: set[int],
        dirty: bool,
    ) -> None:
        del recent_slots, dirty
        order = [int(b.get("slot", 0)) for b in chain]
        by_slot = {int(b.get("slot", 0)): b for b in chain}

        if order != self._order:
            while self._layout.count():
                item = self._layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.hide()
            keep = set(order)
            for slot, card in list(self._cards.items()):
                if slot not in keep:
                    card.deleteLater()
                    del self._cards[slot]
            for slot in order:
                card = self._cards.get(slot)
                if card is None:
                    card = BlockCard(slot)
                    card.apply_theme(self._theme)
                    card.clicked.connect(self.block_selected.emit)
                    self._cards[slot] = card
                self._layout.addWidget(card, 1)
                card.show()
            self._order = list(order)

        agent = editing  # last MCP editing_slot = agent focus for now
        for slot in order:
            block = by_slot[slot]
            card = self._cards[slot]
            level = "normal"
            if selected == slot and agent == slot:
                level = "both"
            elif agent == slot:
                level = "agent"
            elif selected == slot:
                level = "selected"
            card.set_block(block, level=level)
            card.show()
        n = len(order)
        gap = self._layout.spacing()
        self._row.setMinimumWidth(
            max(CARD_MIN_W, n * CARD_MIN_W + max(0, n - 1) * gap) if n else CARD_MIN_W
        )
        self._row.setMinimumHeight(CARD_H)


class _LagBar(QWidget):
    """Primary bar (category accent) + neutral ghost (HP-style)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(4)
        self.setMinimumWidth(40)
        self._value = 0.0
        self._ghost = 0.0
        self._theme = dict(PALETTES["light"])
        self._accent: str | None = None
        self._anim = QPropertyAnimation(self, b"ghost", self)
        self._anim.setDuration(550)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)

    def apply_theme(self, theme: dict[str, str]) -> None:
        self._theme = theme
        self.update()

    def set_accent(self, accent: str | None) -> None:
        self._accent = accent
        self.update()

    def get_ghost(self) -> float:
        return self._ghost

    def set_ghost(self, value: float) -> None:
        self._ghost = max(0.0, min(1.0, float(value)))
        self.update()

    ghost = Property(float, get_ghost, set_ghost)

    def animating(self) -> bool:
        return self._anim.state() == QAbstractAnimation.State.Running

    def set_value(self, value: float, *, animate: bool = True) -> None:
        target = max(0.0, min(1.0, float(value)))
        self._value = target
        if not animate:
            self._anim.stop()
            self._ghost = target
            self.update()
            return
        self._anim.stop()
        self._anim.setStartValue(self._ghost)
        self._anim.setEndValue(target)
        self._anim.start()
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        t = self._theme
        primary = self._accent or t["bar"]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()
        painter.fillRect(rect, QColor(t["bar_track"]))
        gw = int(rect.width() * self._ghost)
        if gw > 0:
            painter.fillRect(rect.x(), rect.y(), gw, rect.height(), QColor(t["ghost"]))
        pw = int(rect.width() * self._value)
        if pw > 0:
            painter.fillRect(rect.x(), rect.y(), pw, rect.height(), QColor(primary))


def _bar_fraction(value: float, row: dict[str, Any]) -> float | None:
    lo = row.get("min")
    hi = row.get("max")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and hi > lo:
        return max(0.0, min(1.0, (float(value) - float(lo)) / (float(hi) - float(lo))))
    if 0.0 <= float(value) <= 1.0:
        return float(value)
    return None


def _format_value(val: Any) -> str:
    if isinstance(val, bool):
        return "On" if val else "Off"
    if isinstance(val, float):
        if abs(val) < 10:
            return f"{val:.3f}".rstrip("0").rstrip(".")
        return f"{val:.2f}"
    return str(val)


class ParamRow(QFrame):
    """Compact param cell: name · value · thin bar — fixed 30px row."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("paramCell")
        self.setFixedHeight(INSPECTOR_ROW_H)
        self.name = QLabel("")
        self.value = QLabel("")
        self.direction = QLabel("")
        self.bar = _LagBar()
        self.bar.setFixedHeight(3)
        self.value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.direction.setFixedWidth(10)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        top.addWidget(self.name, 1)
        top.addWidget(self.value)
        top.addWidget(self.direction)
        body = QVBoxLayout(self)
        body.setContentsMargins(8, 3, 8, 3)
        body.setSpacing(2)
        body.addLayout(top)
        body.addWidget(self.bar)
        self._highlight_until = 0.0
        self._theme = dict(PALETTES["light"])
        self._last_value: Any = None
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def apply_theme(self, theme: dict[str, str]) -> None:
        self._theme = theme
        self.bar.apply_theme(theme)
        self.name.setStyleSheet(f"color: {theme['muted']}; font-size: 11px; border: none;")
        self.value.setStyleSheet(
            f"color: {theme['ink']}; font-size: 12px; font-weight: 600; border: none;"
        )
        self.direction.setStyleSheet(f"color: {theme['record']}; font-size: 11px; border: none;")
        self._refresh_highlight()

    def set_accent(self, accent: str | None) -> None:
        self.bar.set_accent(accent)

    def set_param(
        self,
        row: dict[str, Any],
        *,
        change: dict[str, Any] | None = None,
    ) -> None:
        name = str(row.get("name", ""))
        val = row.get("value")
        self.name.setText(name)
        self.value.setText(_format_value(val))
        animate = (
            change is not None
            and isinstance(change.get("from"), (int, float))
            and isinstance(change.get("to"), (int, float))
            and not isinstance(change.get("from"), bool)
            and not isinstance(change.get("to"), bool)
        )

        if isinstance(val, bool):
            self.bar.hide()
            self.direction.setText("")
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            num = float(val)
            if animate:
                start = _bar_fraction(float(change["from"]), row)
                end = _bar_fraction(float(change["to"]), row)
                if start is not None and end is not None:
                    self.bar.show()
                    self.bar.set_ghost(start)
                    self.bar.set_value(end, animate=True)
                    self.direction.setText("↑" if end > start else "↓")
                    self._highlight_until = time.time() + 1.2
                else:
                    self.bar.hide()
                    self.direction.setText(
                        "↑" if float(change["to"]) > float(change["from"]) else "↓"
                    )
                    self._highlight_until = time.time() + 1.2
            else:
                frac = _bar_fraction(num, row)
                if frac is None:
                    self.bar.hide()
                else:
                    self.bar.show()
                    if not self.bar.animating() and self._last_value != val:
                        self.bar.set_value(frac, animate=False)
                if time.time() > self._highlight_until:
                    self.direction.setText("")
        else:
            self.bar.hide()
            self.direction.setText("")

        self._last_value = val
        self._refresh_highlight(change is not None)

    def _refresh_highlight(self, force: bool = False) -> None:
        t = self._theme
        if force or time.time() < self._highlight_until:
            bg = t["selected"]
        else:
            bg = t["row"]
        self.setStyleSheet(
            f"QFrame#paramCell {{ background: {bg}; border: 1px solid {t['line']};"
            f" border-radius: 5px; }}"
        )


class InspectorPanel(QWidget):
    """Single-column params; height locked to current-preset max param count."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._theme = dict(PALETTES["light"])
        self._header = QLabel("Inspector")
        self._mode = QLabel("READ ONLY")
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self._header, 1)
        head.addWidget(self._mode)
        self._grid = QGridLayout()
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(INSPECTOR_ROW_GAP)
        self._grid.setAlignment(Qt.AlignTop)
        wrap = QWidget()
        wrap.setLayout(self._grid)
        self._wrap = wrap
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(wrap)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll = scroll
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(head)
        layout.addWidget(scroll, 0)
        layout.addStretch(1)
        self._rows: dict[str, ParamRow] = {}
        self._filler: QWidget | None = None
        self._accent: str | None = None
        self._capacity = 1
        self._max_content_h: int | None = None
        self.setMinimumWidth(180)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self._sync_content_height()

    def apply_theme(self, theme: dict[str, str]) -> None:
        self._theme = theme
        self._header.setStyleSheet(
            f"font-size: 13px; font-weight: 600; color: {theme['ink']}; background: transparent;"
        )
        self._mode.setStyleSheet(f"font-size: 11px; color: {theme['muted']};")
        self._scroll.setStyleSheet("QScrollArea { background: transparent; border: 0; }")
        self._wrap.setStyleSheet("background: transparent;")
        for row in self._rows.values():
            row.apply_theme(theme)
            row.set_accent(self._accent)

    def set_follow_label(self, text: str) -> None:
        _ = text

    def set_capacity(self, max_params: int) -> None:
        """Lock list height to the tallest block in the current preset chain."""
        self._capacity = max(1, int(max_params))
        self._sync_content_height()
        self._relayout()

    def set_max_content_height(self, pixels: int | None) -> None:
        """Clamp when the window cannot fit the natural capacity height."""
        self._max_content_h = None if pixels is None else max(INSPECTOR_ROW_H, int(pixels))
        self._sync_content_height()

    def _natural_content_height(self) -> int:
        n = self._capacity
        return n * INSPECTOR_ROW_H + max(0, n - 1) * INSPECTOR_ROW_GAP

    def _sync_content_height(self) -> None:
        natural = self._natural_content_height()
        height = natural
        if self._max_content_h is not None:
            height = min(height, self._max_content_h)
        self._scroll.setFixedHeight(height)

    def set_params(
        self,
        title: str,
        params: list[dict[str, Any]],
        *,
        animations: dict[str, dict[str, Any]] | None = None,
        category: str | None = None,
    ) -> None:
        self._header.setText(title)
        self._accent = category_accent(category, self._theme)
        animations = animations or {}
        seen: set[str] = set()
        for item in params:
            name = str(item.get("name", ""))
            seen.add(name)
            row = self._rows.get(name)
            if row is None:
                row = ParamRow()
                row.apply_theme(self._theme)
                self._rows[name] = row
            row.set_accent(self._accent)
            row.set_param(item, change=animations.get(name))
            row.show()
        for name, row in list(self._rows.items()):
            if name not in seen:
                row.hide()
        self._relayout()

    def _relayout(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is None:
                continue
            if w is self._filler:
                self._filler = None
                w.deleteLater()
            else:
                w.setParent(self._wrap)
        visible = [row for row in self._rows.values() if row.isVisible()]
        for i, row in enumerate(visible):
            self._grid.addWidget(row, i, 0)
        used = len(visible) * INSPECTOR_ROW_H + max(0, len(visible) - 1) * INSPECTOR_ROW_GAP
        filler_h = max(0, self._natural_content_height() - used)
        if filler_h:
            filler = QWidget()
            filler.setFixedHeight(filler_h)
            self._filler = filler
            self._grid.addWidget(filler, len(visible), 0)
        self._grid.setColumnStretch(0, 1)
        self._sync_content_height()


class SnapshotStrip(QWidget):
    """Four rectangular snapshot boxes with LED-colored borders."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._theme = dict(PALETTES["light"])
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self._boxes: list[QLabel] = []
        for _ in range(4):
            lab = QLabel("")
            lab.setAlignment(Qt.AlignCenter)
            lab.setMinimumSize(84, 30)
            lab.setMaximumHeight(30)
            self._layout.addWidget(lab)
            self._boxes.append(lab)
        self._layout.addStretch(1)

    def apply_theme(self, theme: dict[str, str]) -> None:
        self._theme = theme

    def set_snapshots(self, snapshots: list[dict[str, Any]], current: int | None) -> None:
        t = self._theme
        for i, box in enumerate(self._boxes):
            snap = snapshots[i] if i < len(snapshots) else {}
            name = str(snap.get("name") or f"Snapshot {i + 1}")
            valid = bool(snap.get("valid", True))
            led = themed_led_color(snap.get("color"), t)
            active = current == i

            if not valid:
                text = "—"
                style = (
                    f"QLabel {{ color: {t['muted']}; background: {t['ground']};"
                    f" border: 1px dashed {t['line']}; border-radius: 4px;"
                    f" padding: 4px 8px; font-size: 11px; }}"
                )
            else:
                bg = t["selected"] if active else t["row"]
                weight = "700" if active else "600"
                text = name
                style = (
                    f"QLabel {{ color: {t['ink']}; background: {bg};"
                    f" border: 2px solid {led}; border-radius: 4px;"
                    f" padding: 4px 8px; font-size: 12px; font-weight: {weight}; }}"
                )
            if box.text() != text:
                box.setText(text)
            if box.styleSheet() != style:
                box.setStyleSheet(style)


# Backward-compatible alias for older imports / tests.
SnapshotPills = SnapshotStrip


class _FootswitchCell(QFrame):
    """Clickable FS tile with OFF/ON comparison summary."""

    clicked = Signal(str)

    def __init__(self, fs_id: str, parent=None) -> None:
        super().__init__(parent)
        self.fs_id = fs_id
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumSize(120, 88)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._head = QLabel("")
        self._cols = QLabel("OFF          ON")
        self._body = QLabel("")
        self._more = QLabel("")
        for lab in (self._head, self._cols, self._body, self._more):
            lab.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._body.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)
        layout.addWidget(self._head)
        layout.addWidget(self._cols)
        layout.addWidget(self._body, 1)
        layout.addWidget(self._more)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.fs_id)
        super().mousePressEvent(event)

    def set_summary(
        self,
        *,
        head: str,
        lines: list[str],
        more: str,
        ink: str,
        muted: str,
        bg: str,
        border: str,
        empty: bool,
    ) -> None:
        self._head.setText(head)
        self._cols.setVisible(not empty)
        self._body.setText("Unassigned" if empty else "\n".join(lines))
        self._more.setText(more)
        self._more.setVisible(bool(more))
        self.setStyleSheet(
            f"_FootswitchCell {{ background: {bg}; border: 2px solid {border};"
            f" border-radius: 6px; }}"
        )
        self._head.setStyleSheet(
            f"color: {ink}; font-size: 12px; font-weight: 700; background: transparent;"
        )
        self._cols.setStyleSheet(
            f"color: {muted}; font-size: 11px; font-weight: 600; background: transparent;"
        )
        self._body.setStyleSheet(
            f"color: {muted if empty else ink}; font-size: 11px;"
            f" font-family: 'Consolas','Cascadia Mono','Segoe UI'; background: transparent;"
        )
        self._more.setStyleSheet(
            f"color: {muted}; font-size: 11px; font-weight: 600; background: transparent;"
        )


def _format_compare_line(row: dict[str, str], width: int = 14) -> str:
    title = row["title"]
    if len(title) > width:
        title = title[: width - 1] + "…"
    if row["kind"] == "parameter" and row.get("note"):
        return f"{title:<{width}}  {row['note']}"
    return f"{title:<{width}}  {row['off']:<4}  {row['on']}"


class FootswitchDetailDialog(QDialog):
    """Read-only Off/On comparison for every assignment on one footswitch."""

    def __init__(
        self,
        entry: dict[str, Any],
        rows: list[dict[str, str]],
        theme: dict[str, str],
        parent=None,
    ) -> None:
        super().__init__(parent)
        fs_id = str(entry.get("id") or "Footswitch")
        label = str(entry.get("label") or fs_id)
        title = fs_id if label == fs_id else f"{fs_id} · {label}"
        self.setWindowTitle(title)
        self.setMinimumSize(420, 320)
        self.resize(480, 400)
        t = theme
        self.setStyleSheet(
            f"QDialog {{ background: {t['ground']}; color: {t['ink']}; }}"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        header = QLabel(title)
        header.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {t['ink']};")
        root.addWidget(header)
        count = QLabel(f"{len(rows)} assignment(s) · OFF / ON comparison")
        count.setStyleSheet(f"font-size: 11px; color: {t['muted']};")
        root.addWidget(count)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        host = QWidget()
        body = QVBoxLayout(host)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)
        if not rows:
            empty = QLabel("Unassigned")
            empty.setStyleSheet(f"color: {t['muted']}; font-size: 12px;")
            body.addWidget(empty)
        else:
            head_row = QHBoxLayout()
            for text, stretch in (("Assignment", 4), ("FS OFF", 1), ("FS ON", 1)):
                lab = QLabel(text)
                lab.setStyleSheet(
                    f"color: {t['muted']}; font-size: 11px; font-weight: 700;"
                )
                head_row.addWidget(lab, stretch)
            body.addLayout(head_row)
            for row in rows:
                card = QFrame()
                card.setStyleSheet(
                    f"QFrame {{ background: {t['row']}; border: 1px solid {t['line']};"
                    f" border-radius: 5px; }}"
                )
                card_layout = QVBoxLayout(card)
                card_layout.setContentsMargins(10, 8, 10, 8)
                card_layout.setSpacing(4)
                line = QHBoxLayout()
                title_lab = QLabel(row["title"])
                title_lab.setWordWrap(True)
                title_lab.setStyleSheet(
                    f"color: {t['ink']}; font-size: 12px; font-weight: 700; border: none;"
                )
                off_lab = QLabel(row["off"])
                on_lab = QLabel(row["on"])
                for lab in (off_lab, on_lab):
                    lab.setAlignment(Qt.AlignCenter)
                    lab.setStyleSheet(
                        f"color: {t['ink']}; font-size: 12px; font-weight: 600; border: none;"
                    )
                line.addWidget(title_lab, 4)
                line.addWidget(off_lab, 1)
                line.addWidget(on_lab, 1)
                card_layout.addLayout(line)
                if row.get("note"):
                    note = QLabel(f"Controller endpoints: {row['note']}")
                    note.setStyleSheet(
                        f"color: {t['muted']}; font-size: 11px; border: none;"
                    )
                    card_layout.addWidget(note)
                body.addWidget(card)
        body.addStretch(1)
        scroll.setWidget(host)
        root.addWidget(scroll, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        buttons.button(QDialogButtonBox.Close).clicked.connect(self.accept)
        root.addWidget(buttons)


class FootswitchBar(QWidget):
    """Two-row FS grid with Off/On comparison; click opens full detail."""

    ORDER = ["FS1", "FS2", "FS3", "FS4", "FS5", "FS6", "FS7", "FS8", "EXP Toe"]
    POSITIONS = {
        "FS1": (0, 0),
        "FS2": (0, 1),
        "FS3": (0, 2),
        "FS4": (0, 3),
        "FS5": (1, 0),
        "FS6": (1, 1),
        "FS7": (1, 2),
        "FS8": (1, 3),
        "EXP Toe": (0, 4),
    }
    SUMMARY_LIMIT = 2

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._theme = dict(PALETTES["light"])
        self._chain: list[dict[str, Any]] = []
        self._entries: dict[str, dict[str, Any]] = {}
        self._title = QLabel("Footswitches")
        self._subtitle = QLabel("OFF / ON comparison")
        self._grid = QGridLayout()
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(6)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        head.addWidget(self._title)
        head.addWidget(self._subtitle)
        head.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        outer.addLayout(head)
        outer.addLayout(self._grid, 1)
        self._cells: dict[str, _FootswitchCell] = {}
        self._build_empty_grid()

    def apply_theme(self, theme: dict[str, str]) -> None:
        self._theme = theme
        self._title.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {theme['muted']};"
        )
        self._subtitle.setStyleSheet(
            f"font-size: 11px; color: {theme['muted']};"
        )

    def _build_empty_grid(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._cells.clear()
        for fs_id, (row, col) in self.POSITIONS.items():
            cell = _FootswitchCell(fs_id)
            cell.clicked.connect(self._on_cell_clicked)
            if fs_id == "EXP Toe":
                self._grid.addWidget(cell, 0, 4, 2, 1)
            else:
                self._grid.addWidget(cell, row, col)
            self._cells[fs_id] = cell
        for col in range(5):
            self._grid.setColumnStretch(col, 1)
        self._grid.setRowStretch(0, 1)
        self._grid.setRowStretch(1, 1)

    def _on_cell_clicked(self, fs_id: str) -> None:
        entry = self._entries.get(fs_id) or {"id": fs_id, "label": fs_id}
        rows = footswitch_comparison_rows(entry)
        dialog = FootswitchDetailDialog(entry, rows, self._theme, parent=self)
        dialog.exec()

    def set_footswitches(
        self,
        rows: list[dict[str, Any]],
        *,
        chain: list[dict[str, Any]] | None = None,
    ) -> None:
        if chain is not None:
            self._chain = chain
        if not self._cells:
            self._build_empty_grid()
        t = self._theme
        mapping = {str(r.get("id")): r for r in rows}
        self._entries = mapping

        for fs_id, cell in self._cells.items():
            entry = mapping.get(fs_id, {"id": fs_id, "label": fs_id})
            label = str(entry.get("label") or fs_id)
            compares = footswitch_comparison_rows(entry)
            accent = footswitch_accent(entry, self._chain, t)
            assigned = bool(compares)

            head = fs_id if label == fs_id else f"{fs_id} · {label}"
            if not compares:
                lines: list[str] = []
                more = ""
            else:
                shown = compares[: self.SUMMARY_LIMIT]
                lines = [_format_compare_line(row) for row in shown]
                extra = len(compares) - len(shown)
                more = f"+{extra} more · Details" if extra > 0 else ""

            bg = t["row"] if assigned else t["ground"]
            ink = t["ink"] if assigned else t["muted"]
            border = accent if assigned else t["line"]
            cell.set_summary(
                head=head,
                lines=lines,
                more=more,
                ink=ink,
                muted=t["muted"],
                bg=bg,
                border=border,
                empty=not assigned,
            )

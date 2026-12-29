"""Warm-minimal Monitor — dense read-only dashboard for the active preset."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from podgoai.ui_theme import resolve_theme

from .client import DEFAULT_URL, fetch_state, preflight_url
from .widgets import (
    ChainStrip,
    FootswitchBar,
    InspectorPanel,
    SnapshotStrip,
    block_product_name,
    resolve_block_category,
)


def _chain_max_params(chain: list[dict[str, Any]]) -> int:
    counts = [
        len(block.get("params") or {})
        for block in chain
        if not block.get("empty")
    ]
    return max(counts) if counts else 1


class MonitorWindow(QMainWindow):
    def __init__(self, url: str = DEFAULT_URL, theme_choice: str = "system") -> None:
        super().__init__()
        self.setObjectName("monitor")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setWindowTitle("PodgoAI Monitor")
        self.resize(1040, 520)
        self.setMinimumSize(720, 400)
        self._url = url
        self._theme_choice = theme_choice
        self._selected: int | None = None
        self._agent_slot: int | None = None
        self._follow_agent = True
        self._last_state: dict[str, Any] | None = None
        self._animated_change_revisions: set[int] = set()
        self._baseline_done = False
        self._preset_key: tuple[Any, ...] | None = None

        self._conn = QLabel("…")
        self._slot = QLabel("")
        self._preset_name = QLabel("")
        self._snapshot_name = QLabel("")
        self._badges = QLabel("")
        self._follow = QCheckBox("Follow Agent")
        self._follow.setChecked(True)
        self._follow.toggled.connect(self._on_follow_toggled)
        self._setup = QPushButton("Setup check")
        self._setup.setFlat(True)
        self._setup.setCursor(Qt.PointingHandCursor)
        self._setup.clicked.connect(self.open_setup_check)
        self._setup_dialog = None

        # Compatibility aliases used by offline tests.
        self._status = self._badges
        self._preset = self._preset_name

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(0)
        top_line = QHBoxLayout()
        top_line.setContentsMargins(0, 0, 0, 0)
        top_line.setSpacing(8)
        top_line.addWidget(self._slot)
        top_line.addWidget(self._preset_name)
        top_line.addWidget(self._snapshot_name)
        top_line.addStretch(1)
        title_col.addLayout(top_line)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        header.addWidget(self._conn)
        header.addLayout(title_col, 1)
        header.addWidget(self._badges)
        header.addWidget(self._setup)
        header.addWidget(self._follow)

        self.snapshots = SnapshotStrip()
        self.chain = ChainStrip()
        self.chain.block_selected.connect(self._on_select)
        self.inspector = InspectorPanel()
        self.footswitches = FootswitchBar()

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        body.addWidget(self.inspector, 3)
        body.addWidget(self.footswitches, 7)

        root = QWidget()
        root.setObjectName("monitorRoot")
        self._root_layout = QVBoxLayout(root)
        self._root_layout.setContentsMargins(10, 8, 10, 8)
        self._root_layout.setSpacing(6)
        self._root_layout.addLayout(header)
        self._root_layout.addWidget(self.snapshots)
        self._root_layout.addWidget(self.chain)
        self._root_layout.addLayout(body, 1)
        self.setCentralWidget(root)

        self.apply_theme()

        self._timer = QTimer(self)
        self._timer.setInterval(350)
        self._timer.timeout.connect(self.poll)
        self._timer.start()
        self.poll()

    def apply_theme(self) -> None:
        theme = resolve_theme(self._theme_choice)
        self.theme = theme
        self.setStyleSheet(
            f"""
            QWidget#monitorRoot {{
                background: {theme['ground']};
                color: {theme['ink']};
                font-family: 'Segoe UI', 'Malgun Gothic';
                font-size: 12px;
            }}
            QCheckBox {{ color: {theme['muted']}; spacing: 4px; font-size: 11px; }}
            QCheckBox::indicator {{ width: 12px; height: 12px; }}
            """
        )
        self._conn.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {theme['badge_ok']};"
        )
        self._slot.setStyleSheet(
            f"font-size: 12px; color: {theme['muted']};"
        )
        self._preset_name.setStyleSheet(
            f"font-size: 22px; font-weight: 700; color: {theme['ink']};"
        )
        self._snapshot_name.setStyleSheet(
            f"font-size: 13px; font-weight: 600; color: {theme['record']};"
        )
        self._badges.setStyleSheet(
            f"font-size: 11px; font-weight: 600; color: {theme['muted']};"
        )
        self._style_setup_button(connected=self._conn.text() != "○ Disconnected")
        self.snapshots.apply_theme(theme)
        self.chain.apply_theme(theme)
        self.inspector.apply_theme(theme)
        self.footswitches.apply_theme(theme)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._clamp_inspector_to_window()

    def _clamp_inspector_to_window(self) -> None:
        """If natural capacity height exceeds the window, only the list scrolls."""
        # Reserve room for header / snapshots / chain / margins (~200px floor).
        available = max(120, self.height() - 220)
        self.inspector.set_max_content_height(available)

    def _set_follow(self, enabled: bool) -> None:
        self._follow_agent = bool(enabled)
        self._follow.blockSignals(True)
        self._follow.setChecked(self._follow_agent)
        self._follow.blockSignals(False)

    def _on_follow_toggled(self, checked: bool) -> None:
        self._follow_agent = bool(checked)
        if self._follow_agent and self._agent_slot is not None:
            self._selected = self._agent_slot
        if self._last_state is not None:
            self._apply(self._last_state)

    def _on_select(self, slot: int) -> None:
        self._selected = slot
        if slot != self._agent_slot:
            self._set_follow(False)
        if self._last_state is not None:
            self._apply(self._last_state)
        else:
            self.poll()

    def poll(self) -> None:
        state = fetch_state(self._url)
        if state.get("ok") is False:
            self._fetch_misses = getattr(self, "_fetch_misses", 0) + 1
            last = self._last_state
            if last and last.get("ok") is not False and self._fetch_misses < 8:
                return
            if last and last.get("ok") is not False:
                self._show_connection(False)
                return
        else:
            self._fetch_misses = 0
        self._apply(state)

    def open_setup_check(self) -> None:
        from .setup_check import SetupCheckDialog
        if self._setup_dialog is None:
            theme = getattr(self, "theme", resolve_theme(self._theme_choice))
            self._setup_dialog = SetupCheckDialog(preflight_url(self._url), theme, self)
            self._setup_dialog.finished.connect(self._setup_closed)
        self._setup_dialog.show()
        self._setup_dialog.raise_()
        self._setup_dialog.activateWindow()

    def _setup_closed(self, _result: int) -> None:
        self._setup_dialog.deleteLater()
        self._setup_dialog = None

    def _style_setup_button(self, connected: bool) -> None:
        theme = getattr(self, "theme", resolve_theme(self._theme_choice))
        color = theme["muted"] if connected else theme["badge_warn"]
        self._setup.setStyleSheet(
            f"QPushButton {{ color: {color}; font-size: 11px; font-weight: 600;"
            " border: none; padding: 0 4px; }"
        )

    def _show_connection(self, connected: bool) -> None:
        text = "● Connected" if connected else "○ Disconnected"
        if self._conn.text() == text:
            return
        theme = getattr(self, "theme", resolve_theme(self._theme_choice))
        self._conn.setText(text)
        self._conn.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: "
            f"{theme['badge_ok'] if connected else theme['badge_warn']};"
        )
        self._style_setup_button(connected)

    def _apply(self, state: dict[str, Any]) -> None:
        self._last_state = state
        focus = state.get("focus") or {}
        editing = focus.get("editing_slot")
        if isinstance(editing, int):
            self._agent_slot = editing
        # Keep last agent slot when focus is briefly cleared.

        if self._follow_agent and self._agent_slot is not None:
            self._selected = self._agent_slot
        elif self._selected is None and self._agent_slot is not None:
            self._selected = self._agent_slot

        inspector_slot = self._selected
        if inspector_slot is None and self._agent_slot is not None:
            inspector_slot = self._agent_slot

        changes = list(state.get("changes") or [])
        if not changes and state.get("activity"):
            changes = list(state.get("activity") or [])

        new_events: list[dict[str, Any]] = []
        if self._baseline_done:
            for entry in changes:
                rev = entry.get("revision")
                if isinstance(rev, int) and rev not in self._animated_change_revisions:
                    new_events.append(entry)
                    self._animated_change_revisions.add(rev)
        else:
            for entry in changes:
                rev = entry.get("revision")
                if isinstance(rev, int):
                    self._animated_change_revisions.add(rev)
            self._baseline_done = True

        preset = state.get("preset") or {}
        device = state.get("device") or {}
        persistence = state.get("persistence") or {}
        theme = getattr(self, "theme", resolve_theme(self._theme_choice))
        connected = bool(device.get("connected")) and state.get("ok") is not False

        self._slot.setText(str(preset.get("slot_label") or ""))
        self._preset_name.setText(str(preset.get("name") or "Untitled"))

        current_snap = preset.get("snapshot")
        if not isinstance(current_snap, int):
            current_snap = state.get("snapshot") if isinstance(state.get("snapshot"), int) else None

        snap_name = ""
        for snap in state.get("snapshots") or []:
            if snap.get("index") == current_snap:
                snap_name = str(snap.get("name") or "")
                break
        if snap_name:
            self._snapshot_name.setText(snap_name)
        elif isinstance(current_snap, int):
            self._snapshot_name.setText(f"Snapshot {current_snap + 1}")
        else:
            self._snapshot_name.setText("")

        self._show_connection(connected)

        badges = []
        freshness = persistence.get("freshness") or "unknown"
        if freshness == "stale":
            badges.append("STALE")
        elif freshness == "cached":
            badges.append("CACHED")
        elif freshness == "device_applied" or persistence.get("device_applied"):
            badges.append("APPLIED")
        if persistence.get("stash_dirty"):
            badges.append("DIRTY")
        if persistence.get("storage_verified"):
            badges.append("SAVED")
        if state.get("job_busy"):
            badges.append("JOB")
        badge_text = "  ·  ".join(badges)
        if self._badges.text() != badge_text:
            self._badges.setText(badge_text)
        if not self._badges.styleSheet():
            self._badges.setStyleSheet(
                f"font-size: 11px; font-weight: 600; color: {theme['muted']};"
            )

        self.snapshots.set_snapshots(list(state.get("snapshots") or []), current_snap)

        recent_slots = {
            int(e["slot"]) for e in new_events if isinstance(e.get("slot"), int)
        }
        if self._agent_slot is not None:
            recent_slots.add(self._agent_slot)

        chain = list(state.get("chain") or [])
        preset_key = (preset.get("slot_label"), preset.get("name"), preset.get("position"))
        if preset_key != self._preset_key:
            self._preset_key = preset_key
            self.inspector.set_capacity(_chain_max_params(chain))
            self._clamp_inspector_to_window()

        self.chain.set_chain(
            chain,
            selected=self._selected,
            editing=self._agent_slot,
            recent_slots=recent_slots,
            dirty=bool(persistence.get("stash_dirty")),
        )

        params: list[dict[str, Any]] = []
        title = "Inspector"
        category = None
        for block in chain:
            if block.get("slot") == inspector_slot and not block.get("empty"):
                cat = resolve_block_category(block) or ""
                title = (
                    f"{block_product_name(block)}   /   {cat.upper()}"
                    if cat
                    else block_product_name(block)
                )
                if self._agent_slot == inspector_slot:
                    title += "   ·   AGENT"
                category = resolve_block_category(block)
                params = [
                    {"name": k, "value": v}
                    for k, v in (block.get("params") or {}).items()
                ]
                break

        self.inspector.set_follow_label(
            "Follow Agent" if self._follow_agent else "Pinned"
        )
        animations = {
            str(e["param"]): e
            for e in new_events
            if e.get("slot") == inspector_slot and e.get("param") is not None
        }
        self.inspector.set_params(
            title, params, animations=animations, category=category
        )
        self.footswitches.set_footswitches(
            list(state.get("footswitches") or []),
            chain=chain,
        )

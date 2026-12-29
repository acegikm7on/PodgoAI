"""Monitor HTTP client stubs (no server required)."""

from __future__ import annotations

from podgoai.monitor.client import fetch_state


def test_fetch_state_disconnected_stub(monkeypatch):
    def boom(*_a, **_k):
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    state = fetch_state("http://127.0.0.1:9/monitor/state")
    assert state["ok"] is False
    assert state["persistence"]["freshness"] == "stale"
    assert state["device"]["connected"] is False


def test_monitor_window_imports_offscreen(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication.instance() or QApplication(sys.argv[:1])
    from podgoai.monitor.window import MonitorWindow

    win = MonitorWindow(url="http://127.0.0.1:9/monitor/state")
    win.poll()
    assert "DISCONNECTED" in win._conn.text().upper()
    win.close()


def test_window_keeps_connected_label_when_one_poll_fails(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication.instance() or QApplication(sys.argv[:1])
    from podgoai.monitor.window import MonitorWindow

    win = MonitorWindow(url="http://127.0.0.1:9/monitor/state")
    win._apply({
        "ok": True,
        "device": {"connected": True, "identity": "POD Go"},
        "preset": {"slot_label": "01A", "name": "Demo", "snapshot": 0},
        "chain": [],
        "persistence": {"freshness": "device_applied"},
        "focus": {},
    })
    assert "CONNECTED" in win._conn.text().upper()
    win.poll()
    assert "CONNECTED" in win._conn.text().upper()
    assert win._preset_name.text() == "Demo"
    win.close()
    assert app is not None
    # Keep app alive for other Qt tests in-process; do not quit.
    assert app is not None


def test_window_baseline_skips_existing_events(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication.instance() or QApplication(sys.argv[:1])
    from podgoai.monitor.window import MonitorWindow

    win = MonitorWindow(url="http://127.0.0.1:9/monitor/state")
    base = {
        "ok": True,
        "revision": 1,
        "device": {"connected": True, "identity": "POD Go"},
        "preset": {"slot_label": "01A", "name": "Demo", "snapshot": 1},
        "chain": [
            {
                "slot": 5,
                "empty": False,
                "enabled": True,
                "display_name": "Delay",
                "params": {"Mix": 0.32, "Feedback": 0.2, "Time": 0.3},
            }
        ],
        "focus": {"editing_slot": 5, "editing_params": ["Mix"]},
        "changes": [
            {
                "revision": 7,
                "slot": 5,
                "param": "Mix",
                "from": 0.4,
                "to": 0.32,
                "timestamp": 1.0,
                "source": "mcp",
            }
        ],
        "persistence": {
            "stash_dirty": False,
            "device_applied": True,
            "storage_verified": False,
            "freshness": "device_applied",
        },
        "agent_action": None,
        "job_busy": False,
    }
    win._apply(base)
    assert win._baseline_done is True
    assert 7 in win._animated_change_revisions
    assert win._follow_agent is True
    assert win._selected == 5

    # Same revision again — must not be treated as new.
    before = set(win._animated_change_revisions)
    win._apply(base)
    assert win._animated_change_revisions == before

    # Chain cards are reused across polls with the same slots.
    card_id = id(win.chain._cards[5])
    win._apply(base)
    assert id(win.chain._cards[5]) == card_id

    # Clicking a different block pins selection and stops follow.
    win._on_select(2)
    assert win._follow_agent is False
    assert win._selected == 2
    assert win._agent_slot == 5

    # Follow OFF: agent moves, selection stays pinned.
    moved = dict(base)
    moved["focus"] = {"editing_slot": 5, "editing_params": ["Mix"]}
    moved["chain"] = [
        {
            "slot": 2,
            "empty": False,
            "enabled": True,
            "display_name": "EQ",
            "params": {"Gain": 0.5, "Freq": 0.4},
        },
        {
            "slot": 5,
            "empty": False,
            "enabled": True,
            "display_name": "Delay",
            "params": {"Mix": 0.32, "Feedback": 0.2, "Time": 0.3},
        },
    ]
    win._apply(moved)
    assert win._follow_agent is False
    assert win._selected == 2
    assert win.inspector._capacity == 3

    # Clicking the agent block does not disable follow.
    win._set_follow(True)
    win._selected = 5
    win._on_select(5)
    assert win._follow_agent is True
    assert win._selected == 5

    # Fresh revision becomes animatable once.
    nxt = dict(moved)
    nxt["revision"] = 2
    nxt["changes"] = [
        {
            "revision": 8,
            "slot": 5,
            "param": "Mix",
            "from": 0.32,
            "to": 0.24,
            "timestamp": 2.0,
            "source": "mcp",
        },
        base["changes"][0],
    ]
    nxt["chain"] = [
        {
            "slot": 2,
            "empty": False,
            "enabled": True,
            "display_name": "EQ",
            "params": {"Gain": 0.5, "Freq": 0.4},
        },
        {
            "slot": 5,
            "empty": False,
            "enabled": True,
            "display_name": "Delay",
            "params": {"Mix": 0.24, "Feedback": 0.2, "Time": 0.3},
        },
    ]
    win._follow.setChecked(True)
    win._apply(nxt)
    assert 8 in win._animated_change_revisions
    assert win._selected == 5
    win.close()
    assert app is not None


def test_bar_fraction_skips_out_of_range():
    from podgoai.monitor.widgets import _bar_fraction

    assert _bar_fraction(0.25, {}) == 0.25
    assert _bar_fraction(375.0, {}) is None
    assert abs(_bar_fraction(375.0, {"min": 0, "max": 1000}) - 0.375) < 1e-6


def test_category_accent_keeps_hue():
    from PySide6.QtGui import QColor
    from podgoai.ui_theme import CATEGORY_COLORS, category_accent, resolve_theme

    light = resolve_theme("light")
    dark = resolve_theme("dark")
    raw = QColor(CATEGORY_COLORS["Delay"])
    themed = QColor(category_accent("Delay", light))
    assert abs(raw.hueF() - themed.hueF()) < 0.02 or raw.hue() < 0
    # Theme remaps S/V; accent must differ from neon official for light cream UI.
    assert themed.name().lower() != CATEGORY_COLORS["Delay"].lower()
    assert category_accent("Delay", dark) != category_accent("Amp", dark)


def test_footswitch_auto_uses_single_category():
    from podgoai.ui_theme import footswitch_accent, resolve_theme

    theme = resolve_theme("light")
    chain = [
        {"slot": 2, "empty": False, "category": "EQ"},
        {"slot": 8, "empty": False, "category": "Delay"},
    ]
    auto_eq = {"color": 0, "bypass_slots": [2], "controls": []}
    mixed = {"color": 0, "bypass_slots": [2, 8], "controls": []}
    custom = {"color": 2, "bypass_slots": [2], "controls": []}
    assert footswitch_accent(auto_eq, chain, theme) != theme["muted"]
    assert footswitch_accent(mixed, chain, theme) == theme["muted"]
    assert footswitch_accent(custom, chain, theme) != theme["muted"]


def test_footswitch_comparison_rows_keep_param_endpoints_separate():
    from podgoai.monitor.widgets import footswitch_comparison_rows

    rows = footswitch_comparison_rows(
        {
            "assignments": [
                {
                    "slot": 3,
                    "kind": "bypass",
                    "name": "Tube Drive",
                    "off": False,
                    "on": True,
                    "mapping": "led_equals_enabled",
                },
                {
                    "slot": 8,
                    "kind": "parameter",
                    "name": "Vintage Digital",
                    "param": "Mix",
                    "min": 0.1,
                    "max": 0.45,
                    "mapping": "controller_endpoints",
                },
            ]
        }
    )
    assert rows[0]["off"] == "Off" and rows[0]["on"] == "On"
    assert rows[1]["off"] == "—" and rows[1]["on"] == "—"
    assert "0.1 ↔ 0.45" in rows[1]["note"]

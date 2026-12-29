"""Session dirty flags, route guards, and export path limits."""

from types import SimpleNamespace

import pytest

from podgoai.tone.common import ControlError
from podgoai.tone.stash import SessionStash


def _register_tools(monkeypatch, tmp_path, pedal):
    from podgoai import mcp
    import mcp.server.mcpserver as sdk
    from podgoai.record.experiment_service import ExperimentService
    from podgoai.record import optimize

    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setenv("PODGOAI_EXPORTS", str(tmp_path / "exports"))
    registered = {}

    class Server:
        def __init__(self, *a, **k):
            pass

        def tool(self):
            def register(f):
                registered[f.__name__] = f
                return f
            return register

        def run(self, **k):
            pass

    monkeypatch.setattr(sdk, "MCPServer", Server)
    for name in ("configure_logging", "ensure_startup_shortcut", "ensure_monitor_process", "start_idle_watch"):
        monkeypatch.setattr(mcp, name, lambda: None)
    monkeypatch.setattr(mcp, "_run_mcp_with_monitor", lambda server: None)
    monkeypatch.setattr(mcp, "claim_server_slot", lambda: True)
    monkeypatch.setattr(ExperimentService, "recover", lambda self: None)
    monkeypatch.setattr(optimize, "mark_interrupted_jobs", lambda: None)
    monkeypatch.setattr(mcp, "_stash", SessionStash())
    monkeypatch.setattr(mcp, "_optimize_running", False)
    monkeypatch.setattr(mcp, "_session", lambda: pedal)
    mcp.main()
    return registered, mcp


def _pedal(**methods):
    state = SimpleNamespace(setlist=1, slot=0, name="Test")
    device = SimpleNamespace(last_write_outcome=None, active_state=lambda: state, info=None)
    values = {
        "device": device,
        "connected": True,
        "recall": lambda *args: {"ok": True},
        "copy_preset_settings": lambda *a, **k: {"ok": True, "saved": False},
        "reorder_presets": lambda *a: {"ok": True},
        "set_model": lambda *a: {"ok": True},
        "set_tempo": lambda bpm: {"ok": True, "bpm": bpm},
        "rename_snapshot": lambda *a: {"ok": True},
        "export_pgp": lambda path, *a: {"ok": True, "path": path},
        "active_preset": lambda: SimpleNamespace(body={}),
    }
    values.update(methods)
    pedal = SimpleNamespace(**values)
    pedal.device.active_preset = pedal.active_preset
    return pedal


def test_failed_model_edit_does_not_mark_the_session_dirty(tmp_path, monkeypatch):
    def set_model(slot, model):
        raise ControlError(f"unknown model {model!r}")

    tools, mcp = _register_tools(monkeypatch, tmp_path, _pedal(set_model=set_model))
    result = tools["podgo_set_model"](0, "NotARealModel")
    assert result["ok"] is False
    assert mcp._stash.dirty is False
    assert mcp._stash.untracked_dirty is False
    assert tools["podgo_recall"]("user", "02A")["ok"] is True


def test_successful_tempo_edit_blocks_recall(tmp_path, monkeypatch):
    tools, mcp = _register_tools(monkeypatch, tmp_path, _pedal())
    assert tools["podgo_set_tempo"](120)["ok"] is True
    assert mcp._stash.dirty is True
    assert mcp._stash.untracked_dirty is True
    refused = tools["podgo_recall"]("user", "02A")
    assert refused["ok"] is False
    assert "unsaved" in refused["error"]


def test_failed_edit_after_a_write_keeps_the_session_dirty(tmp_path, monkeypatch):
    from podgoai.pedal.write_watch import mark_write_sent

    def set_model(slot, model):
        mark_write_sent()
        raise ControlError("model readback is Other, requested Drive")

    tools, mcp = _register_tools(monkeypatch, tmp_path, _pedal(set_model=set_model))
    result = tools["podgo_set_model"](0, "Drive")
    assert result["ok"] is False
    assert mcp._stash.dirty is True
    assert tools["podgo_recall"]("user", "02A")["ok"] is False


def test_unsaved_preset_settings_copy_blocks_recall(tmp_path, monkeypatch):
    tools, mcp = _register_tools(monkeypatch, tmp_path, _pedal())
    result = tools["podgo_copy_preset_settings"]("user", "01B")
    assert result["ok"] is True
    assert result["session_unsaved"] is True
    assert mcp._stash.dirty is True
    assert tools["podgo_recall"]("user", "02A")["ok"] is False


def test_verified_copy_save_allows_recall(tmp_path, monkeypatch):
    from podgoai.pedal.write_watch import mark_write_sent

    def copy_preset_settings(*a, **k):
        assert k["save"] is True
        mark_write_sent()
        return {"ok": True, "saved": True}

    tools, mcp = _register_tools(monkeypatch, tmp_path, _pedal(copy_preset_settings=copy_preset_settings))
    result = tools["podgo_copy_preset_settings"]("user", "01B", save=True)
    assert result["ok"] is True
    assert result["session_unsaved"] is False
    assert mcp._stash.dirty is False
    assert tools["podgo_recall"]("user", "02A")["ok"] is True


def test_copy_failure_after_a_write_blocks_recall(tmp_path, monkeypatch):
    from podgoai.pedal.write_watch import mark_write_sent

    def copy_preset_settings(*a, **k):
        mark_write_sent()
        raise ControlError("snapshot bypass changed the chain; do not save")

    tools, mcp = _register_tools(monkeypatch, tmp_path, _pedal(copy_preset_settings=copy_preset_settings))
    result = tools["podgo_copy_preset_settings"]("user", "01B")
    assert result["ok"] is False
    assert mcp._stash.dirty is True
    assert tools["podgo_recall"]("user", "02A")["ok"] is False


def test_device_switch_and_preset_move_refuse_unsaved_edits(tmp_path, monkeypatch):
    tools, mcp = _register_tools(monkeypatch, tmp_path, _pedal())
    mcp._stash.mark_untracked_edit()
    switched = tools["podgo_use_device"](1, 2)
    moved = tools["podgo_move_preset"]("01A", "02A")
    assert switched["ok"] is False
    assert moved["ok"] is False
    assert "unsaved" in switched["error"]
    assert "unsaved" in moved["error"]


def test_export_stays_inside_the_export_folder(tmp_path, monkeypatch):
    written = []

    def export_pgp(path, *a):
        written.append(path)
        return {"ok": True, "path": path}

    tools, mcp = _register_tools(monkeypatch, tmp_path, _pedal(export_pgp=export_pgp))
    outside = tmp_path / "outside.pgp"
    refused = tools["podgo_export_pgp"](str(outside))
    assert refused["ok"] is False
    assert written == []
    allowed = tools["podgo_export_pgp"]("copy.pgp")
    assert allowed["ok"] is True
    assert written and written[0].endswith("copy.pgp")
    assert str(tmp_path / "exports") in written[0]


def test_optimize_keeps_the_requested_strategy_when_target_is_omitted(tmp_path, monkeypatch):
    from podgoai.record.experiment_service import ExperimentService

    starts = []
    tools, mcp = _register_tools(monkeypatch, tmp_path, _pedal())
    monkeypatch.setattr(
        ExperimentService,
        "start",
        lambda self, definition, job_id=None: starts.append(definition) or {"ok": True, "state": "queued"},
    )
    tools["podgo_optimize"]("take", work_slot="02B", fixed_gain=0.2, external_token="fixed", strategy="jacobian")
    assert starts[-1]["strategy"] == "jacobian"
    assert starts[-1]["target"]["level_metric"] == "attack_common_sustain"
    tools["podgo_optimize"]("take", work_slot="02B", fixed_gain=0.2, external_token="fixed")
    assert starts[-1]["strategy"] == "grid_01"


def test_monitor_routes_reject_a_foreign_host_and_origin(monkeypatch):
    from mcp.server.mcpserver import MCPServer
    from starlette.testclient import TestClient
    from podgoai import mcp

    from podgoai import preflight
    monkeypatch.setattr(preflight, "run", lambda *_: {"ok": True})
    monkeypatch.setattr(mcp.monitor_state, "should_soft_refresh", lambda: False)
    app = mcp.build_http_app(MCPServer("podgo-test", instructions="test"))
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        for path in ("/mcp", "/monitor/state", "/monitor/preflight"):
            foreign_host = client.get(path, headers={"host": "evil.example"})
            foreign_origin = client.get(
                path, headers={"host": "127.0.0.1:8765", "origin": "https://evil.example"}
            )
            local = client.get(path, headers={"host": "127.0.0.1:8765"})
            assert foreign_host.status_code == 421
            assert foreign_origin.status_code == 403
            if path != "/mcp":
                assert local.status_code == 200

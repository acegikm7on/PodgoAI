"""Offline regressions for nonblocking USB and verified control transitions."""
import copy
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from podgoai.pedal import device, reconnect_prompt
from podgoai.pedal.usb_transport import TransportError
from podgoai.preset import editor, l6helix
from podgoai.tone.stash import SessionStash, restore_session


def preset_editor():
    path = Path(__file__).parent / "fixtures/spec02_knob.bin"
    return editor.PresetEditor(l6helix.parse_blob(l6helix.extract_blob(path.read_bytes())))


def test_notice_cannot_hold_the_command_lock(monkeypatch):
    import podgoai.mcp as mcp
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("PODGOAI_NO_USB_POPUP", raising=False)
    monkeypatch.setattr(reconnect_prompt, "_last_prompt", 0.)
    monkeypatch.setattr(reconnect_prompt, "_prompt_active", False)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    def notice(message, title="POD Go", **kwargs):
        started.set()
        try:
            assert release.wait(2)
        finally:
            finished.set()
        return True
    monkeypatch.setattr("podgoai.win_notice.show_notice", notice)
    monkeypatch.setattr(mcp, "_optimize_running", False)
    monkeypatch.setattr(mcp, "_session", lambda: SimpleNamespace())
    def action(p):
        assert reconnect_prompt.offer_replug(TransportError("Access denied"))
        return {"ok": False}
    try:
        assert mcp._call(action) == {"ok": False}
        assert started.wait(1)
        assert not finished.is_set()
        assert mcp._call(lambda p: {"ok": True}) == {"ok": True}
        assert reconnect_prompt.offer_replug(TransportError("Access denied")) is False
    finally:
        release.set()
        assert finished.wait(1)


def test_saved_history_is_retained_but_later_edit_is_dirty():
    stash = SessionStash()
    stash.bind_preset(1, 0)
    stash.remember("knob", {"value": .2})
    assert stash.dirty
    stash.mark_saved()
    assert not stash.dirty and stash.entries() == [{"value": .2}]
    stash.remember("knob", {"value": .3})
    assert stash.dirty and stash.entries() == [{"value": .2}]


def test_untracked_changes_cannot_be_claimed_restored():
    stash = SessionStash()
    stash.mark_untracked_edit()
    with pytest.raises(Exception, match="structural edits"):
        restore_session(stash, SimpleNamespace())
    assert stash.dirty
    stash.mark_saved()
    assert not stash.dirty and not stash.untracked_dirty


@pytest.fixture
def endpoints(tmp_path, monkeypatch):
    from podgoai import mcp
    import mcp.server.mcpserver as sdk
    from podgoai.record.experiment_service import ExperimentService
    from podgoai.record import optimize
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    registered = {}
    class Server:
        def __init__(self, *a, **k): pass
        def tool(self):
            def register(f): registered[f.__name__] = f; return f
            return register
        def run(self, **k): pass
    monkeypatch.setattr(sdk, "MCPServer", Server)
    for name in ("configure_logging", "ensure_startup_shortcut", "ensure_monitor_process", "start_idle_watch"):
        monkeypatch.setattr(mcp, name, lambda: None)
    monkeypatch.setattr(mcp, "_run_mcp_with_monitor", lambda server: None)
    monkeypatch.setattr(mcp, "claim_server_slot", lambda: True)
    monkeypatch.setattr(ExperimentService, "recover", lambda self: None)
    monkeypatch.setattr(optimize, "mark_interrupted_jobs", lambda: None)
    monkeypatch.setattr(mcp, "_stash", SessionStash())
    monkeypatch.setattr(mcp, "_optimize_running", False)
    state = SimpleNamespace(setlist=1, slot=0, name="Test")
    pedal = SimpleNamespace(device=SimpleNamespace(active_state=lambda: state),
        save_preset=lambda *args, **kw: {"ok": True, "saved": True,
                                         "storage_verified": kw.get("verify_storage", False)},
        recall=lambda *args: {"ok": True},
        rename_snapshot=lambda *args: {"ok": True})
    monkeypatch.setattr(mcp, "_session", lambda: pedal)
    monkeypatch.setattr(mcp, "_target_slot", lambda *args: (state, 1, 0))
    mcp.main()
    return registered, pedal, mcp._stash


def test_mcp_saved_slot_can_be_recalled_and_new_structure_blocks(endpoints):
    tools, pedal, stash = endpoints
    stash.bind_preset(1, 0)
    stash.remember("knob", {"value": .2})
    assert not tools["podgo_recall"]("user", "02A")["ok"]
    result = tools["podgo_save_preset"]()
    assert not result["session_unsaved"] and result["storage_verified"]
    assert stash.entries() and not stash.dirty
    tools["podgo_rename_snapshot"](0, "New")
    assert stash.dirty
    assert not tools["podgo_recall"]("user", "02A")["ok"]
    tools["podgo_save_preset"]()
    assert tools["podgo_recall"]("user", "02A")["ok"]
    assert not stash.entries()


def test_failed_save_or_recall_keeps_protection(endpoints):
    tools, pedal, stash = endpoints
    stash.remember("knob", {"value": .2})
    pedal.save_preset = lambda *args, **kw: {"ok": False, "save_acknowledged": True}
    assert not tools["podgo_save_preset"]()["ok"]
    assert stash.dirty and stash.entries()
    stash.mark_saved()
    pedal.recall = lambda *args: {"ok": False}
    assert not tools["podgo_recall"]("user", "02A")["ok"]
    assert stash.entries()


@pytest.mark.parametrize("stage", [88, 22])
@pytest.mark.parametrize("actual", [1, 2, None])
def test_uncertain_snapshot_is_read_before_any_retry(stage, actual):
    commands = []
    def send(body):
        from test_snapshot_native_writes import _ack
        commands.append(body[100])
        if body[100] == stage:
            raise TransportError("outcome uncertain")
        return _ack()
    pedal = device.PodGo.__new__(device.PodGo)
    pedal._require_write_session = lambda: SimpleNamespace(send_write=send)
    def read():
        if actual is None: raise TransportError("disconnected")
        return SimpleNamespace(current_snapshot=actual)
    pedal.active_preset = read
    if actual == 1:
        assert pedal.set_snapshot(1)
        assert pedal.last_write_outcome["readback_verified"]
        assert not pedal.last_write_outcome["refresh_acknowledged"]
    else:
        with pytest.raises(TransportError): pedal.set_snapshot(1)
    assert commands == ([88] if stage == 88 else [88, 22])


@pytest.mark.parametrize("matches", [True, False])
def test_uncertain_chain_requires_full_body_match_and_no_retry(matches):
    ed = preset_editor()
    blob = ed.to_blob()
    pedal = device.PodGo.__new__(device.PodGo)
    pedal._require_safe_chain = lambda blob: None
    calls = []
    def send(body):
        calls.append(body[100]); raise TransportError("outcome uncertain")
    pedal._require_write_session = lambda: SimpleNamespace(send_write_chunked=send)
    actual = l6helix.parse_blob(blob)
    if not matches: actual.body[99] = "different"
    pedal.active_preset = lambda: actual
    if matches: assert pedal.write_chain_blob(blob)
    else:
        with pytest.raises(TransportError): pedal.write_chain_blob(blob)
    assert calls == [21]
    assert pedal.last_write_outcome["readback_verified"] is matches


def test_reverse_controller_addition_preserves_all_snapshot_values():
    ed = preset_editor()
    slot = next(i for i,b in enumerate(ed.preset.chain) if b and b.model_id == 366)
    ed.set_snapshot_param(slot, 4, True)
    for i in range(4):
        ed.recall_snapshot_locally(i)
        ed.set_param(slot, 4, .11 + i * .1)
    before = [ed.snapshot_param_pushes(i) for i in range(4)]
    ed.set_snapshot_param(slot, 0, True)
    assigned = [(p, ed._controller_index(d)) for s,p,d in ed._controllers_in_order()
                if s == slot and d[editor.CTLD_NUM] == 11]
    assert [n for p,n in sorted(assigned)] == sorted(n for p,n in assigned)
    for i in range(4):
        after = ed.snapshot_param_pushes(i)
        assert all(item in after for item in before[i])
    body = copy.deepcopy(ed.body)
    ed.normalize_controller_ordinals()
    assert ed.body == body
    l6helix.parse_blob(ed.to_blob())


def test_scalar_out_of_order_assignment_is_rejected_before_write():
    from podgoai.tone.chain import ChainOps
    ed = preset_editor()
    slot = next(i for i,b in enumerate(ed.preset.chain) if b and b.model_id == 366)
    ed.set_snapshot_param(slot, 4, True)
    ops = ChainOps()
    ops._editor_for_active = lambda: ed
    ops.device = SimpleNamespace(set_controller_assign=lambda *a: pytest.fail("unsafe write"))
    with pytest.raises(Exception, match="out-of-order"):
        ops.assign_controller(slot, ed._block_param_names(slot)[0], "Snapshots")


def test_duplicate_controller_rows_fail_without_mutation():
    ed = preset_editor()
    entries = [e for group in ed.body[4] for e in group or []]
    assert len(entries) >= 2
    entries[1][0] = entries[0][0]
    before = copy.deepcopy(ed.body)
    with pytest.raises(ValueError, match="ambiguous"):
        ed.normalize_controller_ordinals()
    assert ed.body == before


@pytest.mark.parametrize("kept", [True, False])
def test_scalar_snapshot_assignment_checks_readback(kept):
    from podgoai.tone.chain import ChainOps
    ed = preset_editor()
    slot = next(i for i,b in enumerate(ed.preset.chain) if b and b.model_id == 366)
    ops = ChainOps()
    ops._editor_for_active = lambda: ed
    def assign(block, param, number):
        if kept: ed.set_controller_assign(slot, param, "Snapshots")
        return True
    ops.device = SimpleNamespace(set_controller_assign=assign, active_preset=lambda: ed.preset)
    if kept:
        assert ops.assign_controller(slot, ed._block_param_names(slot)[0], "Snapshots")["ok"]
    else:
        with pytest.raises(Exception, match="did not verify"):
            ops.assign_controller(slot, ed._block_param_names(slot)[0], "Snapshots")


def test_tempo_sync_keeps_bool_and_discrete_integer_types():
    from podgoai.tone.snapshot import SnapshotOps
    ed = preset_editor()
    slot = next(i for i,b in enumerate(ed.preset.chain)
                if b and "TempoSync1" in ed._block_param_names(i))
    calls = []
    ops = SnapshotOps()
    ops._editor_for_active = lambda: ed
    ops.device = SimpleNamespace(set_param=lambda *args: calls.append(args) or True)
    ops.set_tempo_sync(slot, True, "1/4 Dotted")
    assert type(calls[0][2]) is bool
    assert type(calls[1][2]) is int


def test_normalization_rejects_missing_snapshot_row_without_mutation():
    ed = preset_editor()
    entries = [e for group in ed.body[4] for e in group or []]
    n = entries[0][0]
    ed.body[l6helix.BODY_SNAPSHOTS][l6helix.SNAPS_LIST][0][editor.SNAP_CTL_VALUES][n][1] = editor.SNAP_CTL_NONE
    before = copy.deepcopy(ed.body)
    with pytest.raises(ValueError, match="missing"):
        ed.normalize_controller_ordinals()
    assert ed.body == before


def test_failed_uncertain_readback_is_in_mcp_error(monkeypatch):
    from podgoai import mcp
    outcome = {"operation": "set_snapshot", "readback_verified": False}
    pedal = SimpleNamespace(device=SimpleNamespace(last_write_outcome=None))
    monkeypatch.setattr(mcp, "_session", lambda: pedal)
    monkeypatch.setattr(mcp, "_drop", lambda: None)
    monkeypatch.setattr(mcp, "_optimize_running", False)
    def action(p):
        p.device.last_write_outcome = outcome
        raise TransportError("outcome uncertain")
    result = mcp._call(action)
    assert not result["ok"] and result["transport_outcome"] == outcome


def test_failed_restore_keeps_originals_and_dirty_state():
    stash = SessionStash()
    stash.bind_preset(1, 0)
    stash.remember("knob", {"kind": "param", "slot": 1, "name": "Tone", "value": .2})
    pedal = SimpleNamespace(device=SimpleNamespace(active_state=lambda:
        SimpleNamespace(setlist=1, slot=0)), set_param=lambda *a: {"ok": False})
    with pytest.raises(Exception, match="original values retained"):
        restore_session(stash, pedal)
    assert stash.entries() and stash.dirty and not stash.suspended


@pytest.mark.parametrize("scenario", ["saved", "mismatch", "timeout"])
def test_user_save_checks_stored_preset_without_repeating_write(tmp_path, monkeypatch, scenario):
    import copy
    from pathlib import Path
    from types import SimpleNamespace

    from podgoai.pedal.usb_transport import TransportError
    from podgoai.preset import l6helix
    from podgoai.tone.presets import PresetOps

    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    raw = l6helix.parse_blob(l6helix.extract_blob(
        (Path(__file__).parent / "fixtures/spec02_knob.bin").read_bytes()))
    observed = copy.deepcopy(raw)
    if scenario == "mismatch":
        observed.body[99] = "different"
    calls = []
    pedal = PresetOps()

    def send(*_):
        calls.append("save")
        if scenario == "timeout":
            raise TransportError("save response missing")
        return True

    def recall(setlist, slot):
        calls.append(slot)
        return {"setlist": setlist, "slot": slot, "name": "Test"}

    pedal.device = SimpleNamespace(
        active_state=lambda: SimpleNamespace(setlist=1, slot=0, name="Test"),
        list_setlists=lambda: ["Factory", "User"],
        active_preset=lambda: observed if len(calls) > 1 else raw,
        save_preset=send,
    )
    pedal.list_presets = lambda _: {"presets": [{"slot": 0}, {"slot": 1}]}
    pedal.recall = recall
    result = pedal.save_preset(verify_storage=True)
    assert result["storage_verified"] is (scenario == "saved")
    assert result["ok"] is (scenario == "saved")
    assert Path(result["native_backup"]).is_file()
    assert calls == (["save"] if scenario == "timeout" else ["save", 1, 0])

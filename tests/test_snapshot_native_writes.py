"""Regressions for the 2026-11-08 POD Go Edit Mix capture (no hardware)."""
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from podgoai.pedal import device, packets
from podgoai.pedal.usb_transport import TransportError
from podgoai.preset import editor, l6helix
from podgoai.tone.chain import ChainOps
from podgoai.tone.common import ControlError


def _ack(status=0):
    return packets.build_vendor_write({102: 1, 103: status, 104: None}, seq=1)


@pytest.mark.parametrize("selection,refresh,expected", [(0, 0, True), (7, 0, False)])
def test_snapshot_selection_refreshes_only_after_accepted_selection(selection, refresh, expected):
    commands = []
    def send(body):
        commands.append(body)
        return _ack(selection if body[100] == 88 else refresh)
    pedal = device.PodGo.__new__(device.PodGo)
    pedal._require_write_session = lambda: SimpleNamespace(send_write=send)
    assert pedal.set_snapshot(2) is expected
    assert [(x[100], x[101]) for x in commands] == (
        [(88, {92: 2}), (22, None)] if expected else [(88, {92: 2})]
    )


def test_snapshot_refresh_failure_does_not_report_success_or_repeat_selection():
    commands = []
    def send(body):
        commands.append(body[100])
        return _ack(0 if body[100] == 88 else 7)
    pedal = device.PodGo.__new__(device.PodGo)
    pedal._require_write_session = lambda: SimpleNamespace(send_write=send)
    with pytest.raises(TransportError, match="refresh"):
        pedal.set_snapshot(1)
    assert commands == [88, 22]


@pytest.mark.parametrize("mode", ["native", "stale_row", "changed_snapshot", "stale_raw", "rejected"])
def test_assigned_knob_uses_native_write_and_independent_device_readback(mode):
    fixture = Path(__file__).parent / "fixtures/spec02_knob.bin"
    ed = editor.PresetEditor(l6helix.parse_blob(l6helix.extract_blob(fixture.read_bytes())))
    slot = next(i for i, b in enumerate(ed.preset.chain) if b and b.model_id == 366)
    ed.set_snapshot_param(slot, 0, True)
    ed.recall_snapshot_locally(0)
    initial = copy.deepcopy(ed.preset)
    original_body = copy.deepcopy(initial.body)
    other_values = ed.snapshot_param_pushes(1)
    state = copy.deepcopy(initial)
    calls = []

    def set_param(block_index, param_index, value):
        nonlocal state
        calls.append((block_index, param_index, value))
        if mode == "rejected":
            return False
        native = editor.PresetEditor(copy.deepcopy(state))
        if mode != "stale_row":
            native.set_param(slot, param_index, value)
        if mode == "changed_snapshot":
            native.recall_snapshot_locally(1)
        state = native.preset
        if mode == "stale_raw":
            state.chain[slot].params[param_index] = initial.chain[slot].params[param_index]
        return True

    reads = []
    def active_preset():
        reads.append(1)
        return initial if len(reads) == 1 else state
    ops = ChainOps()
    ops.device = SimpleNamespace(
        active_preset=active_preset, set_param=set_param,
        write_chain_blob=lambda *a: pytest.fail("must never send full preset for a knob"),
    )
    name = ed._block_param_names(slot)[0]
    if mode == "native":
        result = ops.set_param(slot, name, 0.23)
        assert result["value"] == pytest.approx(0.23)
        assert result["snapshot_value_verified"] is True
        assert editor.PresetEditor(state).snapshot_param_pushes(1) == other_values
    else:
        with pytest.raises(ControlError):
            ops.set_param(slot, name, 0.23)
    assert len(calls) == 1
    assert initial.body == original_body  # local preparation cannot fake readback

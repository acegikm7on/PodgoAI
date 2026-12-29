"""Regression checks for the official EQ toggle captured on 2026-11-10."""
import copy
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from podgoai.pedal import packets
from podgoai.pedal.device import PodGo
from podgoai.preset import editor, l6helix
from podgoai.tone.snapshot import SnapshotOps
from podgoai.tone.common import ControlError
from pathlib import Path

@pytest.mark.parametrize("follows,hex_packet", [
    (False, "1d0000188010ed030020000436210000010006000d0000008366cd03ee6466658262033bc2000000"),
    (True, "1d0000188010ed030026000447210000010006000d0000008366cd03ef6466658262033bc3000000"),
])
def test_native_write_matches_captured_eq(follows, hex_packet):
    captured = packets.decode_open_body(bytes.fromhex(hex_packet))
    pedal = object.__new__(PodGo)
    pedal._send_write = Mock(return_value={103: 0})
    assert pedal.set_snapshot_bypass_mode(3, follows)
    pedal._send_write.assert_called_once_with(captured[100], captured[101])

@pytest.mark.parametrize("follows", [False, True])
@pytest.mark.parametrize("ack", [False, True])
def test_facade_verifies_native_readback_without_dump(follows, ack):
    ops, before, actual, slot = setup(follows)
    ops.device.set_snapshot_bypass_mode.return_value = ack
    result = ops.set_snapshot_bypass_mode(slot, follows)
    assert result["verified"] and result["saved"] is False
    assert result["acknowledged"] is ack
    ops.device.set_snapshot_bypass_mode.assert_called_once_with(before.block_index(slot), follows)
    ops.device.active_preset.assert_called_once_with()
    ops.device.write_chain_blob.assert_not_called()


def setup(follows):
    blob = l6helix.extract_blob((Path(__file__).parent / "fixtures/spec02_knob.bin").read_bytes())
    before = editor.PresetEditor(l6helix.parse_blob(blob))
    slot = next(i for i,b in enumerate(before.preset.chain) if b is not None)
    flags = [True] * len(before.body[l6helix.BODY_DSP0][l6helix.DSP_CHAIN])
    before.body[l6helix.BODY_SNAPSHOTS][13] = flags
    actual = copy.deepcopy(before.preset)
    actual_editor = editor.PresetEditor(actual)
    actual_editor.body[l6helix.BODY_SNAPSHOTS][13][before.block_index(slot)] = follows
    # Model field 23 does not change in the observed native toggle.
    actual_editor._block_payload(slot)[l6helix.BLK_MODEL][l6helix.MODEL_NO_SNAPSHOT_BYPASS] = False
    ops = SnapshotOps()
    ops._editor_for_active = lambda: before
    ops.device = SimpleNamespace(set_snapshot_bypass_mode=Mock(return_value=True),
        active_preset=Mock(return_value=actual), write_chain_blob=Mock())
    return ops, before, actual, slot


def test_mismatched_readback_has_no_retry_or_fallback():
    ops, before, actual, slot = setup(True)
    with pytest.raises(ControlError, match="readback"):
        ops.set_snapshot_bypass_mode(slot, False)
    assert ops.device.set_snapshot_bypass_mode.call_count == 1
    ops.device.write_chain_blob.assert_not_called()


def test_changed_chain_cannot_be_reported_as_success():
    ops, before, actual, slot = setup(False)
    actual.chain[slot] = None
    with pytest.raises(ControlError, match="do not save"):
        ops.set_snapshot_bypass_mode(slot, False)
    ops.device.write_chain_blob.assert_not_called()


def test_missing_native_flags_refuses_write():
    ops, before, actual, slot = setup(False)
    before.body[l6helix.BODY_SNAPSHOTS].pop(13)
    with pytest.raises(ControlError, match="flag table missing"):
        ops.set_snapshot_bypass_mode(slot, False)
    ops.device.set_snapshot_bypass_mode.assert_not_called()


def test_native_flags_override_unchanged_model_field():
    ops, before, actual, slot = setup(False)
    ed = editor.PresetEditor(actual)
    assert ed.snapshot_bypass_follows(slot) is False
    assert ed._block_payload(slot)[l6helix.BLK_MODEL][l6helix.MODEL_NO_SNAPSHOT_BYPASS] is False

"""Offline tests for Step 1-3: batch snapshot meta, 1-recall preset copy, and handshake/timeout tuning."""
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from podgoai.pedal import device, packets, session
from podgoai.pedal.usb_transport import TransportError
from podgoai.preset import editor, l6helix, preset as preset_mod
from podgoai.tone.common import ControlError
from podgoai.tone.control import PodGoControl


def _load_fixture_preset():
    blob = l6helix.extract_blob((Path(__file__).parent / "fixtures/spec02_knob.bin").read_bytes())
    p = l6helix.parse_blob(blob)
    # Ensure BODY_SNAPSHOTS[13] exists as in real device readbacks
    n_blocks = len(p.body[l6helix.BODY_DSP0][l6helix.DSP_CHAIN])
    p.body[l6helix.BODY_SNAPSHOTS][13] = [True] * n_blocks
    return p


def test_set_snapshots_meta_batches_into_single_dump():
    base = _load_fixture_preset()
    current = copy.deepcopy(base)

    def write_chain_blob(blob: bytes, block_index=None):
        nonlocal current
        current = l6helix.parse_blob(blob)
        return True

    ctrl = PodGoControl.__new__(PodGoControl)
    ctrl.device = SimpleNamespace(
        active_preset=lambda: copy.deepcopy(current),
        write_chain_blob=Mock(side_effect=write_chain_blob),
    )
    ctrl.midi = None

    updates = [
        {"index": 0, "name": "Rhythm", "color": "Red"},
        {"index": 1, "name": "Solo", "color": "Blue"},
        {"index": 2, "name": "Ambient", "color": "Yellow"},
        {"index": 3, "name": "Delay", "color": "Green"},
    ]
    res = ctrl.set_snapshots_meta(updates)
    assert res["ok"] is True
    assert len(res["snapshots"]) == 4
    assert [s["name"] for s in res["snapshots"]] == ["Rhythm", "Solo", "Ambient", "Delay"]
    assert [s["color_name"] for s in res["snapshots"]] == ["Red", "Blue", "Yellow", "Green"]
    assert ctrl.device.write_chain_blob.call_count == 1


def test_set_snapshots_meta_rejects_empty_or_invalid():
    ctrl = PodGoControl.__new__(PodGoControl)
    with pytest.raises(ControlError, match="empty"):
        ctrl.set_snapshots_meta([])
    with pytest.raises(ControlError, match="0-3"):
        ctrl.set_snapshots_meta([{"index": 5, "name": "X"}])
    with pytest.raises(ControlError, match="name"):
        ctrl.set_snapshots_meta([{"index": 0}])


def test_copy_preset_settings_recalls_source_once_and_preserves_excluded():
    src = _load_fixture_preset()
    src_ed = editor.PresetEditor(src)
    src_ed.rename_snapshot(0, "Rhythm")
    src_ed.set_snapshot_color(0, 2)  # Red
    src_ed.rename_snapshot(1, "Solo")
    src_ed.set_snapshot_color(1, 8)  # Blue
    # Turn off Snapshot Bypass (follows=False) on first two occupied slots in source
    occupied = [i for i, b in enumerate(src.chain) if b is not None]
    assert len(occupied) >= 3
    src_flags = src.body[l6helix.BODY_SNAPSHOTS][13]
    for s in occupied[:2]:
        src_flags[src_ed.block_index(s)] = False
    src = l6helix.parse_blob(src_ed.to_blob())
    src.body[l6helix.BODY_SNAPSHOTS][13] = src_flags

    dst = _load_fixture_preset()
    # Target starts with follows=True on all slots and default names
    active_slot = [1, 1]  # 01B
    presets = {(1, 0): src, (1, 1): dst}

    def change_preset(setlist, slot):
        active_slot[0], active_slot[1] = setlist, slot
        return True

    def active_state():
        s, sl = active_slot
        return preset_mod.ActiveState(setlist=s, slot=sl, name="SRC" if sl == 0 else "DST")

    def active_preset():
        return copy.deepcopy(presets[(active_slot[0], active_slot[1])])

    def write_chain_blob(blob: bytes, block_index=None):
        presets[(active_slot[0], active_slot[1])] = l6helix.parse_blob(blob)
        return True

    def set_snapshot_bypass_mode(block_index: int, follows: bool):
        p = presets[(active_slot[0], active_slot[1])]
        p.body[l6helix.BODY_SNAPSHOTS][13][block_index] = follows
        return True

    ctrl = PodGoControl.__new__(PodGoControl)
    ctrl.midi = None
    ctrl.device = SimpleNamespace(
        list_setlists=lambda: ["Factory", "User"],
        change_preset=Mock(side_effect=change_preset),
        active_state=active_state,
        active_preset=active_preset,
        write_chain_blob=Mock(side_effect=write_chain_blob),
        set_snapshot_bypass_mode=Mock(side_effect=set_snapshot_bypass_mode),
        status=lambda: {},
    )
    # Stub status() used by recall()
    ctrl.status = lambda: {"ok": True, "slot": active_slot[1]}

    excluded = [occupied[1]]
    res = ctrl.copy_preset_settings(
        "user",
        "01A",
        copy_snapshot_meta=True,
        copy_snapshot_bypass=True,
        exclude_slots=excluded,
        save=False,
    )
    assert res["ok"] is True
    # Recalled 01A once, then back to 01B
    assert ctrl.device.change_preset.call_count == 2
    # Snapshot meta written in 1 dump
    assert ctrl.device.write_chain_blob.call_count == 1
    # Only occupied[0] changed (occupied[1] was excluded)
    assert [c["slot"] for c in res["bypass_changes"]] == [occupied[0]]
    dst_after = presets[(1, 1)]
    dst_ed_after = editor.PresetEditor(dst_after)
    assert dst_ed_after.snapshot_bypass_follows(occupied[0]) is False
    assert dst_ed_after.snapshot_bypass_follows(occupied[1]) is True
    assert dst_after.snapshots[0].name == "Rhythm"
    assert dst_after.snapshots[1].name == "Solo"


def test_apply_edit_uses_4s_timeout():
    assert session.WriteSession.WRITE_TIMEOUT_S == 2.0
    assert session.WriteSession.WRITE_APPLY_TIMEOUT_S == 4.0
    assert set(session.WriteSession._APPLY_OPS) == {22, 23, 33}


def test_send_write_formats_custom_timeout_error():
    ws = session.WriteSession(
        SimpleNamespace(
            write=Mock(),
            read=Mock(side_effect=TransportError("bulk read failure: [Errno 10060] Operation timed out")),
        )
    )
    with pytest.raises(TransportError, match="within 50 ms"):
        ws.send_write({100: 22, 102: 1, 101: None}, timeout_s=0.05)


def test_handshake_tuning_constants():
    assert session.Session.HANDSHAKE_TIMEOUT_MS == 300
    assert session.BACKOFF_BASE_MS == 300

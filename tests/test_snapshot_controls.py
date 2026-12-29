"""Per-snapshot bypass, per-snapshot knob values, and gear names."""

from pathlib import Path

import pytest

from podgoai.preset import catalog, editor, l6helix, model_names
from podgoai.tone.control import _sync_note_value

CAPS = Path(__file__).parent / "fixtures"


def _editor() -> editor.PresetEditor:
    blob = l6helix.extract_blob((CAPS / "spec02_knob.bin").read_bytes())
    return editor.PresetEditor(l6helix.parse_blob(blob))


def _slot(ed: editor.PresetEditor, model_id: int) -> int:
    for index, block in enumerate(ed.preset.chain):
        if block is not None and block.model_id == model_id:
            return index
    raise AssertionError(f"model {model_id} is not in the chain")


def test_shared_snapshot_bypass_is_not_written():
    ed = _editor()
    slot = _slot(ed, 366)
    assert ed.snapshot_bypass_follows(slot)
    with pytest.raises(ValueError, match="field 23"):
        ed.set_snapshot_bypass_mode(slot, False)
    assert ed.snapshot_bypass_follows(slot) is True
    again = editor.PresetEditor(l6helix.parse_blob(ed.to_blob()))
    assert again.snapshot_bypass_follows(slot) is True
    assert all(
        block is None or block.no_snapshot_bypass is False
        for block in again.preset.chain
    )


def test_pgp_import_drops_shared_snapshot_bypass():
    ed = _editor()
    pgp = ed.to_pgp("keep")
    tone = pgp["data"]["tone"]
    block_key = next(key for key in tone["dsp0"] if key.startswith("block"))
    tone["dsp0"][block_key]["@no_snapshot_bypass"] = True
    loaded, warnings = editor.PresetEditor.from_pgp(pgp)
    assert warnings
    assert all(
        block is None or block.no_snapshot_bypass is False
        for block in loaded.preset.chain
    )


def test_snapshot_param_keeps_a_value_per_snapshot():
    ed = _editor()
    slot = _slot(ed, 366)
    original = ed.preset.chain[slot].params[0]
    ed.set_snapshot_param(slot, 0, True)
    assert ed.param_follows_snapshot(slot, 0)
    ed.set_param(slot, 0, 0.2)
    ed.recall_snapshot_locally(1)
    assert ed.preset.chain[slot].params[0] == pytest.approx(original)
    ed.recall_snapshot_locally(0)
    assert ed.preset.chain[slot].params[0] == pytest.approx(0.2)
    ed.set_snapshot_param(slot, 0, False)
    assert ed.param_follows_snapshot(slot, 0) is False


def test_sync_note_uses_the_pedal_list():
    assert _sync_note_value("1/8") == 9
    with pytest.raises(Exception):
        _sync_note_value("nope")


def test_hardware_names_round_trip(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENPODGO_CONFIG", str(tmp_path))
    model_names.reload()
    assert model_names.style() == "podgo"
    assert model_names.label("HD2_AmpEssexA30") == "Essex A30"
    model_names.set_style("hardware")
    assert "Vox" in model_names.label("HD2_AmpEssexA30")
    symbol = next(
        name
        for name in catalog.model_names()
        if (catalog.model_info(name).display_name or "") == "Dynamic Hall"
    )
    assert model_names.based_on(symbol) is None
    assert model_names.label(symbol) == "Dynamic Hall"
    model_names.set_style("podgo")
    assert model_names.label("HD2_AmpEssexA30") == "Essex A30"


def test_set_snapshot_refuses_an_empty_snapshot():
    from podgoai.tone.common import ControlError
    from podgoai.tone.snapshot import SnapshotOps

    ops = SnapshotOps.__new__(SnapshotOps)

    class _Preset:
        snapshots = [type("Snap", (), {"valid": False})()]

    class _Editor:
        preset = _Preset()

    ops._editor_for_active = lambda: _Editor()
    with pytest.raises(ControlError, match="not valid"):
        ops.set_snapshot(0)


def test_native_snapshot_source_is_separate_from_value_row_and_parameter():
    import json,copy
    observed=json.loads((CAPS/'native_snapshot_controller.json').read_text(encoding='utf-8'))
    ed=_editor(); slot=_slot(ed,366)
    entry=copy.deepcopy(observed['controller_entry'])
    entry={int(k):v for k,v in entry.items()}
    entry[1]={int(k):v for k,v in entry[1].items()}
    entry[1][6]={int(k):v for k,v in entry[1][6].items()}
    entry[1][5]=slot+1
    ed.body[l6helix.BODY_CONTROLLER][11]=[entry]
    for snap in ed.body[l6helix.BODY_SNAPSHOTS][l6helix.SNAPS_LIST]:
        snap[editor.SNAP_CTL_VALUES][2]=[False,2,.24]
    # Source 11, row 2, parameter 4: all three have distinct meanings.
    assert ed.param_follows_snapshot(slot,4)
    assert not ed.param_follows_snapshot(slot,0)
    tone=ed.to_pgp('native')['data']['tone']
    assert tone['controller']['dsp0'][f'block{slot}']['Output']['@controller']==11
    assert tone['snapshot0']['controllers']['dsp0'][f'block{slot}']['Output']['@value']==.24
    ed.set_param(slot,4,.7)
    ed.recall_snapshot_locally(1)
    assert ed.preset.chain[slot].params[4]==pytest.approx(.24)
    ed.recall_snapshot_locally(0)
    assert ed.preset.chain[slot].params[4]==pytest.approx(.7)


def test_shared_snapshot_source_preserves_independent_rows_and_clear():
    ed=_editor(); slot=_slot(ed,366)
    ed.set_snapshot_param(slot,0,True)
    ed.set_snapshot_param(slot,4,True)
    assert len(ed.body[l6helix.BODY_CONTROLLER])==12
    definitions=ed.body[l6helix.BODY_CONTROLLER][11]
    assert len(definitions)==2 and len({item[0] for item in definitions})==2
    assert {item[1][0] for item in definitions}=={11}
    for i in range(4):
        ed.recall_snapshot_locally(i)
        ed.set_param(slot,0,.1+i*.1)
        ed.set_param(slot,4,.8-i*.1)
    pgp=ed.to_pgp('four')
    loaded,warnings=editor.PresetEditor.from_pgp(pgp)
    assert not warnings
    for i in range(4):
        loaded.recall_snapshot_locally(i)
        assert loaded.preset.chain[slot].params[0]==pytest.approx(.1+i*.1)
        assert loaded.preset.chain[slot].params[4]==pytest.approx(.8-i*.1)
    loaded.set_snapshot_param(slot,0,False)
    assert not loaded.param_follows_snapshot(slot,0)
    assert loaded.param_follows_snapshot(slot,4)
    loaded.recall_snapshot_locally(0)
    assert loaded.preset.chain[slot].params[4]==pytest.approx(.8)


def test_status_uses_selected_snapshot_values_without_mutating_raw_body():
    import copy
    from podgoai.tone.common import describe_preset
    ed=_editor(); slot=_slot(ed,366)
    ed.set_snapshot_param(slot,0,True)
    ed.recall_snapshot_locally(0); ed.set_param(slot,0,.2)
    ed.recall_snapshot_locally(1); ed.set_snapshot_valid(1); ed.set_param(slot,0,.7)
    ed.set_snapshot_block_enabled(1,slot,False)
    # The raw base value deliberately differs from selected snapshot 1.
    ed.params_node(slot)[l6helix.PARAMS_VALUES][0]=.2
    raw=ed.preset; before=copy.deepcopy(raw.body)
    status=describe_preset(raw,1,4,'WIP 01A delay')
    assert status['snapshot']==1
    assert status['chain'][slot]['params']['Drive']==pytest.approx(.7)
    assert status['chain'][slot]['enabled'] is False
    assert raw.body==before and raw.chain[slot].params[0]==pytest.approx(.2)

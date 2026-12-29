"""Native Amp/Cab restoration must not rewrite unrelated preset state."""
import copy
from pathlib import Path
from types import SimpleNamespace
import pytest
from podgoai.preset import editor, l6helix, catalog
from podgoai.tone.chain import ChainOps, _restored_native_body_matches
from podgoai.tone.common import ControlError
from podgoai.pedal.usb_transport import TransportError


def source():
    p=Path(__file__).parent/'fixtures/spec02_knob.bin'
    ed=editor.PresetEditor(l6helix.parse_blob(l6helix.extract_blob(p.read_bytes())))
    ed.clear_slot(5); ed.clear_slot(6)
    return ed.preset


@pytest.mark.parametrize('mode',['ack','uncertain','rejected','corrupt'])
def test_native_restore_preserves_other_settings_and_verifies_all_bypasses(mode):
    original=source(); frozen=copy.deepcopy(original.body)
    state=copy.deepcopy(original); writes=[]
    def write(blob,block_index=None):
        nonlocal state
        writes.append(blob)
        if mode!='rejected': state=l6helix.parse_blob(blob)
        if mode=='corrupt':
            state.body[5][16]=17.0
        if mode=='uncertain': raise TransportError('outcome uncertain')
        return mode!='rejected'
    ops=ChainOps()
    ops.device=SimpleNamespace(active_preset=lambda:state,write_chain_blob=write)
    if mode in ('rejected','corrupt'):
        with pytest.raises(ControlError,match='do not save'):
            ops.restore_amp_cab('HD2_PreampDelSol300','HD2_CabMicIr_2x12DoubleC12N')
    else:
        result=ops.restore_amp_cab('HD2_PreampDelSol300','HD2_CabMicIr_2x12DoubleC12N')
        assert result['saved'] is False
        assert result['all_four_snapshots_bypassed'] is True
        actual=editor.PresetEditor(state)
        assert actual._chain_entries()[6][20][9] == 26
        assert len(state.chain[6].params) == 7
        for slot in (5,6):
            assert not state.chain[slot].enabled
            for index in range(4): assert not actual.snapshot_block_enabled(index,slot)
        # Remove only the requested blocks and restore only their bypass bits
        # before comparing the full original native document.
        expected=copy.deepcopy(state.body)
        old_chain=original.body[0][22]
        for slot in (5,6):
            expected[0][22][slot+1]=copy.deepcopy(old_chain[slot+1])
            for i,snap in enumerate(expected[10][10]):
                snap[3][slot+1]=copy.deepcopy(original.body[10][10][i][3][slot+1])
        assert expected==original.body
    assert len(writes)==1
    assert original.body==frozen


def test_restore_refuses_an_occupied_slot_without_write():
    p=Path(__file__).parent/'fixtures/spec02_knob.bin'
    preset=l6helix.parse_blob(l6helix.extract_blob(p.read_bytes()))
    ops=ChainOps();ops.device=SimpleNamespace(active_preset=lambda:preset,
        write_chain_blob=lambda *a:pytest.fail('must not overwrite occupied slots'))
    with pytest.raises(ControlError,match='occupied'):
        ops.restore_amp_cab('HD2_PreampDelSol300','HD2_CabMicIr_2x12DoubleC12N')


def test_body_comparison_accepts_float32_roundoff_but_rejects_setting_changes():
    a=source().body;b=copy.deepcopy(a)
    b[5][16]=a[5][16]+1e-7
    assert _restored_native_body_matches(a,b)
    b[5][16]=a[5][16]+1
    assert not _restored_native_body_matches(a,b)

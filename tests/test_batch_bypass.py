"""Batch bypass reduces reads and preserves explicit absolute-state semantics."""
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from podgoai.preset import editor,l6helix
from podgoai.tone.chain import ChainOps
from podgoai.tone.common import ControlError
from podgoai.tone.stash import SessionStash


def fixture():
    p=Path(__file__).parent/'fixtures/spec02_knob.bin'
    return l6helix.parse_blob(l6helix.extract_blob(p.read_bytes()))


def setup(on=False):
    raw=fixture()
    slots=[i for i,b in enumerate(raw.chain) if b is not None][:4]
    ed=editor.PresetEditor(raw)
    for s in slots:ed.set_bypass(s,on)
    state=[copy.deepcopy(ed.preset)]
    ops=ChainOps()
    writes=[]
    def write(block,on):
        edit=editor.PresetEditor(copy.deepcopy(state[0]))
        slot=edit.slot_from_block_index(block)
        writes.append((slot,on));edit.set_bypass(slot,on);state[0]=edit.preset
        return True
    ops.device=SimpleNamespace(active_preset=Mock(side_effect=lambda:copy.deepcopy(state[0])),
        active_state=Mock(return_value=SimpleNamespace(setlist=1,slot=0)),
        set_block_enabled_once=write,write_chain_blob=lambda *a:pytest.fail('no preset dump'))
    return ops,slots,state,writes


def test_only_required_changes_are_sent_and_reads_are_batched():
    ops,slots,state,writes=setup()
    ed=editor.PresetEditor(state[0]);ed.set_bypass(slots[0],True);state[0]=ed.preset
    remembered=[]
    result=ops.set_bypass_many(slots+[slots[1]],True,remember=lambda s,v,ctx:remembered.append((s,v)))
    assert result['ok'] and result['changed']==slots[1:] and result['unchanged']==slots[:1]
    assert writes==[(s,True) for s in slots[1:]]
    assert remembered==[(s,False) for s in slots[1:]]
    assert ops.device.active_preset.call_count==2
    assert ops.device.active_state.call_count==2
    assert result['snapshot']==state[0].current_snapshot and not result['saved']
    before=len(writes)
    assert ops.set_bypass_many(slots,True)['state']=='unchanged'
    assert len(writes)==before


def test_turning_off_does_not_toggle_an_already_off_block():
    ops,slots,state,writes=setup(True)
    ed=editor.PresetEditor(state[0]);ed.set_bypass(slots[0],False);state[0]=ed.preset
    assert ops.set_bypass_many(slots,False)['ok']
    assert writes==[(s,False) for s in slots[1:]]


@pytest.mark.parametrize('slots',[[999],[-1],[True],[1.0],['2']])
def test_invalid_request_is_rejected_before_any_write(slots):
    ops,_,_,writes=setup()
    with pytest.raises(ControlError):ops.set_bypass_many(slots,True)
    assert not writes


def test_invalid_later_slot_does_not_partially_apply_earlier_slots():
    ops,slots,_,writes=setup()
    with pytest.raises(ControlError):ops.set_bypass_many([slots[0],999],True)
    assert not writes


def test_empty_batch_never_reads_usb():
    ops=ChainOps();ops.device=None
    assert ops.set_bypass_many([],True)['usb_writes']==0


@pytest.mark.parametrize('mode',['reject','timeout','applied_then_timeout','read_failure','wrong_snapshot','wrong_preset'])
def test_failure_stops_and_reports_actual_state(mode):
    ops,slots,state,writes=setup()
    native=ops.device.set_block_enabled_once
    def send(block,on):
        if len(writes)==1 and mode in ('reject','timeout','applied_then_timeout'):
            if mode=='reject':return False
            if mode=='applied_then_timeout':native(block,on)
            raise RuntimeError('outcome uncertain')
        return native(block,on)
    ops.device.set_block_enabled_once=send
    if mode=='read_failure':ops.device.active_preset.side_effect=[copy.deepcopy(state[0]),RuntimeError('read failed')]
    if mode=='wrong_snapshot':
        original=ops.device.active_preset.side_effect
        def read():
            raw=original()
            if ops.device.active_preset.call_count>1:raw.current_snapshot=(raw.current_snapshot+1)%4
            return raw
        ops.device.active_preset.side_effect=read
    if mode=='wrong_preset':
        ops.device.active_state.side_effect=[SimpleNamespace(setlist=1,slot=0),SimpleNamespace(setlist=1,slot=4)]
    result=ops.set_bypass_many(slots,True)
    assert not result['ok'] and result['state']=='partial_or_uncertain'
    if mode in ('reject','timeout','applied_then_timeout'):
        assert len(result['attempted'])==2 and result['not_attempted']==slots[2:]
        assert result['communication_unstable']
    if mode=='applied_then_timeout':assert result['changed']==slots[:2]


def test_noop_does_not_touch_restore_history():
    ops,slots,_,writes=setup(True)
    stash=SessionStash()
    def remember(s,v,ctx):stash.bind_preset(ctx.setlist,ctx.slot);stash.remember(f'bypass:{s}',{'kind':'bypass','slot':s,'enabled':v})
    assert ops.set_bypass_many(slots,True,remember=remember)['ok']
    assert not stash.dirty and not stash.entries() and not writes


def test_untargeted_block_change_is_reported():
    ops,slots,state,writes=setup()
    original=ops.device.set_block_enabled_once
    def send(block,on):
        ok=original(block,on)
        ed=editor.PresetEditor(state[0]);ed.set_bypass(slots[-1],True);state[0]=ed.preset
        return ok
    ops.device.set_block_enabled_once=send
    result=ops.set_bypass_many(slots[:1],True)
    assert not result['ok'] and 'unrequested' in result['verification_error']


def test_native_batch_write_is_one_opcode_41_without_retry():
    from podgoai.pedal.device import PodGo
    from podgoai.pedal import packets
    pedal=object.__new__(PodGo)
    sent=[]
    def send(payload):
        sent.append(payload)
        raise RuntimeError('uncertain write')
    pedal._require_write_session=lambda:SimpleNamespace(send_write=send)
    with pytest.raises(RuntimeError):pedal.set_block_enabled_once(3,True)
    assert len(sent)==1 and sent[0][100]==41 and sent[0][101]=={98:3,59:True}
    response=packets.build_vendor_write({102:1,103:255,104:None},seq=1)
    sent.clear()
    pedal._require_write_session=lambda:SimpleNamespace(send_write=lambda p:sent.append(p) or response)
    assert not pedal.set_block_enabled_once(3,True)
    assert len(sent)==1


from test_control_reliability import endpoints


def test_mcp_batch_uses_cached_originals_and_keeps_noop_clean(endpoints):
    tools,pedal,stash=endpoints
    ops,slots,state,writes=setup()
    pedal.device=ops.device
    pedal.set_bypass_many=ops.set_bypass_many
    result=tools['podgo_set_bypass_many'](slots,True)
    assert result['ok']
    assert stash.preset==(1,0)
    assert {e['slot'] for e in stash.entries()}==set(slots)
    assert all(e['enabled'] is False for e in stash.entries())
    assert ops.device.active_preset.call_count==2
    assert ops.device.active_state.call_count==2
    stash.mark_saved()
    before=stash.entries()
    assert tools['podgo_set_bypass_many'](slots,True)['state']=='unchanged'
    assert not stash.dirty and stash.entries()==before
    assert len(writes)==len(slots)

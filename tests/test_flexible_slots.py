"""Slot fallback and preservation regression tests; no real device access."""
import copy
import json
import pytest
from test_output_measurement import setup, create, out
from podgoai.preset import editor


def multiple_slots(setup):
    blank=copy.deepcopy(setup.pedal.saved[4][1])
    setup.pedal.saved[4]=('New Preset',copy.deepcopy(setup.pedal.raw))
    setup.pedal.saved[5]=('New Preset',blank)
    setup.pedal.list_presets=lambda *a:{'ok':True,'presets':[
        {'slot':k,'name':v[0]} for k,v in setup.pedal.saved.items()]}


def test_default_named_populated_slot_is_skipped_not_reset(setup):
    multiple_slots(setup)
    foreign=out.native_id(setup.pedal.saved[4][1])
    job,a=create(setup,chain_mode='fx_loop_only')
    result=out.run(setup.store,job,a)
    assert result['state']=='completed',[(t['id'],t['error']) for t in result['tasks'] if t['error']]
    assert a.receipt('work')['slot']==5 and a.receipt('work')['released']
    assert [r['result'] for r in a.receipt('slot-search')]==['not_verified_blank','verified_blank']
    assert out.native_id(setup.pedal.saved[4][1])==foreign
    assert setup.pedal.saved[5][0]=='New Preset'
    assert out.native_id(setup.pedal.saved[5][1],True)==out.blank_template()[1]
    assert a.receipt('work')['native_backup']


def test_preferred_slot_is_not_an_unnecessary_hard_requirement(setup):
    multiple_slots(setup)
    job,a=create(setup,work_slot='02A',chain_mode='fx_loop_only')
    assert out.run(setup.store,job,a)['state']=='completed'
    assert a.receipt('work')['slot']==5


def install_param_setter(setup):
    from podgoai.tone.common import _chain_param_names
    def setter(slot,name,value):
        setup.pedal.calls.append(('param',slot,name,value))
        e=editor.PresetEditor(copy.deepcopy(setup.pedal.raw))
        e.set_param(slot,_chain_param_names(e,slot).index(name),value)
        setup.pedal.raw=e.preset
        return {'ok':True}
    setup.pedal.set_param=setter


def unsaved_knob(setup):
    e=editor.PresetEditor(copy.deepcopy(setup.pedal.raw))
    slot,block=next((i,b) for i,b in enumerate(e.preset.chain) if b and b.params and isinstance(b.params[0],float))
    e.set_param(slot,0,0.21)
    setup.pedal.raw=e.preset
    return out.native_id(e.preset)


def test_unsaved_source_knob_survives_search_measurement_and_cleanup(setup):
    install_param_setter(setup)
    expected=unsaved_knob(setup)
    job,a=create(setup,chain_mode='fx_loop_only')
    result=out.run(setup.store,job,a)
    assert result['state']=='completed',[(t['id'],t['error']) for t in result['tasks'] if t['error']]
    assert out.native_id(setup.pedal.raw)==expected
    assert not any(c[0]=='save' and c[1]==0 for c in setup.pedal.calls)
    assert a.receipt('source-buffer-repair')['readback_verified']


def test_no_empty_candidate_still_preserves_unsaved_source(setup):
    install_param_setter(setup);expected=unsaved_knob(setup)
    setup.pedal.saved[4]=('Protected',copy.deepcopy(setup.pedal.saved[0][1]))
    job,a=create(setup,chain_mode='fx_loop_only')
    result=out.run(setup.store,job,a)
    assert result['state']=='awaiting_work_slot'
    assert a.receipt('slot-search-exhausted')
    assert a.receipt('recovery')['output_restore']['readback_verified']
    assert out.native_id(setup.pedal.raw)==expected
    assert not setup.renders


def test_custom_named_slot_is_not_disposable_by_contents(setup):
    setup.pedal.saved[4]=('Spare',setup.pedal.saved[4][1])
    original=setup.pedal.import_pgp
    def import_named(path,setlist,slot):
        r=original(path,setlist,slot)
        name=json.loads(open(path,encoding='utf-8').read())['data']['meta']['name']
        setup.pedal.name=name
        setup.pedal.saved[slot]=(name,copy.deepcopy(setup.pedal.raw))
        return r
    setup.pedal.import_pgp=import_named
    job,a=create(setup,chain_mode='fx_loop_only')
    assert out.run(setup.store,job,a)['state']=='awaiting_work_slot'
    assert setup.pedal.saved[4][0]=='Spare'
    assert not a.receipt('work')


def test_verified_firmware_default_profile_does_not_weaken_tone_check(setup):
    from podgoai.preset import l6helix
    blank=copy.deepcopy(setup.pedal.saved[4][1])
    blank.body[6]={98:0,26:0}  # Device-native extension absent in .pgp.
    blank=l6helix.parse_body(blank.body)
    with pytest.raises(ValueError,match='verification'):
        out.register_device_default(blank)
    profile=out.register_device_default(blank,stored_readback_verified=True)
    assert out.blank_template(blank)[1]==out.native_id(blank,True)==profile['clone_id']
    assert out.blank_template()[1]!=profile['clone_id']
    changed=editor.PresetEditor(copy.deepcopy(blank))
    slot,b=next((i,b) for i,b in enumerate(blank.chain) if b and b.params and isinstance(b.params[0],float))
    changed.set_param(slot,0,0.23)
    with pytest.raises(ValueError,match='tone differs'):
        out.register_device_default(changed.preset,stored_readback_verified=True)


def test_unsaved_snapshot_selection_survives_candidate_inspection(setup):
    setup.pedal.set_snapshot(1)
    expected=out.native_id(setup.pedal.raw)
    job,a=create(setup,chain_mode='fx_loop_only')
    result=out.run(setup.store,job,a)
    assert result['state']=='completed',[(t['id'],t['error']) for t in result['tasks'] if t['error']]
    assert out.native_id(setup.pedal.raw)==expected
    assert setup.pedal.status()['snapshot']==1


def test_failed_copy_before_save_recognizes_unchanged_empty_slot(setup):
    def fail(*args):raise RuntimeError('copy did not complete')
    setup.pedal.save_preset=fail
    job,a=create(setup,chain_mode='fx_loop_only')
    result=out.run(setup.store,job,a)
    assert result['state']=='blocked_device'
    assert a.receipt('recovery')['output_restore']['readback_verified']
    assert a.receipt('recovery')['output_cleanup']['readback_verified']
    assert a.receipt('work')['released']
    assert not any(c[0]=='import' for c in setup.pedal.calls)
    assert not setup.renders


def test_copy_equivalence_allows_only_reordering_of_unique_paired_controller_rows(setup):
    a=copy.deepcopy(setup.pedal.raw)
    a.body[4]=[None]*12
    a.body[4][11]=[{0:7,1:{0:11,5:10,6:{29:5}}},{0:2,1:{0:11,5:9,6:{29:1}}}]
    b=copy.deepcopy(a)
    b.body[4][11].reverse()
    assert out.copy_equivalent(a,b)
    assert out.native_id(a,True)!=out.native_id(b,True)
    b.body[4][11][0][1][6][29]=4
    assert not out.copy_equivalent(a,b)
    b=copy.deepcopy(a);b.body[4][11][0][0]=2
    assert not out.copy_equivalent(a,b)


def test_copy_equivalence_never_ignores_snapshot_or_knob_changes(setup):
    a=copy.deepcopy(setup.pedal.raw);b=copy.deepcopy(a)
    e=editor.PresetEditor(b)
    slot,block=next((i,b) for i,b in enumerate(b.chain) if b and b.params and isinstance(b.params[0],float))
    e.set_param(slot,0,0.27)
    assert not out.copy_equivalent(a,e.preset)


def test_cleanup_applied_body_without_save_finalizes_once_then_checks_storage(setup):
    from podgoai.preset.preset import load_pgp
    def lost_ack(path,setlist,slot):
        setup.pedal.calls.append(('import',slot))
        e,_=editor.PresetEditor.from_pgp(load_pgp(path))
        setup.pedal.raw=e.preset
        raise RuntimeError('write ACK lost before saving')
    setup.pedal.import_pgp=lost_ack
    job,a=create(setup,chain_mode='fx_loop_only')
    r=out.run(setup.store,job,a)
    assert r['state']=='completed'
    assert len([c for c in setup.pedal.calls if c[0]=='import'])==1
    assert len([c for c in setup.pedal.calls if c[0]=='save' and c[2]=='New Preset'])==1
    assert a.receipt('recovery')['output_cleanup']['storage_verified']


def test_cleanup_wrong_readback_never_saves_or_reports_success(setup):
    def failed(path,setlist,slot): raise RuntimeError('not applied')
    setup.pedal.import_pgp=failed
    job,a=create(setup,chain_mode='fx_loop_only')
    r=out.run(setup.store,job,a)
    assert r['state']=='recovery_required'
    assert a.receipt('recovery')['output_restore']['readback_verified']
    assert not a.receipt('recovery')['output_cleanup']['readback_verified']
    assert not any(c[0]=='save' and c[2]=='New Preset' for c in setup.pedal.calls)


def test_native_bypass_checks_its_own_snapshot_and_live_led_only(setup):
    from podgoai.preset.editor import FS_GROUPS,FS_TARGET,FST_BLOCK,FST_ENABLED,FST_LEDCOLOR,FS_COLOR_INDEX
    from podgoai.preset.l6helix import parse_body
    before=copy.deepcopy(setup.pedal.raw)
    groups=before.body[3][FS_GROUPS]
    i,j,target=next((i,j,e[FS_TARGET]) for i,g in enumerate(groups) for j,e in enumerate(g or [])
                    if 1 <= e[FS_TARGET][FST_BLOCK] <= 10 and before.chain[e[FS_TARGET][FST_BLOCK]-1])
    slot=target[FST_BLOCK]-1
    e=editor.PresetEditor(copy.deepcopy(before));e.set_bypass(slot,False)
    e.set_snapshot_block_enabled(e.preset.current_snapshot,slot,False)
    actual=e.preset
    actual.body[3][FS_GROUPS][i][j][FS_TARGET][FST_ENABLED]=False
    actual.body[3][FS_GROUPS][i][j][FS_TARGET][FST_LEDCOLOR]=0x080600
    assert out.native_bypass_matches(before,actual,slot,False)
    altered=copy.deepcopy(actual)
    altered.body[3][FS_GROUPS][i][j][FS_COLOR_INDEX]=9
    assert not out.native_bypass_matches(before,altered,slot,False)
    changed=editor.PresetEditor(copy.deepcopy(actual))
    k,b=next((k,b) for k,b in enumerate(actual.chain) if b and b.params and isinstance(b.params[0],float))
    changed.set_param(k,0,0.35)
    assert not out.native_bypass_matches(before,changed.preset,slot,False)


def test_send_override_is_confined_to_owned_wip(setup):
    install_param_setter(setup)
    original=out.native_id(setup.pedal.raw)
    job,a=create(setup,chain_mode='fx_loop_only',send_db=-12.5)
    result=out.run(setup.store,job,a)
    assert result['state']=='completed',[(t['id'],t['error']) for t in result['tasks'] if t['error']]
    assert a.receipt('send-override')['send_db']==-12.5
    assert out.native_id(setup.pedal.raw)==original
    assert a.receipt('work')['released']
    assert not any(c[0]=='save' and c[1]==0 for c in setup.pedal.calls)
    assert [c[2] for c in setup.pedal.calls if c[0]=='param']==['Send']


@pytest.mark.parametrize('value',[True,float('nan'),float('inf'),-61,7])
def test_invalid_send_override_rejected(setup,value):
    with pytest.raises(ValueError):
        create(setup,chain_mode='fx_loop_only',send_db=value)


def test_send_override_requires_fxloop_mode(setup):
    with pytest.raises(ValueError):
        create(setup,send_db=-12)

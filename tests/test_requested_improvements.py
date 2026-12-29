import copy
import numpy as np
import pytest
from types import SimpleNamespace
from test_comparison_spec import _FakePedal,_sample_spec
from podgoai.record.comparison_spec import prepare_comparison,parse_comparison_spec
from podgoai.record.measurement_cache import context_token
from podgoai.record.performance import summarize


def test_names_define_eligibility_before_any_setting_write():
    p=_FakePedal();spec=_sample_spec();spec['work_slot']['name']='WIP another task'
    with pytest.raises(ValueError,match='active preset name'):prepare_comparison(p,spec)
    assert p.writes==[] and p.switches==[]
    p=_FakePedal();spec=_sample_spec();spec['work_slot']['slot']=77
    assert prepare_comparison(p,spec)['ready']  # matching job name, numeric preference irrelevant
    p=_FakePedal();base=p.status
    p.status=lambda:{**base(),'name':'New Preset'}
    assert prepare_comparison(p,_sample_spec())['ready']


def test_normalized_external_context_is_accepted_by_measurement_cache():
    raw=_sample_spec()['external_context'];normalized=parse_comparison_spec(_sample_spec())['external_context']
    assert context_token('',normalized)
    a={**normalized,'unverified_external_fields':['room_monitoring_level']}
    b={**normalized,'unverified_external_fields':[]}
    assert context_token('',a)==context_token('',b)
    assert context_token('',a)!=context_token('',{**a,'amp_settings':{'Master':'12 oclock'}})


def test_unverified_preparation_never_reports_ready():
    p=_FakePedal()
    r=prepare_comparison(p,_sample_spec(),verify=False)
    assert not r['ready'] and not r['verified']


def test_direct_measurement_reads_fresh_state_and_invalidates_drift(tmp_path,monkeypatch):
    from podgoai.record import ab_capture as ab,trials
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    monkeypatch.setattr(trials,'find_trial',lambda *a:None)
    monkeypatch.setattr(trials,'suggest_level',lambda *a:{})
    monkeypatch.setattr(trials,'record_trial',lambda *a:pytest.fail('drifted trial was stored'))
    p=_FakePedal()
    def capture(pedal,dry,rate,incoming,outgoing,tid,snap,refresh,timings,key,external,session,verified):
        if snap==1:pedal.snapshots[1]['chain'][0]['params']['Tone']=.91
        return np.ones(1000)*.1,verified,False
    monkeypatch.setattr(ab,'_cached_render',capture)
    monkeypatch.setattr(ab,'_with_reamp',lambda p,d,r,body,timings:body(d,r,None,None))
    monkeypatch.setattr(ab,'compare_same_di',lambda *a:{'note':None})
    monkeypatch.setattr(ab,'_tone_delta',lambda *a:{'measurement_valid':True})
    result=ab.measure_pair(p,np.ones(1000)*.1,48000,'take',0,1)
    d=result['tone_b_minus_a']
    assert d['measurement_valid'] is False and d['drift_detected']
    assert d['state_validation']['checked'] and d['state_validation']['mode']=='fresh_boundary_readback'


def test_performance_uses_real_trace_schema_and_unions_nested_device_spans():
    report={'elapsed_s':20,'counters':{'render_attempts':5,'new_b_renders':3,'render_cache_hits':4},
            'categories':{'device.command':{'wall_union_s':10}},
            'spans':[{'category':'device.command','start_s':0,'end_s':10},
                     {'category':'device.read_sides','start_s':2,'end_s':5}]}
    result=summarize([report])
    assert result['device_control_s']==10 and result['new_recordings']==5
    old={**report,'spans':[]}
    assert summarize([old])['device_control_s']==10


@pytest.mark.parametrize('level,passed',[(0.,True),(-6.,False)])
def test_real_use_validation_measures_all_inputs_and_preserves_chosen_knobs(monkeypatch,level,passed):
    from podgoai.record.validation_chain import run_validation,require_listening_context
    from podgoai.record import ab_capture as ab,measurement_cache as cache
    p=_FakePedal();spec={**_sample_spec(),'validation_chain':{'enable_slots':[2,3]}}
    d={'comparison_spec':spec,'snapshot_a':0,'snapshot_b':1,'external_token':'rig','target':{'active_rms_db':0.,'tolerance_db':.5}}
    a=SimpleNamespace(pedal=p,d=d,_require_prepared_ready=lambda job:None,check_control=lambda:None,
                      audio_inputs=lambda:iter([(str(i),str(i),np.ones(1000)*.1,48000) for i in range(3)]))
    measured=[]
    def measure(*args,**kwargs):
        measured.append(args[3]);return {'ok':True,'reused_b':True,'tone_b_minus_a':{
            'measurement_valid':True,'active_rms_db':level,'shape_distance':.1,'clip_samples_b':0}}
    monkeypatch.setattr(ab,'measure_pair',measure)
    def batch(pedal,items,sides,sa,sb,token,capture,consume,**kw):
        for item in items:consume(item,capture(item,None,None))
        return []
    monkeypatch.setattr(cache,'planned_batch',batch)
    job={'tasks':[{'kind':'optimize','state':'completed','result':{'passed':True,'kept':{'tone':.34,'level':.54}}}]}
    result=run_validation(a,job)['result']
    assert measured==['0','1','2'] and result['passed']==passed
    assert result['state_b']['chain'][0]['params']['Tone']==.34
    assert result['state_b']['chain'][0]['params']['Level']==.54
    assert result['state_a']['chain'][2]['enabled'] and result['state_b']['chain'][3]['enabled']
    if passed:
        require_listening_context(p,result,0,1,'rig')
        p.snapshots[1]['chain'][0]['params']['Tone']=.9
        with pytest.raises(ValueError,match='differs'):require_listening_context(p,result,0,1,'rig')
    else:
        with pytest.raises(ValueError,match='did not pass'):require_listening_context(p,result,0,1,'rig')


def test_real_use_phase_is_required_before_review_and_failed_phase_blocks_candidate():
    from podgoai.record.experiments import plan,DeviceAdapter
    d={'tc':'tc1','purpose':'optimize','comparison_spec':{'validation_chain':{'enable_slots':[2,3]}},'save_wip':False}
    tasks=plan(d);kinds=[t['kind'] for t in tasks]
    assert kinds.index('optimize')<kinds.index('validate_chain')<kinds.index('review')
    a=DeviceAdapter.__new__(DeviceAdapter);a.d=d
    job={'tasks':[{'kind':'optimize','state':'completed','result':{'passed':True}},
                  {'kind':'validate_chain','state':'completed','result':{'passed':False}}]}
    result=a.review(None,job)
    assert result['result']['candidate'] is None and not result['wait_for_listen']


def test_loss_threshold_units_are_explicit_and_not_audibility_claims():
    from podgoai.record.optimize import LevelShapeObjective
    result=LevelShapeObjective({'active_rms_db':0.}).evaluate({'clips':[
        {'active_rms_db':0.,'shape_distance':.01,'clip_samples':0,'measurement_valid':True}]})
    assert result['loss_unit']=='dB_weighted_MAE'
    assert result['perceptual_validation']=='not established by this score'


def test_one_call_creates_missing_snapshot_and_is_idempotent():
    class P(_FakePedal):
        def __init__(self):super().__init__();self.valid={0:True,1:False};self.copies=[]
        def status(self):
            return {**super().status(),'snapshots':[{'index':k,'valid':v} for k,v in self.valid.items()]}
        def set_snapshot(self,i):
            if not self.valid[i]:raise ValueError('invalid snapshot')
            return super().set_snapshot(i)
        def copy_snapshot(self,i):self.clip=copy.deepcopy(self.snapshots[i]);self.copies.append(i)
        def paste_snapshot(self,i):self.snapshots[i]=copy.deepcopy(self.clip);self.valid[i]=True
    p=P();spec=_sample_spec()
    plan=prepare_comparison(p,spec,dry_run=True)
    assert not plan['ready'] and plan['missing_snapshots']==[1] and not p.copies
    result=prepare_comparison(p,spec)
    assert result['ready'] and p.valid[1] and p.copies==[0]
    repeat=prepare_comparison(p,spec)
    assert repeat['already_ready'] and repeat['usb_writes']==0 and p.copies==[0]


def test_essential_desktop_notices_only_and_skip_measurement_active(monkeypatch):
    from podgoai.record import experiment_service as service
    monkeypatch.setattr(service, "_last_notice", {})
    calls=[]
    monkeypatch.setattr(service.os,'name','nt')
    monkeypatch.setattr('podgoai.win_notice.show_notice',
                        lambda message,title='POD Go',**kw: calls.append((message,title)) or True)
    service.desktop_notification({'kind':'measurement_active','job_id':'ignored'})
    service.desktop_notification({'kind':'completed','job_id':'ignored'})
    assert calls==[]
    service.desktop_notification({'kind':'recovery_required','job_id':'job'})
    assert len(calls)==1 and 'recovery' in calls[0][0].lower()


def test_durable_adapter_accepts_default_name_without_numeric_slot_binding():
    from podgoai.record.experiments import DeviceAdapter
    from podgoai.record.optimize import check_chain
    from test_optimize import _side
    p=_FakePedal();base=p.status;p.status=lambda:{**base(),'name':'New Preset'}
    a=DeviceAdapter(p,None,'job',{'tc':'tc1','work_slot':'32D'})
    assert a.state()['name']=='New Preset'
    assert check_chain(_side('New Preset',False),_side('New Preset',True),.1) is None

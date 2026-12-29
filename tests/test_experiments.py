from podgoai.analyze.modal_level import window_stats
from podgoai.analyze.event_level import MODEL as EVENT_MODEL
import copy
import threading
import numpy as np
import pytest
from podgoai.record.experiments import DeviceAdapter, validate, plan, run_job
from podgoai.record.experiment_service import ExperimentService
from podgoai.record.jobs import JobStore
from podgoai.record import ab_capture as ab


class Pedal:
    def __init__(self):
        self.snap=1; self.tone=.5; self.saved=0; self.writes=[]
    def status(self):
        chain=[{'slot':i,'empty':True} for i in range(10)]
        chain[1]={'slot':1,'empty':False,'enabled':self.snap==1,'model':'HD2_DistScream808Mono',
                  'model_id':93,'params':{'Gain':.2,'Tone':self.tone,'Level':.33}}
        chain[4]={'slot':4,'empty':False,'enabled':True,'model':'HD2_FXLoopMono1',
                  'model_id':119,'params':{'Send':0.,'Return':0.,'Mix':1.}}
        return {'name':'WIP 01A','slot_label':'01C','setlist':1,'slot':2,
                'snapshot':self.snap,'chain':chain}
    def set_snapshot(self,index): self.snap=index
    def set_param(self,slot,name,value):
        self.writes.append((slot,name,value))
        if name=='Tone': self.tone=value
    def set_params_many(self, updates):
        for u in updates: self.set_param(u['slot'],u['param'],u['value'])
        return {'requested_state_verified':True}
    def save_preset(self):
        self.saved+=1; self.stored_tone=self.tone; return {'ok':True,'saved':True,'slot_label':'01C'}
    def recall(self,setlist,slot):
        self.tone=self.stored_tone
        return self.status()


def definition(tc='tc2'):
    return validate({'tc':tc,'takes':['one','two'],'external_token':'fixed-tonex',
        'work_slot':'01C','slot':1,'candidates':[{'Tone':.55},{'Tone':.6}],
        'target':{'active_rms_db':0,'tolerance_db':.5},'save_wip':True})


def measurement(*a,**k):
    return {'ok':True,'tone_b_minus_a':{'event_level':{'valid':True,'model':EVENT_MODEL,'attack_common_sustain_db':0.},'a_mode_level':window_stats(np.ones(100)*.1,np.ones(100)*.1,1000),'active_rms_db':0.,'shape_distance':.1,
        'shape_delta':[.1]*10,'measurement_valid':True,'clip_samples_b':0,'bands':{},
        'sustain_transfer':{'valid':True,'comparisons':{'high_low':{'reduction_pct':20.}}}},
        'note':{'decay_slope_db_per_s':{'b_minus_a':1.}}}


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(ab,'_with_reamp',lambda pedal,di,rate,body:body(di,rate,{},{}))
    monkeypatch.setattr(ab,'load_di',lambda id: ({},np.ones(100,dtype=np.float32)*(.1 if id=='one' else .15),48000))
    monkeypatch.setattr(ab,'measure_pair',measurement)
    monkeypatch.setattr(DeviceAdapter,'preflight',lambda *a:{'result':{'route_verified_for_this_run':True}})


def test_tc2_runs_rounds_and_saves_once_before_listening(tmp_path,inputs):
    s=JobStore(tmp_path/'jobs.sqlite'); d=definition(); s.create('job',d,plan(d)); p=Pedal()
    adapter=DeviceAdapter(p,s,'job',d)
    result=run_job(s,'job',adapter)
    assert result['state']=='awaiting_listen'
    assert p.saved==3
    assert len(s.events())==1
    # Viewing/listening state must not execute any completed task again.
    run_job(s,'job',adapter)
    assert p.saved==3
    s.close()


def test_restart_mid_round_skips_completed_input(tmp_path,inputs,monkeypatch):
    path=tmp_path/'jobs.sqlite'; s=JobStore(path); d=definition(); d['candidates']=d['candidates'][:1]
    s.create('job',d,plan(d)); p=Pedal(); calls=[]; fail=[True]
    def sometimes(*a,**k):
        calls.append(a[3])
        if len(calls)==2 and fail[0]: fail[0]=False; raise RuntimeError('disconnect')
        return measurement()
    monkeypatch.setattr(ab,'measure_pair',sometimes)
    assert run_job(s,'job',DeviceAdapter(p,s,'job',d))['state']=='interrupted'
    s.close(); s=JobStore(path); s.recover()
    assert run_job(s,'job',DeviceAdapter(p,s,'job',d))['state']=='awaiting_listen'
    assert len(calls)==3
    assert calls[0]!=calls[1] and calls[1]==calls[2]
    assert p.saved==1
    s.close()


def test_unknown_save_blocks_reissue(tmp_path,inputs):
    s=JobStore(tmp_path/'jobs.sqlite'); d=definition(); s.create('job',d,plan(d)); p=Pedal()
    def failed_save(): p.saved+=1; raise RuntimeError('unknown write result')
    p.save_preset=failed_save
    assert run_job(s,'job',DeviceAdapter(p,s,'job',d))['state']=='interrupted'
    s.recover(); run_job(s,'job',DeviceAdapter(p,s,'job',d))
    assert p.saved==1
    s.close()


def test_tc3_condition_ids_and_input_headroom(inputs):
    d=definition('tc3'); d['input_db']=[-6,0,6]
    adapter=DeviceAdapter(None,None,'job',d)
    variants=list(adapter.inputs())
    assert len(variants)==6
    assert len({x['take_id'] for x in variants if x['parent']=='one'})==3
    assert variants[2]['di'][0]==pytest.approx(.1*10**(6/20))
    d['input_db']=[24]
    with pytest.raises(ValueError,match='clips'): list(adapter.inputs())


def test_missing_transfer_never_passes_sustain_even_with_held_note(tmp_path,inputs,monkeypatch):
    measured = measurement()
    del measured['tone_b_minus_a']['sustain_transfer']
    monkeypatch.setattr(ab,'measure_pair',lambda *a,**k: measured)
    d=definition(); d['save_wip']=False; s=JobStore(tmp_path/'jobs.sqlite'); s.create('job',d,plan(d)); p=Pedal()
    result=run_job(s,'job',DeviceAdapter(p,s,'job',d))
    assert result['state']=='completed'
    assert result['tasks'][-1]['result']['candidate'] is None
    assert p.tone==.5
    s.close()


def test_audio_guard_blocks_before_session(tmp_path):
    calls=[]
    def guard(): raise RuntimeError('audio review missing')
    service=ExperimentService(lambda:calls.append('USB'),threading.Lock(),threading.Lock(),
        lambda v:True,lambda:None,guard,notifier=lambda e:None,path=tmp_path/'jobs.sqlite')
    result=service.start(definition())
    assert result['state']=='blocked_audio_review'
    assert calls==[]


def test_invalid_candidate_plan_is_rejected():
    d=definition(); d['candidates']=[{'Tone':.5},{'Level':.3}]
    with pytest.raises(ValueError): validate(d)


def test_tc1_requires_an_explicit_fixed_gain():
    base={'tc':'tc1','purpose':'calibration','takes':['one'],'work_slot':'02B',
          'external_token':'fixed'}
    with pytest.raises(ValueError,match='explicit fixed_gain'):
        validate(base)
    for bad in (True, float('nan'), -0.01, 1.01):
        with pytest.raises(ValueError,match='explicit fixed_gain'):
            validate({**base,'fixed_gain':bad})
    checked=validate({**base,'fixed_gain':.37})
    assert checked['fixed_gain']==pytest.approx(.37)
    assert checked['job']['profile']['fixed']['Gain']==pytest.approx(.37)


def test_tc1_gain_mismatch_fails_before_parameter_writes_or_capture():
    d=validate({'tc':'tc1','purpose':'calibration','takes':['one'],
                'external_token':'fixed','work_slot':'01C','fixed_gain':.37})
    pedal=Pedal()
    adapter=DeviceAdapter(pedal,None,'gain-check',d)
    with pytest.raises(ValueError,match='Gain'):
        adapter.prepare(None,None)
    assert pedal.writes==[]


def test_service_recovery_runs_without_llm_polling(tmp_path, inputs):
    path=tmp_path/'jobs.sqlite'; s=JobStore(path); d=definition(); d['save_wip']=False
    s.create('durable',d,plan(d)); s.close()
    p=Pedal(); done=threading.Event(); notifications=[]
    service=ExperimentService(lambda:p,threading.Lock(),threading.Lock(),lambda v:True,
        lambda:None,lambda:None,notifier=lambda e:(notifications.append(e),done.set()),path=path)
    service.recover()
    assert done.wait(5)
    assert service.status('durable')['state']=='awaiting_listen'
    assert notifications[-1]['kind']=='awaiting_listen'
    before=list(p.writes)
    assert service.start(d,'durable')['state']=='awaiting_listen'
    assert p.writes==before


def test_tc1_adapter_uses_optimizer_and_full_round_save(tmp_path, inputs,monkeypatch):
    from podgoai.record import optimize
    d=validate({'tc':'tc1','takes':['one','two'],'external_token':'fixed',
                'work_slot':'01C','save_wip':True,'fixed_gain':.2,'target_confirmed':True,
                'target':{'feature_ranges':{'crest_db':[-1,1]}}})
    s=JobStore(tmp_path/'jobs.sqlite'); s.create('job',d,plan(d)); p=Pedal()
    def optimize_fake(pedal,takes,**kw):
        kw['round_hook'](.5,.33,[{'id':x['take_id'],'event_level':{'valid':True,'model':EVENT_MODEL,'attack_common_sustain_db':0.},'a_mode_level':window_stats(np.ones(100)*.1,np.ones(100)*.1,1000),'active_rms_db':0.,'clip_samples':0,'shape_distance':.1,'crest_db':0.,'measurement_valid':True} for x in takes])
        return {'ok':True,'state':'completed','passed':True,'kept':{'tone':.5,'level':.33}}
    monkeypatch.setattr(optimize,'execute_optimize',optimize_fake)
    assert run_job(s,'job',DeviceAdapter(p,s,'job',d))['state']=='awaiting_listen'
    assert p.saved==1
    s.close()


def test_undelivered_notification_retries_and_receipt_reconciliation(tmp_path):
    path=tmp_path/'jobs.sqlite'; s=JobStore(path); d=definition(); s.create('job',d,plan(d))
    s.event('job','awaiting_listen',{'job_id':'job'})
    s.write_receipt('receipt','job','pending',{'slot':'01C'})
    s.close(); calls=[]
    service=ExperimentService(lambda:None,threading.Lock(),threading.Lock(),lambda v:True,
        lambda:None,lambda:None,notifier=lambda e:calls.append(e),path=path)
    service.deliver_notifications(); service.deliver_notifications()
    assert len(calls)==1
    with pytest.raises(ValueError): service.reconcile_save('job','receipt',True,'')
    assert service.reconcile_save('job','receipt',True,'stored slot verified')['ok']
    assert service.status('job')['receipts'][0]['state']=='saved'


def test_pause_at_measurement_boundary_preserves_resume_state(tmp_path,inputs,monkeypatch):
    s=JobStore(tmp_path/'jobs.sqlite'); d=definition(); d['save_wip']=False
    s.create('job',d,plan(d)); p=Pedal(); calls=[]
    def pause(*a,**k):
        calls.append(a[3]); s.control('job','paused'); return measurement()
    monkeypatch.setattr(ab,'measure_pair',pause)
    assert run_job(s,'job',DeviceAdapter(p,s,'job',d))['state']=='paused'
    assert len(calls)==1
    monkeypatch.setattr(ab,'measure_pair',measurement)
    s.control('job','ready')
    assert run_job(s,'job',DeviceAdapter(p,s,'job',d))['state']=='awaiting_listen'
    s.close()


@pytest.mark.parametrize('short',[False,True])
def test_tc3_can_probe_all_input_montage_without_claiming_full_validation(short):
    from podgoai.record.comparison_spec import legacy_job
    legacy={'tc':'tc3','use_short_clips':short,'slot':1,'candidates':[{'Tone':.5}]}
    adapter=object.__new__(DeviceAdapter);adapter.d={**legacy,'job':legacy_job(legacy)}
    seen=[]
    adapter.measure_round=lambda *args,**kwargs:seen.append(kwargs) or {'result':{}}
    adapter.round({'id':'round-0'}, {})
    assert bool(seen[0].get('short',False)) is short


def test_short_clip_flag_rejects_non_boolean_before_audio():
    with pytest.raises(ValueError,match='use_short_clips must be boolean'):
        validate({'tc':'tc3','use_short_clips':'yes'})

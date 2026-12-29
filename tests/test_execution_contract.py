import numpy as np
import pytest
from podgoai.record import ab_capture as ab
from podgoai.record.render_budget import RenderBudget,RenderLimit,CURRENT
from podgoai.record.experiments import validate
from podgoai.analyze.alignment import residual_delay
from podgoai.record.reamp import _Playback


def test_dispatch_reserves_before_audio_and_includes_validation(monkeypatch):
    monkeypatch.setattr(ab,'_cache_file',lambda *a:None)
    monkeypatch.setattr(ab,'_load_cached_tone',lambda *a:None)
    monkeypatch.setattr(ab,'_store_cached_tone',lambda *a:None)
    calls=[]
    monkeypatch.setattr(ab,'reamp_di',lambda *a:calls.append(True) or np.ones(10))
    class P:
        def set_snapshot(self,x): pass
    budget=RenderBudget({'max_new_b_renders':1,'max_new_renders':2})
    token=CURRENT.set(budget)
    try:
        for key in ('render_a_s','render_b_s'):
            ab._cached_render(P(),np.ones(10),48000,{'index':1},{'index':2},'x',0,False,{},key,verified_preset={})
        budget.phase='validation'
        with pytest.raises(RenderLimit):
            ab._cached_render(P(),np.ones(10),48000,{'index':1},{'index':2},'x',1,False,{},'render_b_s',verified_preset={})
        assert len(calls)==2
        restored=RenderBudget({'max_new_b_renders':1,'max_new_renders':2},budget.report())
        with pytest.raises(RenderLimit): restored.reserve('a')
    finally: CURRENT.reset(token)


def test_same_take_id_with_changed_di_cannot_hit_old_render(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    calls=[]
    class P:
        snap=0
        def set_snapshot(self,x): self.snap=x
        def status(self): return {'snapshot':self.snap,'chain':[{'model':'Amp','params':{'Gain':self.snap}}]}
        def read_input_source(self): return {'source':'Guitar'}
        def set_input_source(self,x): pass
    monkeypatch.setattr(ab,'_reamp_route',lambda:({'index':1},{'index':2}))
    monkeypatch.setattr(ab.time,'sleep',lambda *a:None)
    monkeypatch.setattr(ab,'reamp_di',lambda dry,*a:calls.append(True) or np.copy(dry))
    dry=np.random.default_rng(0).normal(0,.1,5000).astype('float32')
    p=P()
    ab.measure_pair(p,dry,48000,'same-id',0,1,external_token='tonex1')
    assert len(calls)==2
    ab.measure_pair(p,dry,48000,'same-id',0,1,external_token='tonex1')
    assert len(calls)==2
    ab.measure_pair(p,dry*.7,48000,'same-id',0,1,external_token='tonex1')
    assert len(calls)==4
    ab.measure_pair(p,dry*.7,48000,'same-id',0,1,external_token='tonex2')
    assert len(calls)==6


def test_signal_residual_delay_and_ambiguous_noise():
    env=np.random.default_rng(1).uniform(.01,.8,500)
    dry=np.repeat(env,48)*np.sin(np.arange(24000)*.6)
    delayed=np.pad(dry,(144,0))[:len(dry)]
    result=residual_delay(dry,delayed,48000)
    assert result['verified'] and result['lag_ms']==pytest.approx(3)
    assert not residual_delay(np.ones(24000),np.ones(24000),48000)['verified']


def test_playback_refuses_padded_truncation():
    playback=_Playback(np.ones(100),48000)
    playback.cursor['rec']=10
    with pytest.raises(RuntimeError,match='truncated'): playback.result(0)


def test_job_requires_explicit_user_inputs_instead_of_bundled_profile():
    with pytest.raises(ValueError, match='bundled project profiles'):
        validate({'profile':'example-profile','external_token':'fixed'})
    base={'tc':'tc1','purpose':'calibration','takes':['take-a'],
          'work_slot':'02B','fixed_gain':.2,'external_token':'user-selected-context'}
    assert validate(base)['takes']==['take-a']
    for missing in ('takes','work_slot','fixed_gain'):
        incomplete=dict(base)
        incomplete.pop(missing)
        with pytest.raises(ValueError):
            validate(incomplete)


def test_adaptive_model_shrinks_on_bad_prediction(tmp_path,monkeypatch):
    from podgoai.record.jacobian import search_jacobian
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    def plant(tone,level):
        crest=10*(tone-.5)+(1 if tone<.5 else 0)
        return {'new_b_renders':1,'clips':[{'id':'x','active_rms_db':-.45,
            'shape_delta':[.2]*10,'shape_distance':.2,'clip_samples':0,'crest_db':crest}]}
    result=search_jacobian(.5,.5,plant,{'max_iterations':20,'max_model_updates':2},
        chain_digest='nonlinear',external_token='x',di_ids=['x'],
        target={'feature_ranges':{'crest_db':[-1,-.5]}})
    assert len(result['model_updates'])>=2
    assert result['model_updates'][-1]['radius']<.05
    assert result['best'] is None
    assert result['error']=='local_model_or_constraints_unresolved'


def test_failed_restoration_preserves_expected_values(tmp_path,monkeypatch):
    from test_optimize import Pedal,_bundle,_audio
    from podgoai.record.optimize import execute_optimize
    p=Pedal(); p.break_restore=False
    normal=p.set_param
    def set_param(*a):
        if p.break_restore: raise RuntimeError('restore transport failed')
        return normal(*a)
    p.set_param=set_param
    def fail(*a,**k): p.break_restore=True; raise RuntimeError('render failed')
    result=execute_optimize(p,_audio(),fixed_gain=.1,opener=lambda p:_bundle(),closer=lambda b:None,measure=fail)
    assert result['state']=='recovery_required'
    assert result['recovery']['expected']=={'tone':.5,'level':.5}
    assert not result['recovery']['verified']
    assert 'restore transport' in result['recovery']['errors'][0]


def test_short_preflight_requires_observed_stream_rate(tmp_path,monkeypatch):
    from podgoai.record.experiments import DeviceAdapter
    from test_experiments import definition,Pedal,measurement
    from podgoai.record.jobs import JobStore
    s=JobStore(tmp_path/'jobs.sqlite'); d=definition(); s.create('j',d,[])
    adapter=DeviceAdapter(Pedal(),s,'j',d)
    monkeypatch.setattr(adapter,'inputs',lambda:iter([{'di':np.ones(100)*.1,'samplerate':48000,'take_id':'t'}]))
    monkeypatch.setattr(ab,'measure_pair',lambda *a,**k:measurement())
    with pytest.raises(RuntimeError,match='route validation failed'): adapter.preflight({}, {'tasks':[{'kind':'prepare','state':'completed','result':{'ready':True}}]})
    m=measurement(); m['timings']={'actual_stream_rate':48000}; m['tone_b_minus_a']['alignment']={'a':{'verified':True}}
    monkeypatch.setattr(ab,'measure_pair',lambda *a,**k:m)
    assert adapter.preflight({}, {'tasks':[{'kind':'prepare','state':'completed','result':{'ready':True}}]})['result']['route_verified_for_this_run']
    s.close()


def test_save_ack_without_matching_reload_remains_uncertain(tmp_path,monkeypatch):
    from podgoai.record.experiments import DeviceAdapter,plan,run_job
    from podgoai.record.jobs import JobStore
    from test_experiments import definition,Pedal,measurement
    d=definition(); d['candidates']=d['candidates'][:1]
    s=JobStore(tmp_path/'jobs.sqlite'); s.create('j',d,plan(d)); p=Pedal()
    monkeypatch.setattr(DeviceAdapter,'inputs',lambda self:iter([{'take_id':'x','di':np.ones(100)*.1,
                         'samplerate':48000,'sha256':'input','parent':'x','input_db':0}]))
    monkeypatch.setattr(DeviceAdapter,'preflight',lambda *a:{'result':{}})
    monkeypatch.setattr(ab,'measure_pair',lambda *a,**k:measurement())
    monkeypatch.setattr(ab,'_with_reamp',lambda pedal,di,rate,body:body(di,rate,{},{}))
    def stale_recall(*a): p.tone=.5; return p.status()
    p.recall=stale_recall
    result=run_job(s,'j',DeviceAdapter(p,s,'j',d))
    assert result['state']=='interrupted'
    assert s.db.execute("SELECT count(*) FROM receipts WHERE state='pending'").fetchone()[0]==1
    assert p.saved==1
    run_job(s,'j',DeviceAdapter(p,s,'j',d))
    assert p.saved==1
    s.close()


def test_wrong_opened_rate_stops_before_playback(monkeypatch):
    import sys,types
    from podgoai.record.reamp import reamp_di
    calls=[]
    class Stream:
        samplerate=44100
        def __init__(self,**k): calls.append('open')
        def start(self): calls.append('start')
        def close(self): calls.append('close')
    monkeypatch.setitem(sys.modules,'sounddevice',types.SimpleNamespace(Stream=Stream))
    with pytest.raises(RuntimeError,match='stream rate'):
        reamp_di(np.ones(100),48000,1,2)
    assert calls==['open','close']


def test_route_check_never_schedules_tone_search_or_whole_takes():
    from podgoai.record.experiments import plan
    d=validate({'tc':'tc1','purpose':'route_check','takes':['take-a'],'work_slot':'02B',
                'fixed_gain':.2,'external_token':'route-only-unverified'})
    assert [t['kind'] for t in plan(d)]==['prepare','preflight','review']


def test_invalid_target_and_external_context_fail_before_device():
    with pytest.raises(ValueError,match='unsupported feature'):
        validate({'tc':'tc1','takes':['x'],'work_slot':'02B','external_token':'fixed','fixed_gain':.2,'target_confirmed':True,
                  'target':{'feature_ranges':{'made_up':[-1,1]}}})
    with pytest.raises(ValueError,match='external_token'):
        validate({'tc':'tc1','purpose':'calibration','takes':['x'],'work_slot':'02B',
                  'fixed_gain':.2,'external_token':'   '})


def test_residual_correction_uses_tail_and_rechecks_alignment():
    from podgoai.analyze import compare_same_di
    rate=48000
    envelope=np.random.default_rng(51).uniform(.01,.8,700)
    dry=np.repeat(envelope,48)*np.sin(np.arange(33600)*.13)
    tone=np.pad(dry,(1536,4800))
    measured=compare_same_di(tone,tone.copy(),dry,rate)
    alignment=measured['alignment']
    assert alignment['before']['a']['lag_ms']==pytest.approx(32)
    assert alignment['correction_applied'] and alignment['verified']
    assert abs(alignment['a']['lag_ms'])<=2
    assert measured['tone_b_minus_a']['measurement_valid']
    assert measured['tone_b_minus_a']['active_rms_db']==pytest.approx(0,abs=.01)


def test_user_can_choose_level_shape_with_diagnostic_features():
    d=validate({'tc':'tc1','takes':['take-a'],'work_slot':'02B','fixed_gain':.2,
                'purpose':'optimize','external_token':'user-selected-context',
                'objective_mode':'level_shape','target_confirmed':True,
                'target':{'active_rms_db':0.0,'feature_ranges':{}}})
    assert d['target']['feature_ranges']=={}
    assert d['target']['active_rms_db']==0.0

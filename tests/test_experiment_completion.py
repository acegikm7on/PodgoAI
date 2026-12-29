from podgoai.analyze.event_level import MODEL as EVENT_MODEL
import copy
from types import SimpleNamespace
import pytest
from test_optimize import Pedal, _audio
from podgoai.record import ab_capture as ab
from podgoai.record.experiments import validate, plan, run_job, DeviceAdapter
from podgoai.record.jobs import JobStore
from podgoai.analyze import MEASUREMENT_VERSION


class StoredPedal(Pedal):
    def __init__(self):
        super().__init__('WIP 01A')
        self.gain=.2; self.level=.33; self.snap=1
        self.saved=0; self.stored=None
    def status(self):
        state=super().status()
        blocks={b['slot']:b for b in state['chain']}
        state['chain']=[blocks.get(i,{'slot':i,'empty':True}) for i in range(10)]
        return state | {'setlist':1,'slot':2,'slot_label':'01C',
                                  'input':{'source':self.input},'output':{'gain':0.}}
    def save_preset(self):
        self.saved+=1
        self.stored=(self.tone,self.level,self.gain,self.snap)
        return {'ok':True,'saved':True,'slot_label':'01C'}
    def recall(self,setlist,slot):
        assert (setlist,slot)==(1,2)
        self.tone,self.level,self.gain,self.snap=self.stored
        return self.status()


@pytest.mark.parametrize('full_failure',[False,True])
@pytest.mark.parametrize('short_clips',[True,False])
def test_real_optimizer_to_verified_wip_save_without_hardware(tmp_path,monkeypatch,full_failure,short_clips):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    p=StoredPedal(); calls=[]
    audio=_audio()[0]
    monkeypatch.setattr(ab,'load_di',lambda tid:({'id':tid},audio['di'],audio['samplerate']))
    def measure(pedal,di,take_rate,tid,*args,**kwargs):
        calls.append(tid)
        rms=-.45+10*(p.level-.37)
        if full_failure and tid in ('one', 'two', 'three'):
            rms=2.
        shape=[p.tone-.45]*10
        power_b = 10 ** (rms / 10)
        a_mode = {'version': 1, 'valid': True, 'bin_db': 0.5, 'bins': [{'index': -10, 'count': 10, 'a_power_sum': 10., 'b_power_sum': power_b * 10.}]}
        return {'ok':True,'reused_b':False,'tone_b_minus_a':{
            'measurement_version':MEASUREMENT_VERSION,'measurement_valid':True,
            'active_rms_db':rms,'shape_delta':shape,'shape_distance':sum(map(abs,shape))/10,
            'event_level':{'valid':True,'model':EVENT_MODEL,'attack_common_sustain_db':rms},'a_mode_level':a_mode,
            'clip_samples_b':0,'bands':{}},'timings':{}}
    monkeypatch.setattr(ab,'measure_pair',measure)
    monkeypatch.setattr(ab, '_reamp_route', lambda: ({'index': 4}, {'index': 5}))
    monkeypatch.setattr(ab,'open_isolated_reamp_session',lambda pedal:SimpleNamespace(
        session=None,rate=1000,snapshot=p.snap,source=p.input))
    def close(bundle): p.set_snapshot(bundle.snapshot);p.set_input_source(bundle.source)
    monkeypatch.setattr(ab,'close_reamp_session',close)
    monkeypatch.setattr(DeviceAdapter,'preflight',lambda *args:{'result':{'route_verified_for_this_run':True}})
    definition=validate({'tc':'tc1','takes':['one','two','three'],'work_slot':'01C',
        'external_token':'fixed-test','fixed_gain':.2,'objective_mode':'level_shape',
        'target_confirmed':True,'save_wip':True,'use_short_clips':short_clips,
        'target':{'active_rms_db':-.45,'tolerance_db':.5},
        'budgets':{'max_new_b_renders':40,'max_new_renders':60,'max_iterations':16}})
    store=JobStore(tmp_path/'job.sqlite');store.create('completion',definition,plan(definition))
    result=run_job(store,'completion',DeviceAdapter(p,store,'completion',definition))
    optimized=next(t['result'] for t in result['tasks'] if t['kind']=='optimize')
    assert optimized is not None, [(t['id'],t.get('error'),t.get('result')) for t in result['tasks'] if t.get('error')]
    assert 'full' in optimized, optimized
    if short_clips or not full_failure: assert len(optimized['full'])==3
    assert {'one','two','three'} <= set(calls)
    assert p.gain==pytest.approx(.2)
    if full_failure:
        assert not optimized['passed'] and p.saved==0
        assert p.tone==pytest.approx(.5) and p.level==pytest.approx(.33)
    else:
        assert optimized['passed'] and result['state']=='awaiting_listen'
        assert p.saved==1 and p.stored[:2]==pytest.approx((optimized['kept']['tone'],optimized['kept']['level']))
        receipts=store.db.execute("SELECT state,payload FROM receipts WHERE job_id='completion'").fetchall()
        assert len(receipts)==1 and receipts[0]['state']=='saved'
        assert 'readback_verified' in receipts[0]['payload']
        count=len(calls)
        run_job(store,'completion',DeviceAdapter(p,store,'completion',definition))
        assert p.saved==1 and len(calls)==count
    store.close()


def test_local_steps_can_approach_a_target_outside_first_radius(tmp_path,monkeypatch):
    from podgoai.record.jacobian import search_jacobian
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    measured=[]
    def plant(tone,level):
        measured.append((tone,level))
        shape=[tone-.5]*10
        return {'new_b_renders':1,'clips':[{'id':'x','active_rms_db':-.45+(level-.4)*20,
            'shape_delta':shape,'shape_distance':abs(tone-.5),'clip_samples':0,'measurement_valid':True}]}
    result=search_jacobian(.5,.25,plant,{'max_iterations':40,'max_new_b_renders':40,'max_model_updates':4},
        chain_digest='far-target',external_token='fixed',di_ids=['x'])
    assert result['best'] is not None
    assert result['best']['feasible']
    assert len(result['model_updates'])>1
    assert all(u['radius']<=.05 for u in result['model_updates'])


def test_review_never_saves_failed_full_validation_restored_start():
    definition={'tc':'tc1','purpose':'optimize','fixed_gain':.2,'save_wip':True,'takes':['one','two','three']}
    adapter=DeviceAdapter(None,None,'failed',definition)
    def forbidden(*args,**kwargs):
        pytest.fail('failed full validation must not save even restored starting values')
    adapter.saved_round=forbidden
    failed={'passed':False,'kept':{'tone':.5,'level':.33},'assessment':{
        'diagnostics':[{'clips':[{'id':tid,'active_rms_db':2.} for tid in definition['takes']]}]}}
    result=adapter.review({}, {'tasks':[{'kind':'optimize','state':'completed','result':failed}]})
    assert result['result']['candidate'] is None
    assert result['result']['reason']=='constraints_not_met'
    assert not result['wait_for_listen']


def test_full_take_search_hook_saves_only_passing_complete_rows(tmp_path,monkeypatch):
    from podgoai.record import optimize
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    p=StoredPedal()
    d=validate({'tc':'tc1','takes':['one','two','three'],'work_slot':'01C',
        'external_token':'fixed-test','fixed_gain':.2,'objective_mode':'level_shape',
        'target_confirmed':True,'save_wip':True,'use_short_clips':False,
        'target':{'active_rms_db':-.45,'tolerance_db':.5}})
    store=JobStore(tmp_path/'hook.sqlite');store.create('hook',d,plan(d))
    adapter=DeviceAdapter(p,store,'hook',d)
    original=p.status()
    job={'tasks':[{'kind':'prepare','state':'completed','result':{'state':original,'ready':True}}]}
    monkeypatch.setattr(ab,'load_di',lambda tid:({},[.1,.2],48000))
    saved=[];adapter.saved_round=lambda *args,**kwargs:saved.append(args)
    def run(*args,round_hook,**kwargs):
        def rows(rms):
            power_b = 10 ** (rms / 10)
            a_mode = {'version': 1, 'valid': True, 'bin_db': 0.5, 'bins': [{'index': -10, 'count': 10, 'a_power_sum': 10., 'b_power_sum': power_b * 10.}]}
            return [{'id':tid,'active_rms_db':rms,'clip_samples':0,
                'measurement_valid':True,'shape_distance':.1,'event_level':{'valid':True,'model':EVENT_MODEL,'attack_common_sustain_db':rms},'a_mode_level':a_mode} for tid in d['takes']]
        round_hook(.5,.33,rows(2.))
        assert not saved
        round_hook(.5,.37,rows(-.45))
        assert len(saved)==1
        return {'ok':True,'passed':True,'state':'completed'}
    monkeypatch.setattr(optimize,'execute_optimize',run)
    adapter.optimize({},job)
    store.close()

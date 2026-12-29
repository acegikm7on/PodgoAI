import copy
import json
import threading
from types import SimpleNamespace
import numpy as np
import pytest
from podgoai.record import ab_capture as ab, trials
from podgoai.record.measurement_cache import context_token,plan_pair,planned_batch,request_key,load_render
from podgoai.record.experiments import validate,DeviceAdapter
from podgoai.record.experiment_service import ExperimentService
from podgoai.analyze import MEASUREMENT_VERSION


def sides():
    off={'input':{},'chain':[{'slot':1,'model':'808','enabled':False,'params':{'Tone':.34,'Level':.54}}]}
    on=copy.deepcopy(off);on['chain'][0]['enabled']=True
    return off,on


@pytest.fixture
def cache(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    return tmp_path


def store(dry,pair,token='rig',suffix=''):
    identity=ab.input_identity(dry,48000,'take',token+suffix)
    key=json.dumps(identity,sort_keys=True)
    for snap,preset in enumerate(pair):
        ab._store_cached_tone(ab._cache_file('take',snap,ab.audible_digest(preset,key)),dry,48000,preset,identity)


def test_context_excludes_job_labels_but_preserves_every_physical_revision():
    physical={'rig_id':'podgo-plus-external','revision':1,'settings':{'amp':'clean'}}
    a=context_token('run-one',physical);b=context_token('run-two',dict(reversed(list(physical.items()))))
    assert a==b
    assert a!=context_token('',{**physical,'revision':2})
    assert context_token('legacy-rig')=='legacy-rig'
    with pytest.raises(ValueError):context_token('',{**physical,'label':'new-run'})
    with pytest.raises(ValueError):context_token('',{**physical,'revision':True})


def test_raw_plan_changes_only_b_and_reanalyzes_without_audio(cache):
    dry=np.ones(1000,dtype='float32')*.1;pair=sides();store(dry,pair)
    plan=plan_pair(dry,48000,'take',0,1,pair,'rig')
    assert [x['action'] for x in plan['sides']]==['reanalyze_wav']*2
    changed=copy.deepcopy(pair)
    for p in changed:p['chain'][0]['params']['Tone']=.35
    plan=plan_pair(dry,48000,'take',0,1,changed,'rig')
    assert [x['action'] for x in plan['sides']]==['reanalyze_wav','capture']
    assert plan['new_renders']==1
    assert plan_pair(dry*.8,48000,'take',0,1,pair,'rig')['new_renders']==2
    assert plan_pair(dry,48000,'take',0,1,pair,'different-physical-rig')['new_renders']==2


def test_legacy_grid_wavs_reused_only_when_input_and_audible_path_match(cache):
    dry=np.ones(1000,dtype='float32')*.1;pair=sides();store(dry,pair,suffix='|grid01-pair:0.34:0.54')
    assert plan_pair(dry,48000,'take',0,1,pair,'rig')['new_renders']==0
    assert plan_pair(dry,48000,'take',0,1,pair,'rig changed')['new_renders']==2
    changed=copy.deepcopy(pair);changed[1]['chain'][0]['params']['Level']=.55
    assert plan_pair(dry,48000,'take',0,1,changed,'rig')['new_renders']==1
    assert plan_pair(dry*.5,48000,'take',0,1,pair,'rig')['new_renders']==2


def test_current_analysis_returned_even_without_raw_wavs(cache):
    dry=np.ones(1000,dtype='float32')*.1;pair=sides();key=json.dumps(ab.input_identity(dry,48000,'take','rig'),sort_keys=True)
    from podgoai.record.jacobian_history import analysis_signature
    delta={'measurement_version':MEASUREMENT_VERSION,'analysis_signature':analysis_signature(),'shape_delta':[.1]*10,'shape_distance':.1}
    trials.record_trial('take',0,1,*pair,delta,None,key)
    p=plan_pair(dry,48000,'take',0,1,pair,'rig')
    assert p['new_renders']==0 and p['cached_metrics']['shape_distance']==.1
    assert all(x['action']=='reuse_analysis' for x in p['sides'])


@pytest.mark.parametrize('fail',[False,True])
def test_batch_route_switched_once_and_restored_even_on_failure(cache,monkeypatch,fail):
    class Pedal:
        source='Guitar';snapshot=1
        def __init__(self):self.switches=[]
        def status(self):return {'snapshot':self.snapshot}
        def read_input_source(self):return {'source':self.source}
        def set_input_source(self,s):self.switches.append(s);self.source=s
        def set_snapshot(self,s):self.snapshot=s
    pedal=Pedal();monkeypatch.setattr(ab,'_reamp_route',lambda:({'index':2},{'index':3}));monkeypatch.setattr(ab.time,'sleep',lambda _:None)
    items=[{'di':np.ones(1000)*.1,'samplerate':48000,'id':str(i)} for i in range(3)]
    calls=[]
    def capture(x,pool,route):
        assert pedal.source=='USB 3/4' and route[0]['index']==2
        calls.append(x['id'])
        if fail and x['id']=='1':raise RuntimeError('capture failed')
        return x['id']
    if fail:
        with pytest.raises(RuntimeError,match='capture failed'):planned_batch(pedal,items,sides(),0,1,'rig',capture,lambda *a:None)
    else:
        planned_batch(pedal,items,sides(),0,1,'rig',capture,lambda *a:None)
        assert calls==['0','1','2']
    assert pedal.source=='Guitar' and pedal.snapshot==1
    assert pedal.switches==['USB 3/4','Guitar']


def test_all_cached_batch_never_opens_route(cache,monkeypatch):
    dry=np.ones(1000,dtype='float32')*.1;pair=sides();store(dry,pair)
    monkeypatch.setattr(ab,'_with_reamp',lambda *a:pytest.fail('cached batch changed route'))
    plans=planned_batch(None,[{'id':'take','di':dry,'samplerate':48000}],pair,0,1,'rig',
                        lambda x,pool,route:route,lambda x,result:None)
    assert not plans[0]['needs_audio']


def test_duplicate_pending_request_reuses_job_without_launch_or_usb(cache,monkeypatch):
    from test_experiments import definition
    service=ExperimentService(lambda:pytest.fail('USB'),threading.Lock(),threading.Lock(),lambda v:True,
                              lambda:None,lambda:{},notifier=None,path=cache/'jobs.sqlite')
    launches=[]
    monkeypatch.setattr(service,'launch',lambda jid:launches.append(jid) or {'ok':True,'job_id':jid,'state':'prepared'})
    d=definition();one=service.start({**d,'label':'first'})
    db=service.store()
    with db.db: db.db.execute("UPDATE jobs SET state='running' WHERE id=?",(one['job_id'],))
    db.close()
    two=service.start({**d,'label':'renamed','notes':'same request'})
    assert two['reused_job'] and one['job_id']==two['job_id'] and len(launches)==1
    three=service.start({**d,'external_token':'actually-different-rig'})
    assert three['job_id']!=one['job_id']


def test_centigrid_can_explore_short_then_validate_full():
    d=validate({'tc':'tc1','takes':['one'],'work_slot':'02B','external_context':{'rig_id':'rig','revision':1},
                'fixed_gain':.2,
                'target_confirmed':True,'objective_mode':'level_shape','strategy':'grid_01','use_short_clips':True})
    assert d['external_token'].startswith('physical-v1:')


def test_cached_preflight_does_not_claim_current_stream_health(monkeypatch):
    monkeypatch.setattr(ab,'measure_pair',lambda *a,**k:{'ok':True,'reused_a':True,'reused_b':True,
        'tone_b_minus_a':{'measurement_valid':True,'active_rms_db':0.,'alignment':{'a':{'verified':True}}}})
    adapter=DeviceAdapter(None,None,'job',{'snapshot_a':0,'snapshot_b':1,'purpose':'optimize','external_token':'rig'})
    monkeypatch.setattr(adapter,'inputs',lambda:iter([{'take_id':'take','di':np.ones(1000)*.1,'samplerate':48000}]))
    result=adapter.preflight(None,None)['result']
    assert result['cached_signal_validation'] and not result['route_verified_for_this_run']
    assert result['sample_rate_evidence']['opened_stream'] is None


def test_historical_grid_pair_is_reanalyzed_without_route_or_recording(cache,monkeypatch):
    dry=np.ones(1000,dtype='float32')*.1;pair=sides();store(dry,pair,suffix='|grid01-pair:0.34:0.54')
    monkeypatch.setattr(ab,'_with_reamp',lambda *a:pytest.fail('legacy WAV reuse changed route'))
    monkeypatch.setattr(ab,'reamp_di',lambda *a:pytest.fail('legacy WAV was recorded again'))
    monkeypatch.setattr(ab,'compare_same_di',lambda *a:{'note':None})
    monkeypatch.setattr(ab,'_tone_delta',lambda *a:{'measurement_version':MEASUREMENT_VERSION,'shape_delta':[.1]*10,'active_rms_db':0.})
    monkeypatch.setattr(trials,'suggest_level',lambda *a:{})
    result=ab.measure_pair(None,dry,48000,'take',0,1,external_token='rig',verified_sides=pair)
    assert result['reused_a'] and result['reused_b'] and not result['reused_trial']
    assert len(result['timings']['legacy_render_sources'])==2

import copy
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from podgoai.record.sustain_search import _search, BANDS, EQ
from podgoai.record.jobs import JobStore, JobRunner
from podgoai.record.experiment_service import ExperimentService


def search_definition():
    return {'tc':'tc2', 'takes':['one','two','three'], 'input_db':[0.],
            'target':{'active_rms_db':0.,'tolerance_db':.5,
                'feature_ranges':{'band_db_'+name:[-.02,.02] for name in BANDS}},
            'sustain_search':{'output_points':[.2,.8], 'target_pct':20.},
            'candidates':[dict(Drive=drive, Output=.5, Bass=.5, Mid=.5, Treble=.5)
                          for drive in (.2,.4,.6)]}


def test_drive_ranking_precedes_output_matching_and_joint_eq(tmp_path):
    definition=search_definition(); measured=[]
    matrix=np.array([[2.,0.,0.],[0.,2.,0.],[0.,0.,2.],[1.,1.,0.],[0.,1.,1.]])
    def measure_round(task,job,**kwargs):
        parameters=task['payload']['parameters']
        measured.append((task['id'],parameters,kwargs['short']))
        eq=np.array([parameters[name]-.5 for name in EQ])
        bands=np.tile(np.array([.08,.06,.04,.07,.05])+matrix@eq, 2)
        rms=10*(parameters['Output']-(.3+parameters['Drive']*.2))+float(eq.sum())
        gap={.2:12.,.4:21.,.6:35.}[parameters['Drive']]
        count=1 if kwargs['short'] else 3
        rows=[dict(id=str(i),measurement_valid=True,clip_samples=0,active_rms_db=rms,
                   band_delta_level_matched_db=dict(zip(BANDS,bands))) for i in range(count)]
        return {'result':dict(parameters=parameters,clips=rows,
            assessment={'feasible':abs(rms)<=.5},
            sustain=[dict(id=str(i),valid=True,gap_reduction_pct=gap) for i in range(count)])}
    store=JobStore(tmp_path/'search.sqlite')
    adapter=SimpleNamespace(d=definition, check_control=lambda:None, measure_round=measure_round,
                            store=store,job_id='search')
    result=_search(adapter,{},('in','out'),{})
    assert result['parameters']['Drive']==.4
    assert result['sustain_target_errors'][0]['error_pct']==1.
    assert len(result['clips'])==3 and measured[-1][2] is False
    assert [entry[0] for entry in measured[:3]]==[f'sustain-search:drive-{i}-sustain' for i in range(3)]
    assert all(entry[1]['Output']==.5 and all(entry[1][key]==.5 for key in EQ) for entry in measured[:3])
    assert [entry[0] for entry in measured[3:6]]==['sustain-search:level-low','sustain-search:level-high','sustain-search:level-match']
    assert all(entry[1]['Drive']==.4 for entry in measured[3:])
    assert result['phase_order']==['drive','level','tone']
    combined=[entry for entry in measured if entry[0].endswith('eq-combined')]
    assert len(combined)==1
    assert sum(abs(combined[0][1][key]-.5)>.001 for key in EQ)==3
    assert abs(result['clips'][0]['active_rms_db'])<1e-5
    before=len(measured)
    repeated=_search(adapter,{},('in','out'),{})
    assert len(measured)==before and repeated['parameters']==result['parameters']
    store.close()


def test_unbracketed_level_does_not_compare_loud_candidates(tmp_path):
    definition=search_definition(); definition['candidates']=definition['candidates'][:1]
    def measure_round(task,job,**kwargs):
        return {'result':dict(parameters=task['payload']['parameters'],clips=[dict(
            measurement_valid=True,clip_samples=0,active_rms_db=2.+task['payload']['parameters']['Output'])],
            sustain=[dict(valid=True,gap_reduction_pct=20.)])}
    store=JobStore(tmp_path/'search.sqlite')
    adapter=SimpleNamespace(d=definition,check_control=lambda:None,measure_round=measure_round,
                            store=store,job_id='search')
    result=_search(adapter,{},None,{})
    assert result['reason']=='invalid_or_unbracketed_level_model'
    assert result['clips']==[]
    store.close()


def test_legacy_finalization_flow_is_disabled():
    from podgoai.record.finalization import validate_finalization, apply_target, cleanup_work
    with pytest.raises(ValueError, match="disabled"):
        validate_finalization({"finalization": {}})
    with pytest.raises(ValueError, match="disabled"):
        apply_target(None, {})
    with pytest.raises(ValueError, match="disabled"):
        cleanup_work(None, {})


def test_batch_reuses_off_render_when_only_on_knobs_change(tmp_path, monkeypatch):
    from podgoai.record import ab_capture as ab, trials
    from podgoai.analyze import MEASUREMENT_VERSION
    monkeypatch.setattr(ab,'takes_dir',lambda:tmp_path)
    monkeypatch.setattr(trials,'takes_dir',lambda:tmp_path)
    monkeypatch.setattr(trials,'suggest_level',lambda *args:{})
    monkeypatch.setattr(ab,'compare_same_di',lambda *args:{'note':None})
    monkeypatch.setattr(ab,'_tone_delta',lambda *args:{'measurement_version':MEASUREMENT_VERSION,
        'shape_delta':[.1]*10,'active_rms_db':0.})
    renders=[]
    monkeypatch.setattr(ab,'reamp_di',lambda dry,*args:renders.append(True) or np.ones(len(dry),dtype=np.float32)*.1)
    def forbidden(*args): raise AssertionError('batch route was switched again')
    monkeypatch.setattr(ab,'_with_reamp',forbidden)
    off={'input':{},'chain':[{'slot':3,'enabled':False,'model_id':42,'params':{'Drive':.2}}]}
    on={'input':{},'chain':[{'slot':3,'enabled':True,'model_id':42,'params':{'Drive':.2}}]}
    pedal=SimpleNamespace(set_snapshot=lambda snapshot:None)
    args=(pedal,np.ones(128,dtype=np.float32)*.1,48000,'short',0,1)
    first=ab.measure_pair(*args,verified_sides=(off,on),render_route=({'index':1},{'index':2}))
    changed=copy.deepcopy(on); changed['chain'][0]['params']['Drive']=.4
    second=ab.measure_pair(*args,verified_sides=(off,changed),render_route=({'index':1},{'index':2}))
    assert not first['reused_a'] and second['reused_a']
    assert not second['reused_b'] and len(renders)==3

@pytest.mark.parametrize('knob,value',[('Bass',.6),('Mid',.58),('Treble',.52),('Output',.7)])
def test_drive_stage_rejects_non_neutral_eq_or_changing_output(knob,value):
    from podgoai.record.sustain_search import validate_search
    definition=search_definition();definition['purpose']='optimize'
    definition['candidates'][1][knob]=value
    with pytest.raises(ValueError,match='0.5|fixed Output'):
        validate_search(definition,[0.])


def test_invalid_drive_captures_never_advance_to_output_stage(tmp_path):
    definition=search_definition();measured=[]
    def measure_round(task,job,**kwargs):
        measured.append(task['id'])
        return {'result':{'parameters':task['payload']['parameters'],
                'clips':[dict(measurement_valid=False,clip_samples=0)],
                'sustain':[dict(valid=False,gap_reduction_pct=None)]}}
    store=JobStore(tmp_path/'invalid.sqlite')
    adapter=SimpleNamespace(d=definition,check_control=lambda:None,measure_round=measure_round,
                            store=store,job_id='invalid')
    result=_search(adapter,{},None,{})
    assert result['reason']=='no_valid_drive_candidate'
    assert len(measured)==3 and all(name.endswith('-sustain') for name in measured)
    store.close()


def test_legacy_search_cannot_resume_into_new_order_or_touch_device():
    from podgoai.record.sustain_search import search
    def forbidden():raise AssertionError('device access before workflow migration')
    adapter=SimpleNamespace(d={'sustain_search':{'output_points':[.2,.8]}},state=forbidden)
    with pytest.raises(ValueError,match='explicit new definition'):
        search(adapter,{})


def test_drive_first_budget_counts_one_probe_per_drive_then_level_eq_and_full():
    from podgoai.record.sustain_search import validate_search
    d=search_definition();d['purpose']='optimize';d['candidates']=d['candidates'][:1]
    d['max_measurements']=10
    with pytest.raises(ValueError,match='max_measurements'):
        validate_search(d,[0.])
    d['max_measurements']=12
    validate_search(d,[0.])
    assert d['sustain_search']['workflow_version']==2


def test_in_range_tone_skips_eq_probes(tmp_path):
    d=search_definition();calls=[]
    def measure_round(task,job,**kwargs):
        p=task['payload']['parameters'];calls.append(task['id'])
        level=10*(p['Output']-.38);gap={.2:12.,.4:21.,.6:35.}[p['Drive']]
        count=1 if kwargs['short'] else 3
        return {'result':{'parameters':p,'clips':[dict(id=str(i),measurement_valid=True,
            clip_samples=0,active_rms_db=level,band_delta_level_matched_db={b:0. for b in BANDS}) for i in range(count)],
            'assessment':{'feasible':abs(level)<=.5},
            'sustain':[dict(id=str(i),valid=True,gap_reduction_pct=gap) for i in range(count)]}}
    store=JobStore(tmp_path/'in-range.sqlite')
    adapter=SimpleNamespace(d=d,check_control=lambda:None,measure_round=measure_round,store=store,job_id='range')
    r=_search(adapter,{},None,{})
    assert r['parameters']['Drive']==.4
    assert not any('eq-' in label for label in calls)
    assert len(calls)==7
    store.close()

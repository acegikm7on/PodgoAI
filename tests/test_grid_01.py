import pytest
from podgoai.record.grid_search import search_grid_01


def plant(tone,level):
    loss=abs(tone-.36)+abs(level-.56)
    return {'new_b_renders':3,'clips':[{'id':str(i),'active_rms_db':-.45,
        'clip_samples':0,'shape_distance':loss} for i in range(3)]}


def test_actual_centigrid_both_knobs_and_expand_around_boundary_best():
    calls=[]
    def probe(t,l):calls.append((t,l));return plant(t,l)
    r=search_grid_01(.35,.55,probe,{'max_iterations':3,'max_parameter_evaluations':20,'max_new_b_renders':60})
    assert {(round(t,2),round(l,2)) for t in (.34,.35,.36) for l in (.54,.55,.56)}<=set(calls)
    assert r['best']['tone']==.36 and r['best']['level']==.56
    assert len(calls)==len(set(calls))
    assert all(abs(v*100-round(v*100))<1e-8 for c in calls for v in c)
    assert r['termination']=='measured_0.01_neighborhood_verified'


def test_budget_never_claims_exhausted_grid_is_verified():
    r=search_grid_01(.35,.55,plant,{'max_iterations':1,'max_parameter_evaluations':4,'max_new_b_renders':12})
    assert r['grid']['measured_points']==4
    assert not r['grid']['last_neighborhood_complete']
    assert r['termination']=='budget_exhausted'


def test_never_select_worse_point_than_incumbent():
    def probe(t,l):
        r=plant(t,l)
        for c in r['clips']:c['shape_distance']=abs(t-.35)+abs(l-.55)
        return r
    r=search_grid_01(.35,.55,probe,{'max_iterations':1,'max_parameter_evaluations':9,'max_new_b_renders':27})
    assert r['best']['tone']==.35 and r['best']['level']==.55


def test_remaining_budget_cannot_begin_partial_multitake_point():
    calls=[]
    r=search_grid_01(.35,.55,lambda t,l:calls.append((t,l)) or plant(t,l),
                     {'max_iterations':1,'max_parameter_evaluations':9,'max_new_b_renders':5,'grid_renders_per_point':3})
    assert len(calls)==1



def test_full_optimizer_dispatch_measures_both_knobs_on_centigrid():
    import numpy as np
    from types import SimpleNamespace
    from test_optimize import Pedal
    from podgoai.record.optimize import execute_optimize
    pedal=Pedal()
    def measure(p,di,take_rate,tid,*args,**kwargs):
        assert kwargs['external_token']=='unchanged-external-path'
        loss=abs(p.tone-.51)+abs(p.level-.51)
        return {'ok':True,'reused_b':False,'tone_b_minus_a':{
            'active_rms_db':-.45,'shape_distance':loss,'shape_delta':[loss]*10,
            'measurement_valid':True,'clip_samples_b':0}}
    bundle=SimpleNamespace(session=None,rate=1000,snapshot=0,source='Guitar')
    def close(b):pedal.set_snapshot(b.snapshot);pedal.set_input_source(b.source)
    r=execute_optimize(pedal,[{'take_id':'one','di':np.ones(1000)*.1,'samplerate':1000}],
        fixed_gain=.1,strategy='grid_01',use_short_clips=False,external_token='unchanged-external-path',
        opener=lambda p:bundle,closer=close,measure=measure,
        target={'active_rms_db':-.45,'tolerance_db':.5},
        budgets={'max_iterations':1,'max_parameter_evaluations':9,'max_new_b_renders':12})
    assert r['ok'] and r['passed'], r
    assert r['kept']=={'tone':.51,'level':.51}
    assert r['grid']['measured_points']==9

import json
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from podgoai.analyze.modal_level import window_stats,aggregate,model_clips
from podgoai.analyze.event_level import MODEL as EVENT_MODEL
from podgoai.record.montage import assemble,input_montage
from podgoai.record.optimize import LevelShapeObjective

def row(a,b):
    return {'a_mode_level':window_stats(a,b,1000),'measurement_valid':True,
            'active_rms_db':99.,'clip_samples':0,'shape_distance':.1,'shape_delta':[.1]*10}

def test_one_pooled_mode_uses_b_at_a_times_and_ignores_per_file_rms():
    a=np.repeat([.1]*9+[.01],10)
    first=row(a,np.r_[a[:90]*10**(.2/20),np.ones(10)*.8])
    second=row(np.ones(20)*.01,np.ones(20)*.8)
    result=aggregate([first,second])
    assert result['selected_windows']==9
    assert result['b_minus_a_db']==pytest.approx(.2)
    assert result['files']==2
    assessment=LevelShapeObjective({'level_metric':'a_mode','active_rms_db':0.,'tolerance_db':.5}).evaluate({'clips':[first,second]})
    assert assessment['feasible'] and assessment['level']['b_minus_a_db']==pytest.approx(.2)
    assert first['active_rms_db']==99.
    model=model_clips({'level_metric':'a_mode','clips':[first,second]})
    assert [r['active_rms_db'] for r in model]==pytest.approx([.2,.2])

def test_mode_missing_silent_clipped_and_outside_fail():
    objective=LevelShapeObjective({'level_metric':'a_mode','tolerance_db':.5})
    good=row(np.ones(100)*.1,np.ones(100)*.1)
    assert objective.evaluate({'clips':[good]})['feasible']
    assert not objective.evaluate({'clips':[{**good,'a_mode_level':None}]})['feasible']
    assert not objective.evaluate({'clips':[{**good,'clip_samples':1}]})['feasible']
    assert not objective.evaluate({'clips':[row(np.ones(100)*.1,np.ones(100)*.2)]})['feasible']
    assert not window_stats(np.zeros(5),np.zeros(5),1000)['valid']

def test_mode_ties_and_partial_final_window_are_deterministic():
    r=row(np.r_[np.ones(10)*.01,np.ones(5)*.1],np.r_[np.ones(10)*.02,np.ones(5)*.2])
    mode=aggregate([r])
    assert len(mode['tied_bins'])==2 and mode['selected_windows']==1
    assert mode['b_minus_a_db']==pytest.approx(20*np.log10(2))

def test_montage_contains_every_source_and_matched_spans():
    items=[{'take_id':str(i),'di':np.ones(9000)*(.02+i*.01),
            'a':np.ones(9000)*(.1+i*.01),'b':np.ones(9000)*(.2+i*.02),'samplerate':1000}
           for i in range(3)]
    result=assemble(items,rate=1000)
    assert {s['take_id'] for s in result['segments']}=={'0','1','2'}
    assert len(result['a'])==len(result['b'])==len(result['di'])
    assert result['b']==pytest.approx(2*result['a'])
    assert input_montage(items)['sha256']==input_montage(items)['sha256']
    with pytest.raises(ValueError,match='silent'):
        assemble(items+[dict(take_id='silent',di=np.zeros(100),samplerate=1000)])

def test_player_routes_only_podgo_and_closes_even_when_stop_fails(monkeypatch):
    from podgoai.record import ab,devices
    events=[]
    class Stream:
        active=True
        def __init__(self,**kw): events.append(kw)
        def start(self): pass
        def stop(self): raise RuntimeError('stop failed')
        def close(self): events.append('closed')
    default=[1,2]
    monkeypatch.setitem(sys.modules,'sounddevice',SimpleNamespace(OutputStream=Stream,
        WasapiSettings=lambda **kw:kw,default=SimpleNamespace(device=default)))
    monkeypatch.setattr(devices,'list_output_devices',lambda:[dict(index=7,name='POD Go',outputs=2,host='Windows WASAPI')])
    player=ab.PairPlayer(); player.set_buffers(np.ones(100),np.ones(100),48000)
    player.press('a')
    assert events[0]['device']==7 and events[0]['extra_settings']=={'exclusive':False}
    with pytest.raises(RuntimeError,match='stop failed'): player.halt()
    assert events[-1]=='closed' and not player.active and default==[1,2]

def test_player_fails_without_podgo_instead_of_playing_on_pc(monkeypatch):
    from podgoai.record import ab,devices
    monkeypatch.setattr(devices,'list_output_devices',lambda:[dict(index=1,name='PC speakers',outputs=2,host='Windows WASAPI')])
    player=ab.PairPlayer(); player.set_buffers(np.ones(100),np.ones(100),48000)
    with pytest.raises(RuntimeError,match='POD Go'): player.press('a')
    assert not player.active


def test_listening_renders_one_composite_with_all_sources(monkeypatch,tmp_path):
    from podgoai.record import ab_capture as ab
    sources=[dict(take_id=str(i),di=np.ones(5000,dtype=np.float32)*(.05+i*.01),samplerate=1000) for i in range(3)]
    calls=[]
    def measure(pedal,dry,rate,key,*args,**kw):
        calls.append((len(dry),rate,key))
        return dict(ok=True,preset_a={},preset_b={},reused_a=True,reused_b=True,
                    tone_b_minus_a={'alignment':{'verified':True,'shift_samples':{}},
                                    'event_level':{'valid':True,'model':EVENT_MODEL,'attack_common_sustain_db':0.},'a_mode_level':window_stats(dry,dry,rate)})
    monkeypatch.setattr(ab,'measure_pair',measure)
    monkeypatch.setattr(ab,'_load_cached_tone',lambda *args:np.ones(calls[0][0]+100,dtype=np.float32)*.1)
    monkeypatch.setattr(ab,'write_pair',lambda a,b,rate,meta:tmp_path/'test.wav')
    result=ab.capture_montage(None,sources,0,1,'external')
    assert len(calls)==1 and calls[0][1]==48000
    assert {s['take_id'] for s in result['segments']}=={'0','1','2'}
    assert result['reused_a'] and result['reused_b']
    assert result['level']['b_minus_a_db']==pytest.approx(0.)


def test_modal_jacobian_slopes_use_one_level_for_all_texture_rows():
    from podgoai.record.jacobian import columns_from_steps
    def metrics(db):
        gain=10**(db/20)
        clips=[{**row(np.ones(100)*a,np.ones(100)*a*gain),'id':str(i)} for i,a in enumerate((.1,.01))]
        return dict(clips=clips,level_metric='a_mode')
    columns=columns_from_steps(metrics(0),metrics(.1),metrics(1.),.05,.05)
    assert columns['0']['drms_dlevel']==pytest.approx(20.)
    assert columns['1']['drms_dlevel']==pytest.approx(20.)

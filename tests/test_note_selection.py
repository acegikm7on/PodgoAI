import numpy as np
import pytest
from podgoai.record.note_selection import select_note,selected_audio,content_hash
from podgoai.record.experiments import DeviceAdapter,validate
from podgoai.record.optimize import search_tone_level


def notes():
    rate=2000
    dry=np.zeros(rate*10,dtype=np.float32)
    for i in range(10):
        t=np.arange(round(.65*rate))/rate
        dry[i*rate:i*rate+len(t)]=(i+1)/12*np.sin(2*np.pi*100*t)*np.exp(-t)
    return {'take_id':'notes','di':dry,'samplerate':rate}


def test_selects_note_rank_not_eighty_percent_of_the_loudest_sample():
    take=notes();chosen=select_note([take],80)
    assert chosen['candidate_count']==10 and chosen['rank']==8
    assert 7<=chosen['onset_sample']/take['samplerate']<7.1
    piece=selected_audio(chosen,take['di'],take['samplerate'])
    assert content_hash(piece)==chosen['sha256']
    with pytest.raises(ValueError,match='parent contents'):
        selected_audio(chosen,take['di']*.99,take['samplerate'])


def test_only_selected_note_is_loaded_for_comparison(monkeypatch):
    from podgoai.record import ab_capture as ab
    take=notes();chosen=select_note([take],80)
    d=validate({'tc':'tc1','takes':['notes','unused'],'work_slot':'02B','note_selection':chosen,
        'use_short_clips':False,'target_confirmed':True,'objective_mode':'level_shape',
        'external_token':'fixed','fixed_gain':.2,'target':{'active_rms_db':0.,'tolerance_db':.5}})
    calls=[]
    monkeypatch.setattr(ab,'load_di',lambda tid:(calls.append(tid),take['di'],take['samplerate']))
    adapter=DeviceAdapter(None,None,'note',d)
    audio=list(adapter.audio_inputs());inputs=list(adapter.inputs())
    assert calls==['notes','notes'] and len(audio)==len(inputs)==1
    assert audio[0][0]==chosen['id'] and inputs[0]['parent']=='notes'
    assert content_hash(audio[0][2])==chosen['sha256']
    with pytest.raises(ValueError,match='use_short_clips'):
        validate(dict(d,use_short_clips=True))


def test_fast_level_calibrates_once_then_tests_small_tone_moves():
    calls=[]
    def plant(tone,level):
        calls.append((tone,level))
        return {'new_b_renders':1,'clips':[{'id':'note','active_rms_db':-2+20*(level-.33)+.8*(tone-.5),
            'shape_distance':abs(tone-.45),'clip_samples':0,'measurement_valid':True}]}
    result=search_tone_level(.5,.33,plant,{'fast_level':True,'max_new_b_renders':12})
    assert result['best'] is not None and result['best']['feasible']
    assert calls[:2]==[(.5,.33),(.5,.38)]
    assert len(calls)<=7
    assert all(abs(tone-.5)<=.051 for tone,level in calls)
    assert result['best']['tone']==.45


def test_tone_search_walks_improving_direction_then_checks_fine_neighbors():
    calls=[]
    def plant(tone,level):
        calls.append((tone,level))
        return {'new_b_renders':1,'clips':[{'id':'note','active_rms_db':20*(level-.39),
            'shape_distance':abs(tone-.23),'clip_samples':0,'measurement_valid':True}]}
    result=search_tone_level(.5,.39,plant,{'fast_level':True,'adaptive_tone':True,
        'max_iterations':30,'max_parameter_evaluations':30,'max_new_b_renders':40})
    assert result['best']['tone']==pytest.approx(.23)
    assert result['termination']=='tone_neighborhood_verified_at_0.01'
    tested={t for t,l in calls}
    assert {.22,.23,.24}<=tested
    assert all(l==.39 for t,l in calls)  # Level already centered: no unnecessary nudge.
    assert len(calls)<20


def test_tone_convergence_returns_the_neighborhood_it_actually_verified():
    calls=[]
    def plant(tone,level):
        calls.append(tone)
        loss=.1 if tone==.5 else .0999 if tone<.5 else .101
        return {'new_b_renders':1,'clips':[{'id':'note','active_rms_db':0.,
            'shape_distance':loss,'clip_samples':0,'measurement_valid':True}]}
    result=search_tone_level(.5,.39,plant,{'fast_level':True,'adaptive_tone':True,
        'max_iterations':25,'max_parameter_evaluations':25,'max_new_b_renders':30})
    assert result['best']['tone']==.5
    assert {.49,.5,.51}<=set(calls)
    assert result['termination']=='tone_neighborhood_verified_at_0.01'

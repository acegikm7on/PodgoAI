import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from podgoai.record import jacobian_history as history
from podgoai.record.jacobian import search_jacobian, load_prior, shape_mae
from podgoai.record import ab_capture


def plant(tone, level, clip_id='clip'):
    shape = [.2 + tone - .5] + [0.] * 9
    return {'clips': [{'id': clip_id, 'active_rms_db': -.45 + 10*(level-.5),
        'shape_delta': shape, 'shape_distance': shape_mae(shape),
        'measurement_version': history.MEASUREMENT_VERSION, 'analysis_signature': history.analysis_signature(), 'measurement_valid': True,
        'clip_samples': 0, 'attack_sustain_db': 2*tone-3*level}], 'new_b_renders': 0}


def samples():
    return [{'parameters': {'tone': t, 'level': l}, 'metrics': plant(t,l)}
            for t in (.45,.5,.55) for l in (.45,.5,.55)]


def fit(rows):
    return history.fit_history_prior(rows,(.5,.5),chain_digest='chain',
        external_token='tonex',di_ids=['clip:content-hash'])


def test_regression_recovers_both_axes_and_feature_slopes():
    prior, report = fit(samples())
    assert report['accepted'] and report['sample_count']==9
    assert report['design_rank']==3
    j=prior['J']['clip']
    assert j['drms_dtone']==pytest.approx(0,abs=1e-12)
    assert j['drms_dlevel']==pytest.approx(10)
    assert j['dshape_dtone']==pytest.approx([1]+[0]*9)
    assert j['dshape_dlevel']==pytest.approx([0]*10,abs=1e-12)
    assert j['features']['attack_sustain_db']==pytest.approx({'tone':2,'level':-3})


@pytest.mark.parametrize('kind',['collinear','old_version','invalid','clipped','missing_shape','outside'])
def test_unusable_history_falls_back_without_inventing_a_jacobian(kind):
    rows=samples()
    for row in rows:
        clip=row['metrics']['clips'][0]
        if kind=='collinear': row['parameters']['level']=.5
        if kind=='old_version': clip['measurement_version']=-1
        if kind=='invalid': clip['measurement_valid']=False
        if kind=='clipped': clip['clip_samples']=1
        if kind=='missing_shape': clip['shape_delta']=None
        if kind=='outside': row['parameters']['tone']=.9
    prior,report=fit(rows)
    assert prior is None and report['accepted'] is False


def test_history_prior_avoids_axis_probes_and_cached_baseline_uses_no_render(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    calls=[]
    def probe(t,l):
        calls.append((t,l));result=plant(t,l)
        result['new_b_renders']=0 if (t,l)==(.5,.5) else 1
        return result
    result=search_jacobian(.5,.5,probe,{'max_model_updates':0},chain_digest='chain',
        external_token='tonex',di_ids=['clip:content-hash'],historical_samples=samples())
    assert calls==[(.5,.5),(.45,.5)]
    assert result['new_b_renders']==1
    assert result['prior_source']=='history_regression'
    assert result['history_fit']['accepted']
    assert result['reused_prior'] is True
    monkeypatch.setattr(history,'analysis_signature',lambda:'different-analysis')
    assert load_prior('chain','tonex',['clip:content-hash']) is None


def setup_cache(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    clip={'id':'clip','take_id':'clip','role':'full','di':np.full(6000,.1,dtype='float32'),'samplerate':48000}
    def side(on):
        return {'snapshot':int(on),'input':{'@input':{'value':1,'source':'Guitar'}},
                'output':{'gain':0},'chain':[{'slot':1,'model':'HD2_DistScream808Mono',
                'model_id':93,'enabled':on,'params':{'Gain':.2,'Tone':.5,'Level':.5}}]}
    a,b=side(False),side(True)
    identity=ab_capture.input_identity(clip['di'],48000,'clip','tonex')
    token=json.dumps(identity,sort_keys=True)
    a_render=history._render_side(a)
    a_path=ab_capture._cache_file('clip',0,ab_capture.audible_digest(a_render,token))
    ab_capture._store_cached_tone(a_path,clip['di'],48000,a_render,identity)
    b_paths=[]
    for t,l in ((.5,.5),(.55,.5),(.5,.55)):
        render=history._render_side(b)
        render['chain'][0]['params'].update(Tone=t,Level=l)
        p=ab_capture._cache_file('clip',1,ab_capture.audible_digest(render,token))
        ab_capture._store_cached_tone(p,clip['di']*1.01,48000,render,identity)
        b_paths.append(p)
    calls=[]
    def compare(*args):
        calls.append(1)
        c=plant(.5,.5)['clips'][0]
        return {'tone_b_minus_a':{**c,'clip_samples_b':0},'note':{}}
    import podgoai.analyze
    monkeypatch.setattr(podgoai.analyze,'compare_same_di',compare)
    monkeypatch.setattr(ab_capture,'_tone_delta',lambda c:c['tone_b_minus_a'])
    # Any accidental device route fallback would fail this test immediately.
    monkeypatch.setattr(ab_capture,'open_isolated_reamp_session',lambda *a,**k:pytest.fail('no device/audio allowed'))
    return clip,a,b,b_paths,calls


def collect(clip,a,b,**kwargs):
    return history.collect_render_history([clip],a,b,0,1,'tonex',(.5,.5),**kwargs)


def test_cached_wavs_are_reanalyzed_then_analysis_reused_without_audio(tmp_path,monkeypatch):
    clip,a,b,paths,calls=setup_cache(tmp_path,monkeypatch)
    first=collect(clip,a,b)
    assert len(first['samples'])==3 and len(calls)==3
    assert first['diagnostics']['reanalyzed_pairs']==3
    second=collect(clip,a,b)
    assert len(calls)==3 and second['diagnostics']['analysis_cache_hits']==3
    # A changed output file invalidates only that pair's derived analysis.
    from podgoai.record.takes import write_wav
    write_wav(paths[0],np.full((6000,1),.12,dtype='float32'),48000)
    third=collect(clip,a,b)
    assert len(calls)==4 and third['diagnostics']['reanalyzed_pairs']==1
    monkeypatch.setattr(history,'analysis_signature',lambda:'new-analysis')
    collect(clip,a,b)
    assert len(calls)==7


@pytest.mark.parametrize('change',['input_hash','external','gain','missing_reference'])
def test_mismatched_inputs_or_chain_are_never_imported(tmp_path,monkeypatch,change):
    clip,a,b,paths,calls=setup_cache(tmp_path,monkeypatch)
    if change=='input_hash': clip['di'][0]=.2
    if change=='gain': b['chain'][0]['params']['Gain']=.3
    if change=='missing_reference':
        for p in (tmp_path/'ab/cache').glob('*snap0*.wav'):p.unlink()
    if change=='external':
        result=history.collect_render_history([clip],a,b,0,1,'different-tonex',(.5,.5))
    else: result=collect(clip,a,b)
    assert not result['samples'] and not calls


def test_multiclip_history_does_not_silently_drop_a_missing_take(tmp_path,monkeypatch):
    clip,a,b,paths,calls=setup_cache(tmp_path,monkeypatch)
    second={**clip,'id':'missing','take_id':'missing'}
    result=history.collect_render_history([clip,second],a,b,0,1,'tonex',(.5,.5))
    assert not result['samples'] and not calls


def test_default_execution_reuses_history_without_opening_audio(tmp_path,monkeypatch):
    from podgoai.record.optimize import execute_optimize
    from test_optimize import Pedal
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    monkeypatch.setattr(history,'collect_render_history',lambda *a,**k:
        {'samples':samples(),'diagnostics':{'source':'render_cache','reanalyzed_pairs':9}})
    monkeypatch.setattr(ab_capture,'open_isolated_reamp_session',
        lambda *a,**k:pytest.fail('cached full-input search must not open audio'))
    monkeypatch.setattr(ab_capture,'measure_pair',
        lambda *a,**k:pytest.fail('all selected coordinates are already measured'))
    pedal=Pedal()
    result=execute_optimize(pedal,[{'take_id':'clip','di':np.full(4000,.1,dtype='float32'),
        'samplerate':1000}],fixed_gain=.1,use_short_clips=False,external_token='tonex',
        budgets={'max_model_updates':0})
    assert result['passed']
    assert result['new_b_renders']==0
    assert result['prior_source']=='history_regression'
    assert result['replayed_probes']==0 and not result['resumed']
    assert result['history_reuse']['probe_hits']==2
    assert pedal.tone==pytest.approx(.45)


def test_same_version_old_analysis_fingerprint_is_not_current():
    assert not ab_capture._analysis_is_current({'measurement_version':history.MEASUREMENT_VERSION,
        'analysis_signature':'older-code'})


def test_legacy_pre_route_metadata_is_accepted_only_with_identical_render_contract(tmp_path,monkeypatch):
    clip,a,b,paths,calls=setup_cache(tmp_path,monkeypatch)
    identity=ab_capture.input_identity(clip['di'],48000,'clip','tonex')
    token=json.dumps(identity,sort_keys=True)
    for preset,snap in ((a,0),(b,1)):
        p=ab_capture._cache_file('clip',snap,ab_capture.audible_digest(preset,token))
        ab_capture._store_cached_tone(p,clip['di'],48000,preset,identity)
    assert collect(clip,a,b)['samples']
    a['input']['threshold']={'value':-30}
    assert not collect(clip,a,b)['samples']


def test_compatible_saved_prior_precedes_history_refit(tmp_path, monkeypatch):
    from podgoai.record.jacobian import save_prior
    monkeypatch.setenv('PODGOAI_TAKES', str(tmp_path))
    prior, _ = fit(samples())
    prior['source'] = 'already_verified'
    save_prior(prior)
    monkeypatch.setattr(history, 'fit_history_prior',
        lambda *a, **k: pytest.fail('compatible prior must not be refitted'))
    result = search_jacobian(.5, .5, plant, {'max_model_updates': 0},
        chain_digest='chain', external_token='tonex', di_ids=['clip:content-hash'],
        historical_samples=samples())
    assert result['prior_source'] == 'already_verified'

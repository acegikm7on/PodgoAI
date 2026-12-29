"""The public analysis and optimizer share the POD Go ten-band contract."""
import json
from pathlib import Path
import numpy as np
import pytest
from podgoai.analyze import ISO_10_BANDS,TONE_BANDS,analyze_stereo,compare_same_di,MEASUREMENT_VERSION
from podgoai.record.jacobian import shape_mae
from podgoai.record.optimize import LevelShapeObjective


def test_centers_match_both_native_graphic_eq_models():
    from podgoai.preset.local_data import device_data_path
    models=json.loads(device_data_path('models.json').read_text(encoding='utf-8'))['models']
    for name in ('HD2_EQGraphic10BandStereo','HD2_EQ_STATIC_Graphic10BandStereo'):
        fields=models[name]['param_order'][:-1]
        values=[float(s.removesuffix('Hz').replace('p','.').replace('k','e3')) for s in fields]
        assert values==list(ISO_10_BANDS)
    assert MEASUREMENT_VERSION>=9


def test_public_default_has_ten_bands_and_uniform_gain_is_not_tone():
    x=np.random.default_rng(5).normal(0,.02,48000)
    report=analyze_stereo(np.column_stack((x,x*2)),48000)
    assert list(report['channels']['tone']['bands'])==[b[0] for b in TONE_BANDS]
    d=report['delta']['tone_minus_di']
    assert len(d['shape_delta'])==10
    assert d['shape_distance']==pytest.approx(0,abs=.003)
    assert d['graphic_eq_10_delta_db']['16000_hz']==pytest.approx(6.0206,abs=.003)
    assert d['shape_distance_unit']=='weighted_dB_MAE_10_bands'


def test_highest_band_changes_optimizer_loss_even_above_old_shape_range():
    rng=np.random.default_rng(2);x=rng.normal(0,.01,96000)
    spec=np.fft.rfft(x);freq=np.fft.rfftfreq(x.size,1/48000)
    spec[(freq>=16000/np.sqrt(2))&(freq<16000*np.sqrt(2))]*=2
    y=np.fft.irfft(spec,n=x.size)
    d=compare_same_di(x,y,x,48000)['tone_b_minus_a']
    assert d['graphic_eq_10_delta_db']['16000_hz']>5.5
    assert d['shape_delta'][-1]-d['shape_delta'][-2]>5.5
    assert d['shape_distance']>.5
    row={**d,'id':'test','clip_samples':0}
    assert LevelShapeObjective({'active_rms_db':d['active_rms_db'],'tolerance_db':.5}).evaluate({'clips':[row]})['loss']==d['shape_distance']


def test_silence_or_incomplete_frequency_coverage_cannot_match():
    for rate,x in [(48000,np.zeros(48000)),(16000,np.random.default_rng(0).normal(0,.01,16000))]:
        d=compare_same_di(x,x,x,rate)['tone_b_minus_a']
        assert d['shape_delta'] is None and d['shape_distance'] is None
        assert not LevelShapeObjective().evaluate({'clips':[{**d,'clip_samples':0}]})['feasible']
    assert shape_mae([0.]*7) is None
    assert shape_mae([0.]*10)==0



def test_legacy_take_query_reanalyzes_wav_without_rewriting_it(tmp_path):
    from podgoai.record.takes import write_wav,current_take_analysis
    p=tmp_path/'old.wav';x=np.random.default_rng(9).normal(0,.01,48000)
    write_wav(p,np.column_stack((x,x)),48000)
    before=p.read_bytes();old={'path':str(p),'analysis':{'channels':{'tone':{'bands':{'old':1}}}}}
    fresh=current_take_analysis(old)
    assert fresh['analysis_current'] and fresh['analysis_recomputed']
    assert len(fresh['analysis']['channels']['tone']['bands'])==10
    assert old['analysis']['channels']['tone']['bands']=={'old':1}
    assert before==p.read_bytes()
    assert not current_take_analysis({'path':str(tmp_path/'missing.wav')})['analysis_current']



def test_44100_recordings_keep_all_ten_centers_and_declare_clipped_upper_edge():
    x=np.random.default_rng(8).normal(0,.01,44100)
    r=analyze_stereo(np.column_stack((x,x)),44100)
    c=r['channels']['tone']
    assert all(v is not None for v in c['graphic_eq_10_power'].values())
    assert c['graphic_eq_10_limits_hz']['16000_hz'][1]==22050
    assert r['delta']['tone_minus_di']['shape_distance']==0

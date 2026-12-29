import numpy as np
import pytest
from podgoai.analyze.standard_perceptual import loudness_pair,tone_similarity,report
from podgoai.record.optimize import LevelShapeObjective


def signal():
    sr=48000;t=np.arange(sr*3)/sr
    x=(.12+.08*np.sin(t*3))*np.sin(2*np.pi*220*t)+.03*np.sin(2*np.pi*1300*t)
    return x,sr


def test_bs1770_known_sine_and_six_db_gain():
    sr=48000;t=np.arange(sr*3)/sr;x=.1*np.sin(2*np.pi*1000*t)
    r=loudness_pair(x,x*2,x,sr)
    assert r['valid']
    assert r['integrated_a_lufs']==pytest.approx(-23.0036,abs=.03)
    assert r['integrated_delta_lu']==pytest.approx(6.020599913,abs=.001)
    for name in ['momentary','short_term']:
        assert r[name]['median_delta_lu']==pytest.approx(6.020599913,abs=.001)
        assert r[name]['standard_meter_gated'] is False


def test_visqol_audio_identity_separates_gain_and_timbre():
    x,sr=signal()
    r=tone_similarity(x,x*2,sr)
    assert r['valid'] and r['nsim']==pytest.approx(1.,abs=1e-6)
    assert r['model']=='ViSQOL Audio' and r['sample_rate']==48000
    assert 'independent Python port' in r['implementation']
    assert len(r['per_band_nsim'])==len(r['frequency_centers_hz'])==32


def test_short_or_silent_audio_does_not_fake_model_success():
    short=report(np.zeros(100),np.zeros(100),np.zeros(100),48000)
    assert not short['complete'] and not short['loudness']['valid']
    assert not tone_similarity(np.ones(100),np.ones(100),48000)['valid']


def test_standard_objective_uses_lu_and_nsim_not_legacy_scores():
    target={'level_metric':'bs1770','tone_metric':'visqol_nsim','active_rms_db':0.,'tolerance_db':.5}
    def row(lu,nsim):
        return {'active_rms_db':0.,'shape_distance':.001,'measurement_valid':True,'clip_samples':0,
                'perceptual':{'standard':{'loudness':{'valid':True,'integrated_delta_lu':lu},
                  'tone_similarity':{'valid':True,'nsim':nsim}}}}
    obj=LevelShapeObjective(target)
    assert not obj.evaluate({'clips':[row(-8.,.99)]})['feasible']
    good=obj.evaluate({'clips':[row(.1,.93)]})
    assert good['feasible'] and good['loss']==pytest.approx(.07)
    assert good['loss_unit']=='NSIM_distance' and good['level']['unit']=='LU'
    assert not obj.evaluate({'clips':[row(-1.,.99),row(1.,.99)]})['feasible']
    missing=row(0.,.99);missing.pop('perceptual')
    assert not obj.evaluate({'clips':[missing]})['feasible']


def test_perceptual_job_requires_explicit_user_inputs():
    from podgoai.record.experiments import validate
    d=validate({'tc':'tc1','takes':['take-a'],'work_slot':'02B','fixed_gain':.2,
                'purpose':'calibration','external_token':'user-selected-context',
                'target':{'tone_metric':'visqol_nsim'}})
    assert d['target']['level_metric']=='attack_common_sustain' and d['target']['tone_metric']=='visqol_nsim'
    assert d['strategy']=='grid_01'

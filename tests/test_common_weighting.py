import numpy as np
import pytest
from podgoai.analyze.weighting import WEIGHTS,CENTERS,weighted_mae,k_power_response
from podgoai.analyze import analyze_stereo,compare_same_di,TONE_BANDS
from podgoai.record.jacobian import shape_mae
from podgoai.record.optimize import LevelShapeObjective


def test_one_conservative_profile_retains_every_band_and_predictor_uses_it():
    assert sum(WEIGHTS)==pytest.approx(1)
    assert min(WEIGHTS)>0 and max(WEIGHTS)/min(WEIGHTS)<4
    for i,w in enumerate(WEIGHTS):
        values=[0.]*10;values[i]=2.
        assert weighted_mae(values)==pytest.approx(2*w)
        assert shape_mae(values)==weighted_mae(values)
    assert weighted_mae([0.]*7) is None
    assert weighted_mae([float('nan')]*10) is None


@pytest.mark.parametrize('rate',[44100,48000])
def test_gain_is_not_tone_and_k_level_tracks_gain(rate):
    x=np.random.default_rng(12).normal(0,.02,rate)
    d=analyze_stereo(np.column_stack((x,x*2)),rate)['delta']['tone_minus_di']
    assert d['shape_distance']<.003
    assert d['k_weighted_spectral_delta_db']==pytest.approx(6.0206,abs=.003)
    assert d['frequency_weighting']['tone_weights']==list(WEIGHTS)


def test_k_response_matches_published_48k_biquad_stages():
    f=np.array([0.,20.,100.,1000.,4000.,16000.]);z=np.exp(-2j*np.pi*f/48000)
    b1=[1.53512485958697,-2.69169618940638,1.19839281085285]
    a1=[1.,-1.69065929318241,.73248077421585]
    b2=[1.,-2.,1.];a2=[1.,-1.99004745483398,.99007225036621]
    expected=np.ones(f.shape)
    for b,a in ((b1,a1),(b2,a2)):
        expected*=np.abs((b[0]+b[1]*z+b[2]*z*z)/(a[0]+a[1]*z+a[2]*z*z))**2
    assert k_power_response(f,48000)==pytest.approx(expected,abs=1e-7)


def test_deemphasized_band_remains_a_hard_constraint():
    values=[0.]*10;values[0]=2.
    key='band_db_'+TONE_BANDS[0][0]
    row={'id':'low','active_rms_db':0.,'clip_samples':0,'shape_delta':values,
         'shape_distance':weighted_mae(values),
         'band_delta_level_matched_db':{TONE_BANDS[0][0]:2.}}
    target={'active_rms_db':0.,'tolerance_db':.5,'feature_ranges':{key:[-.5,.5]}}
    assert not LevelShapeObjective(target).evaluate({'clips':[row]})['feasible']


def test_raw_band_data_stays_unweighted_and_score_is_reproducible():
    x=np.random.default_rng(32).normal(0,.02,48000)
    y=np.tanh(x*8)/8
    d=compare_same_di(x,y,x,48000)['tone_b_minus_a']
    assert d['shape_distance']==pytest.approx(weighted_mae(d['shape_delta']),abs=.00005)
    assert d['shape_distance_unweighted']==pytest.approx(np.mean(np.abs(d['shape_delta'])),abs=.00005)
    assert len(d['graphic_eq_10_level_matched_db'])==10
    silent=analyze_stereo(np.zeros((48000,2)),48000)
    assert silent['delta']['tone_minus_di']['k_weighted_spectral_delta_db'] is None



def test_absolute_output_reports_weighting_without_redefining_active_rms():
    from podgoai.record.output_levels import levels
    x=np.ones(48000)*.02
    r=levels(x,48000)
    assert r['active_rms_dbfs']==pytest.approx(20*np.log10(.02))
    assert r['frequency_analysis']['frequency_weighting']['tone_weights']==list(WEIGHTS)
    assert len(r['frequency_analysis']['graphic_eq_10_power'])==10



def test_public_distance_helper_cannot_bypass_common_profile():
    from podgoai.analyze import shape_distance
    a=[0.]*10;a[5]=3.
    assert shape_distance(a,[0.]*10)==pytest.approx(weighted_mae(a),abs=.00005)
    assert shape_distance([0.]*7,[0.]*7) is None

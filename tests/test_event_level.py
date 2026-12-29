import numpy as np
import pytest
from podgoai.analyze.event_level import measure,MODEL,clip_value
from podgoai.record.optimize import LevelShapeObjective,_measure_rows,_strong_rms
from podgoai.record.ab_capture import _tone_delta


def phrase(rate=48000):
    x=np.zeros(rate*2)
    for start in (.2,1.):
        lo=round(start*rate);n=round(.5*rate);t=np.arange(n)/rate
        x[lo:lo+n]=.15*np.sin(2*np.pi*240*t)*np.exp(-t*4)
    return x


@pytest.mark.parametrize('rate',[44100,48000])
@pytest.mark.parametrize('gain',[1.,.1,2.])
def test_constant_gain_preserves_common_windows_and_reports_exact_ratio(rate,gain):
    a=phrase(rate);base=measure(a,a,a,rate);r=measure(a,a,a*gain,rate)
    assert r['valid'] and len(r['events'])==2
    assert r['attack_db']==pytest.approx(20*np.log10(gain),abs=1e-8)
    assert r['common_sustain_db']==pytest.approx(20*np.log10(gain),abs=1e-8)
    assert r['attack_common_sustain_db']==pytest.approx(20*np.log10(gain),abs=1e-8)
    assert [e['common_end_sample'] for e in r['events']]==[e['common_end_sample'] for e in base['events']]


def test_longer_tail_cannot_compensate_quieter_attack():
    rate=48000;a=phrase(rate);b=a.copy()
    for start in (.2,1.):
        lo=round(start*rate);b[lo:lo+round(.03*rate)]*=.5
        lo2=lo+round(.5*rate);t=np.arange(round(.15*rate))/rate
        b[lo2:lo2+len(t)]=.05*np.sin(2*np.pi*240*t)*np.exp(-t*4)
    r=measure(a,a,b,rate)
    assert r['valid'] and r['attack_db']==pytest.approx(-6.020599913,abs=1e-7)
    assert r['common_sustain_db']==pytest.approx(0,abs=1e-7)
    assert r['attack_common_sustain_db']==pytest.approx(-3.792977945,abs=1e-7)
    assert r['sustain_duration_delta_ms']==pytest.approx(150,abs=10)


def test_missing_alignment_events_or_silent_b_never_pass():
    a=phrase()
    assert not measure(a,a,a,48000,alignment_verified=False)['valid']
    assert not measure(a,a,np.zeros_like(a),48000)['valid']
    assert not measure(np.zeros(48000),np.zeros(48000),np.zeros(48000),48000)['valid']
    assert clip_value({'attack_common_sustain_db':0}) is None


def test_objective_uses_event_level_not_equal_rms_and_checks_every_file():
    target={'level_metric':'attack_common_sustain','active_rms_db':0.,'tolerance_db':.5}
    def row(db):return {'active_rms_db':0,'shape_distance':.1,'measurement_valid':True,'clip_samples':0,
                        'event_level':{'model':MODEL,'valid':True,'attack_common_sustain_db':db}}
    objective=LevelShapeObjective(target)
    assert not objective.evaluate({'clips':[row(-2.4)]})['feasible']
    assert objective.evaluate({'clips':[row(.2)]})['feasible']
    assert not objective.evaluate({'clips':[row(-1),row(1)]})['feasible']
    assert not objective.evaluate({'clips':[{'active_rms_db':0,'shape_distance':.1,'clip_samples':0}]})['feasible']
    clipped=row(0);clipped['clip_samples']=1
    assert not objective.evaluate({'clips':[clipped]})['feasible']
    assert _strong_rms({'level_metric':'attack_common_sustain','clips':[row(-2.4)]})==pytest.approx(-2.4)


def test_default_requests_and_profile_select_event_metric():
    from podgoai.record.experiments import validate
    d=validate({'tc':'tc1','takes':['one'],'work_slot':'02B','purpose':'calibration','fixed_gain':.2,'external_token':'fixed-rig'})
    assert d['target']['level_metric']=='attack_common_sustain'
    from podgoai.record.trials import suggest_level
    preset={'chain':[{'enabled':True,'model':'HD2_DistScream808Mono','params':{'Gain':.1,'Tone':.5,'Level':.67}}]}
    # No bundled measurement seed may drive a new Level recommendation.
    assert suggest_level('unmeasured-take',preset)['suggested_level'] is None


def test_k_diagnostic_uses_same_windows_and_preserves_uniform_gain():
    a=phrase();r=measure(a,a,a*.5,48000)
    k=r['frequency_weighted_diagnostic']
    assert k['valid'] and not k['primary'] and not k['is_lufs']
    assert k['attack_db']==pytest.approx(20*np.log10(.5),abs=1e-8)
    assert k['common_sustain_db']==pytest.approx(20*np.log10(.5),abs=1e-8)
    assert k['attack_common_sustain_db']==pytest.approx(20*np.log10(.5),abs=1e-8)
    assert len(k['centers_hz'])==len(k['response_at_centers_db'])==10
    assert k['response_at_centers_db'][7]>k['response_at_centers_db'][2]


def test_k_diagnostic_detects_frequency_redistribution_without_moving_primary():
    rate=48000;n=rate*2;t=np.arange(n)/rate
    envelope=np.zeros(n)
    for start in (.2,1.):
        lo=round(start*rate);length=round(.5*rate)
        envelope[lo:lo+length]=np.exp(-np.arange(length)/rate*4)
    a=.15*envelope*np.sin(2*np.pi*125*t)
    b=.15*envelope*np.sin(2*np.pi*4000*t)
    r=measure(a,a,b,rate);k=r['frequency_weighted_diagnostic']
    assert r['valid'] and k['valid']
    assert abs(r['attack_common_sustain_db'])<.4
    assert k['attack_common_sustain_db']>r['attack_common_sustain_db']+3
    assert r['weights']=={'attack':.63,'common_sustain':.37}


def test_previous_40_60_derived_score_is_not_accepted_as_current():
    old={'event_level':{'valid':True,'model':'di_attack30_common_sustain_40_60_v1',
                        'attack_common_sustain_db':0}}
    assert clip_value(old) is None

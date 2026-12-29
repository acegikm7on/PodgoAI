import copy
import numpy as np
import pytest

from podgoai.analyze import compare_same_di
from podgoai.analyze.attack import attack_sustain
from podgoai.record.optimize import LevelShapeObjective, _measure_rows, full_passes, execute_optimize
from podgoai.record.jacobian import search_jacobian
from podgoai.record.feature_target import validate_target


def phrase(rate=48000):
    t = np.arange(rate) / rate
    envelope = np.zeros(rate)
    for onset in (0.1, 0.5):
        inside = (t >= onset) & (t < onset + .3)
        envelope[inside] = np.exp(-5 * (t[inside] - onset))
    return .2 * envelope * (np.sin(2*np.pi*220*t) + .3*np.sin(2*np.pi*1800*t))


def test_signed_band_db_gain_invariance_and_attack_contrast():
    di = phrase()
    result = compare_same_di(di, di * .5, di, 48000)
    delta = result['tone_b_minus_a']
    assert delta['band_delta_db']['80_250_hz'] == pytest.approx(-6.0206, abs=.001)
    assert delta['band_delta_level_matched_db']['80_250_hz'] == pytest.approx(0, abs=.02)
    assert delta['crest_db'] == pytest.approx(0, abs=.02)
    assert delta['attack_sustain_db'] == pytest.approx(0, abs=.001)
    assert len(result['attack_sustain']['events']) == 2
    b = di.copy()
    for start in (.1, .5):
        b[round(start*48000):round((start+.05)*48000)] *= .5
    assert attack_sustain(di, di, b, 48000)['b_minus_a_db'] < -5


def test_band_sign_and_invalid_audio():
    di = phrase()
    b = np.fft.irfft(np.fft.rfft(di) * np.where(np.fft.rfftfreq(len(di), 1/48000) < 500, .5, 1), n=len(di))
    d = compare_same_di(di, b, di, 48000)['tone_b_minus_a']
    assert d['band_delta_db']['80_250_hz'] < -5
    assert d['band_delta_db']['800_2000_hz'] == pytest.approx(0, abs=.15)
    assert not attack_sustain(np.zeros(48000), di, di, 48000)['valid']
    with pytest.raises(ValueError, match='non-finite'):
        compare_same_di(di, di * np.nan, di, 48000)


def clip(**kw):
    return dict(id='test', active_rms_db=-.45, shape_distance=.2,
                shape_delta=[.2]*10, clip_samples=0, **kw)


def test_feature_ranges_separate_from_default_and_missing_is_not_zero():
    target = {'feature_ranges': {'crest_db': [-2, 0], 'attack_sustain_db': [-1, 1]}}
    good = clip(crest_db=-1, attack_sustain_db=.5)
    assert LevelShapeObjective(target).evaluate({'clips':[good]})['feasible']
    bad = copy.deepcopy(good)
    bad['attack_sustain_db'] = None
    assessment = LevelShapeObjective(target).evaluate({'clips':[bad]})
    assert not assessment['feasible']
    assert assessment['constraint_violations'][0]['reason'] == 'missing_feature'
    assert full_passes([bad])  # Unrequested diagnostics do not silently change the contract.
    assert not full_passes([bad], target)
    bad['active_rms_db'] = float('nan')
    assert not full_passes([bad])


@pytest.mark.parametrize('target', [
    {'feature_ranges': {'made_up': [-1,1]}},
    {'feature_ranges': {'crest_db': [1, -1]}},
    {'feature_ranges': {'crest_db': [0, float('inf')]}},
    {'tolerance_db': -1},
])
def test_invalid_target_rejected_before_device_access(target):
    class ForbiddenPedal:
        def status(self):
            pytest.fail('invalid target touched the pedal')
    with pytest.raises(ValueError):
        execute_optimize(ForbiddenPedal(), [], target=target)


def test_metrics_survive_optimizer_projection():
    delta = {'crest_db': -1, 'attack_sustain_db': .2,
             'band_delta_db': {'80_250_hz': -3}, 'clip_samples_b': 0}
    note = {'harmonic_ratio': {'b_minus_a': .1}}
    row = _measure_rows({'tone_b_minus_a': delta, 'note':note}, 'test', 'typical')
    assert row['note'] == note and row['crest_db'] == -1
    assert row['band_delta_db']['80_250_hz'] == -3


def test_jacobian_uses_signed_feature_targets_and_confirms_one_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES', str(tmp_path))
    calls = []
    def plant(tone, level):
        calls.append((tone, level))
        c = clip(crest_db=10*(tone-.5), attack_sustain_db=2*(level-.5))
        c['active_rms_db'] = -.45 + 10*(level-.5)
        # Legacy shape alone prefers raising tone; requested crest needs lowering it.
        c['shape_delta'] = [.2 - (tone-.5)]*10
        c['shape_distance'] = abs(c['shape_delta'][0])
        return {'clips':[c], 'new_b_renders':1}
    result = search_jacobian(.5,.5,plant,{},chain_digest='c',external_token='',di_ids=['test'],
                             target={'feature_ranges':{'crest_db':[-1,-.5]}})
    assert len(calls) == 4
    assert result['best']['tone'] <= .45
    assert result['best']['feature_assessment'][0]['passed']
    assert result['prediction_error']['clips'][0]['feature_errors']['crest_db'] == pytest.approx(0)
    calls.clear()
    search_jacobian(.8,.5,plant,{'max_model_updates':0},chain_digest='c',external_token='',di_ids=['test'])
    assert len(calls) == 4  # A distant center cannot reuse this local J.


def test_old_measurement_reanalyzes_cached_audio_without_new_render(tmp_path, monkeypatch):
    from podgoai.record import ab_capture as ab, trials
    monkeypatch.setenv('PODGOAI_TAKES', str(tmp_path))
    old = {'tone_b_minus_a': {'shape_delta': [.2]*10, 'active_rms_db': -.45}}
    monkeypatch.setattr(trials, 'find_trial', lambda *a: old)
    monkeypatch.setattr(trials, 'suggest_level', lambda *a: {})
    dry = phrase()
    monkeypatch.setattr(ab, '_load_cached_tone', lambda *a: dry)
    monkeypatch.setattr(ab, 'reamp_di', lambda *a: pytest.fail('cached audio was rendered again'))
    class Pedal:
        def status(self): pytest.fail('redundant USB read')
        def set_snapshot(self, _): pytest.fail('cached audio should not switch snapshots')
    monkeypatch.setattr(ab, '_with_reamp', lambda *a: pytest.fail('cached reanalysis opened audio or route'))
    result = ab.measure_pair(Pedal(), dry, 48000, 'test', 0, 1,
                             verified_sides=({},{}))
    assert result['reused_a'] and result['reused_b']
    from podgoai.analyze import MEASUREMENT_VERSION
    assert result['tone_b_minus_a']['measurement_version'] == MEASUREMENT_VERSION
    assert result['tone_b_minus_a']['attack_sustain_db'] == pytest.approx(0)


def test_feature_target_stops_at_satisfactory_baseline(tmp_path, monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES', str(tmp_path))
    calls=[]
    result = search_jacobian(.5,.5,lambda t,l: calls.append((t,l)) or {
        'clips':[clip(crest_db=-1)], 'new_b_renders':1}, {},
        chain_digest='good',external_token='',di_ids=['test'],
        target={'feature_ranges':{'crest_db':[-2,0]}})
    assert len(calls) == 1
    assert result['best']['tone'] == .5

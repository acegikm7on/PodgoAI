import numpy as np
import pytest
from scipy.signal import iirpeak, lfilter

from podgoai.analyze.relations.differential import (
    _fractional_shift, apply_repeatability, high_res_delta, null_test, repeatability, segment_delta)

RATE = 48000


def di_phrase(seed=1, count=12):
    rng = np.random.default_rng(seed)
    n = int(0.4 * RATE)
    t = np.arange(n) / RATE
    return np.concatenate([np.concatenate([rng.normal(0, 0.1, n) * np.exp(-t * 6), np.zeros(int(0.05 * RATE))])
                           for _ in range(count)])


def render(di, seed, peak_gain=0.0, gain=1.0):
    out = np.tanh(3 * di) * 0.5 * gain
    if peak_gain:
        b, a = iirpeak(2000, 4, RATE)
        out = out + peak_gain * lfilter(b, a, out)
    out = np.concatenate([out, np.zeros(int(1.5 * RATE))])
    return out + np.random.default_rng(seed).normal(0, 1e-4, out.size)


@pytest.mark.parametrize("tau", [3.4, -1.25, 0.6])
def test_null_test_recovers_sub_sample_delay_and_gain(tau):
    x = np.random.default_rng(1).normal(0, 0.1, RATE)
    y = 0.5 * _fractional_shift(x, tau, 10)
    result = null_test(x, y, RATE)
    assert result["valid"]
    assert result["lag_samples"] == pytest.approx(tau, abs=0.01)
    assert result["alpha_db"] == pytest.approx(-6.021, abs=0.01)
    assert result["residual_to_b_db"] < -60


def test_null_test_identical_signals_report_exact_zero():
    x = np.random.default_rng(2).normal(0, 0.1, RATE)
    result = null_test(x, x.copy(), RATE)
    assert result["valid"] and result["residual_exactly_zero"] and result["residual_to_b_db"] is None


def test_null_test_locates_change_in_frequency():
    di = di_phrase()
    result = null_test(render(di, 1), render(di, 3, peak_gain=0.12), RATE)
    assert result["valid"]
    assert result["share_1k_4k"] > 0.7
    assert max(result["band_share"], key=lambda k: result["band_share"][k] or 0) == "2000_hz"


def test_null_test_refuses_unverified_or_uncorrelated_input():
    x = np.random.default_rng(3).normal(0, 0.1, RATE)
    assert null_test(x, x, RATE, alignment_verified=False)["reason"] == "signal_alignment_unverified"
    other = np.random.default_rng(4).normal(0, 0.1, RATE)
    low = null_test(x, other, RATE)
    assert not low["valid"] and low["reason"] in ("low_correlation", "lag_at_search_limit")
    assert low["residual_to_b_db"] is None
    late = null_test(x, np.concatenate([np.zeros(500), x])[:x.size], RATE)
    assert not late["valid"] and late["reason"] in ("low_correlation", "lag_at_search_limit")


def test_high_res_delta_finds_peak_and_removes_level():
    di = di_phrase()
    result = high_res_delta(render(di, 1), render(di, 3, peak_gain=0.12, gain=2.0), RATE, reference=di)
    assert result["valid"] and result["frame_reference"] == "di"
    assert result["level_offset_db"] == pytest.approx(6.1, abs=0.2)
    assert 1800 < result["max_abs"]["freq_hz"] < 2200 and result["max_abs"]["delta_db"] > 0.5
    octave = result["octave_10_delta_db"]
    assert octave["2000_hz"] > 0.3 and abs(octave["250_hz"]) < 0.1


def test_high_res_delta_silence_is_invalid():
    result = high_res_delta(np.zeros(RATE), np.zeros(RATE), RATE)
    assert not result["valid"] and result["delta_db"] is None


def test_segment_delta_measures_attack_and_sustain_level():
    di = di_phrase()
    a = render(di, 1)
    b = a.copy()
    b[: di.size] *= 10 ** (3 / 20)
    result = segment_delta(di, a, b, RATE)
    assert result["valid"] and result["events_used"] == 12
    assert result["attack_level_db"] == pytest.approx(3, abs=0.01)
    assert result["sustain_level_db"] == pytest.approx(3, abs=0.01)
    assert all(v is None or abs(v) < 0.01 for v in result["sustain_shape_delta_db"].values())


def test_segment_delta_requires_alignment_and_length():
    di = di_phrase()
    assert segment_delta(di, di, di, RATE, alignment_verified=False)["reason"] == "signal_alignment_unverified"
    assert segment_delta(di, di[:100], di, RATE)["reason"] == "render_length_mismatch"


def test_repeatability_flags_only_changes_above_aa_noise():
    di = di_phrase()
    a, a2 = render(di, 1), render(di, 2)
    b = render(di, 3, peak_gain=0.12)
    ab = {"high_res": high_res_delta(a, b, RATE, reference=di), "null": null_test(a, b, RATE),
          "segment": segment_delta(di, a, b, RATE)}
    aa = repeatability(a, a2, RATE, di)
    assert aa["valid"]
    flags = apply_repeatability(ab, aa)
    assert flags["exceeds_repeat_noise"] is True and flags["null_exceeds"] is True
    assert flags["octave_10_exceeds"]["2000_hz"] is True
    assert flags["octave_10_exceeds"]["250_hz"] is False
    same = {"high_res": high_res_delta(a, a2, RATE, reference=di), "null": null_test(a, a2, RATE)}
    assert apply_repeatability(same, repeatability(a, render(di, 5), RATE, di))["octave_10_exceeds"]["2000_hz"] is False


def test_without_aa_pair_flags_are_none():
    flags = apply_repeatability({"high_res": {}, "null": {}}, None)
    assert flags["exceeds_repeat_noise"] is None and flags["reason"] == "no_aa_pair"
    bad = apply_repeatability({}, {"valid": False})
    assert bad["exceeds_repeat_noise"] is None and bad["reason"] == "aa_invalid"

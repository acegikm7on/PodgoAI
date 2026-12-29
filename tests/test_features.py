import json

import numpy as np
import pytest
from scipy.signal import iirpeak, lfilter

from podgoai.analyze.relations.features import (
    level_distribution, resonance_peaks, segment_spectra, unresolved_bands, window_levels_db)

RATE = 48000


def bursts(count=10, seconds=0.4, seed=0, gap=0.05, levels=None):
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    parts = []
    for i in range(count):
        gain = 0.1 if levels is None else levels[i % len(levels)]
        parts += [rng.normal(0, gain, n) * np.exp(-t * 6), np.zeros(int(gap * RATE))]
    return np.concatenate(parts)


def test_window_levels_include_final_partial_window():
    signal = np.full(1000, 0.5)
    levels, size = window_levels_db(signal, RATE)
    assert size == 480 and levels.size == 3
    assert np.allclose(levels, 20 * np.log10(0.5))


def test_level_distribution_percentiles_of_known_levels():
    # 100 windows at each of -40, -30, -20 dBFS RMS (constant-amplitude square waves).
    window = 480
    blocks = [np.tile([a, -a], window // 2) for a in (0.01, 0.0316228, 0.1) for _ in range(100)]
    result = level_distribution(np.concatenate(blocks), RATE)
    assert result["valid"] and result["active_windows"] == 300
    assert result["p10_dbfs"] == pytest.approx(-40, abs=0.05)
    assert result["p50_dbfs"] == pytest.approx(-30, abs=0.05)
    assert result["p90_dbfs"] == pytest.approx(-20, abs=0.05)
    assert result["dynamic_range_db"] == pytest.approx(20, abs=0.1)


def test_level_distribution_excludes_digital_zero_and_reports_it():
    tone = np.tile([0.1, -0.1], 240 * 50)
    result = level_distribution(np.concatenate([tone, np.zeros(480 * 30)]), RATE)
    assert result["digital_zero_windows"] == 30
    assert result["active_windows"] == 50
    assert result["dynamic_range_db"] == pytest.approx(0, abs=0.01)


def test_level_distribution_on_reference_windows_ignores_output_only_noise():
    playing = np.random.default_rng(5).normal(0, 0.1, 5 * RATE) * np.repeat(
        np.random.default_rng(6).uniform(0.05, 1, 50), RATE // 10)
    di = np.concatenate([playing, np.zeros(2 * RATE)])
    out = di + np.concatenate([np.zeros(5 * RATE), np.random.default_rng(7).normal(0, 3e-3, 2 * RATE)])
    own = level_distribution(out, RATE)
    common = level_distribution(out, RATE, reference=di)
    base = level_distribution(di, RATE)
    assert own["active_windows"] > base["active_windows"] == common["active_windows"] == 500
    assert common["active_source"] == "reference" and common["zero_windows_in_reference_active"] == 0
    for key in ("p10_dbfs", "p50_dbfs", "p90_dbfs", "dynamic_range_db"):
        assert common[key] == pytest.approx(base[key], abs=0.01)
    assert abs(own["p10_dbfs"] - base["p10_dbfs"]) > 5


def test_level_distribution_invalid_is_none_with_reason():
    silent = level_distribution(np.zeros(48000), RATE)
    assert not silent["valid"] and silent["reason"] == "silent_signal" and silent["p50_dbfs"] is None
    short = level_distribution(np.full(480 * 3, 0.1), RATE)
    assert not short["valid"] and short["reason"] == "too_few_active_windows"


def test_stereo_input_is_refused():
    with pytest.raises(ValueError, match="one channel"):
        level_distribution(np.zeros((480, 2)), RATE)


def test_segment_spectra_separates_bright_attack_from_dark_sustain():
    n = int(0.4 * RATE)
    t = np.arange(n) / RATE
    rng = np.random.default_rng(3)
    notes = []
    for _ in range(8):
        body = 0.3 * np.sin(2 * np.pi * 220 * t) * np.exp(-t * 3)
        click = np.zeros(n)
        click[:int(0.02 * RATE)] = rng.normal(0, 0.2, int(0.02 * RATE))
        notes += [body + lfilter(*iirpeak(4000, 1, RATE), click), np.zeros(int(0.05 * RATE))]
    result = segment_spectra(np.concatenate(notes), RATE)
    assert result["valid"] and result["events_used"] == 8
    delta = result["sustain_minus_attack_shape_db"]
    assert delta["4000_hz"] < -10
    assert delta["250_hz"] > 0
    assert delta["31p25_hz"] is None and delta["62p5_hz"] is None
    assert result["unresolved_bands"] == unresolved_bands(50.0) == ["31p25_hz", "62p5_hz"]


def test_segment_spectra_without_events_is_invalid():
    result = segment_spectra(np.zeros(RATE), RATE)
    assert not result["valid"] and result["reason"] == "no_valid_events" and result["attack"] is None


def test_fixed_resonance_persists_and_single_note_harmonic_does_not():
    b, a = iirpeak(1200, 6, RATE)
    n = int(0.4 * RATE)
    t = np.arange(n) / RATE
    rng = np.random.default_rng(0)
    parts = []
    for i in range(10):
        burst = rng.normal(0, 0.1, n) * np.exp(-t * 6)
        x = burst + 3 * lfilter(b, a, burst)
        if i == 4:
            x = x + 0.3 * np.sin(2 * np.pi * 3000 * t) * np.exp(-t * 6)
        parts.append(x)
    peaks = resonance_peaks(np.concatenate(parts), RATE)["peaks"]
    fixed = [p for p in peaks if 1100 < p["freq_hz"] < 1300]
    single = [p for p in peaks if 2900 < p["freq_hz"] < 3100]
    assert len(fixed) == 1 and len(single) == 1
    assert fixed[0]["persistence"] > 0.6
    assert single[0]["persistence"] < 0.25
    assert single[0]["excess_db"] > fixed[0]["excess_db"]


def test_white_noise_has_no_resonance_and_results_are_json_safe():
    result = resonance_peaks(bursts(), RATE)
    assert result["valid"] and result["peaks"] == []
    json.dumps(result, allow_nan=False)
    silent = resonance_peaks(np.zeros(RATE), RATE)
    assert not silent["valid"] and silent["reason"] == "too_few_active_frames"

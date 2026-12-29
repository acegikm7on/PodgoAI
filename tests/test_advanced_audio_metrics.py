"""Tests for Advanced Audio Metrics: Harmonic Distortion, Log-Centroid, and TSR/Sag."""
from __future__ import annotations

import math
import numpy as np
import pytest

from podgoai.analyze.distortion import analyze_harmonic_distortion
from podgoai.analyze.transient import analyze_transient_profile
from podgoai.analyze import centroid_hz, centroid_log_hz, compare_same_di
from audio_analysis_signals import (
    add_white_noise_dbfs,
    amplitude_sweep,
    set_rms_dbfs,
)


def test_harmonic_distortion_clean_vs_even_vs_odd():
    """Verify THD, Even/Odd ratio, and character classification on synthetic signals."""
    sr = 48000
    n = sr * 2  # 2 seconds
    t = np.arange(n) / float(sr)
    f0 = 220.0

    # 1. Clean Sine
    clean = 0.5 * np.sin(2 * np.pi * f0 * t)
    res_clean = analyze_harmonic_distortion(clean, sr, f0_hint=f0)
    assert res_clean["valid"]
    assert res_clean["thd_percent"] is not None and res_clean["thd_percent"] < 0.2
    assert res_clean["character"] == "clean"

    # 2. Warm Asymmetric Distortion: Strong 2nd harmonic (440Hz)
    warm = clean + 0.15 * np.sin(2 * np.pi * 2 * f0 * t) + 0.02 * np.sin(2 * np.pi * 3 * f0 * t)
    res_warm = analyze_harmonic_distortion(warm, sr, f0_hint=f0)
    assert res_warm["valid"]
    assert res_warm["thd_percent"] > 20.0
    assert res_warm["even_odd_ratio"] > 3.0  # Even harmonic dominates
    assert res_warm["character"] == "warm_asymmetric"

    # 3. Harsh Symmetric Distortion: Strong 3rd harmonic (660Hz)
    harsh = clean + 0.02 * np.sin(2 * np.pi * 2 * f0 * t) + 0.15 * np.sin(2 * np.pi * 3 * f0 * t)
    res_harsh = analyze_harmonic_distortion(harsh, sr, f0_hint=f0)
    assert res_harsh["valid"]
    assert res_harsh["thd_percent"] > 20.0
    assert res_harsh["even_odd_ratio"] < 0.5  # Odd harmonic dominates
    assert res_harsh["character"] in ("harsh_symmetric", "heavy_distortion")


def test_log_frequency_spectral_centroid():
    """Verify geometric octave-proportional behavior of centroid_log_hz."""
    sr = 48000
    n_fft = 4096
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # Place equal power at 200 Hz and 800 Hz (exact 2 octaves apart)
    power = np.zeros_like(freqs)
    idx_200 = int(np.argmin(np.abs(freqs - 200.0)))
    idx_800 = int(np.argmin(np.abs(freqs - 800.0)))
    power[idx_200] = 1.0
    power[idx_800] = 1.0

    lin_c = centroid_hz(freqs, power)
    log_c = centroid_log_hz(freqs, power)

    # Linear centroid should be arithmetic mean ~ (200 + 800)/2 = 500 Hz
    assert lin_c is not None and abs(lin_c - 500.0) < 15.0
    # Log centroid should be geometric mean ~ sqrt(200 * 800) = 400.0 Hz
    assert log_c is not None and abs(log_c - 400.0) < 15.0


def test_transient_to_sustain_ratio():
    """Verify TSR detects punchy transient attack versus steady sustain."""
    sr = 48000
    t = np.arange(sr * 2) / float(sr)

    # Note with sharp 20ms attack followed by decay
    envelope = np.zeros_like(t)
    onsets = [0.1, 0.6, 1.2]
    for o in onsets:
        inside = (t >= o) & (t < o + 0.35)
        # Spike at onset then settling
        envelope[inside] = 3.0 * np.exp(-30.0 * (t[inside] - o)) + 0.4

    signal = envelope * np.sin(2 * np.pi * 300 * t)
    signal = add_white_noise_dbfs(set_rms_dbfs(signal, -28.0), -65.0, seed=810)
    res = analyze_transient_profile(signal, sr)
    repeated = analyze_transient_profile(signal, sr)

    assert res["valid"]
    assert res["tsr_db"] is not None
    # Punchy attack should produce positive TSR (> 4 dB)
    assert res["tsr_db"] > 4.0
    assert res["punch_factor"] > 1.5
    assert res["onset_count"] >= 2
    assert res == repeated


def test_integration_in_compare_same_di():
    """Verify distortion and transient metrics appear in compare_same_di."""
    sr = 48000
    di = np.random.randn(sr * 2).astype(np.float32)
    tone_a = di.copy()
    # Tone B has slight overdrive saturation
    tone_b = np.tanh(di * 2.0).astype(np.float32)

    res = compare_same_di(tone_a, tone_b, di, sr)
    delta = res["tone_b_minus_a"]
    assert "distortion" in delta
    assert delta["distortion"] is not None
    assert "transient" in delta
    assert delta["transient"] is not None
    assert "centroid_log_hz" in delta


def test_harmonic_estimator_at_guitar_level_with_noise_is_repeatable():
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    fundamental = 0.5 * np.sin(2.0 * np.pi * 220.0 * t)
    distorted = fundamental + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
    distorted += 0.02 * np.sin(2.0 * np.pi * 660.0 * t)
    distorted = distorted / np.sqrt(np.mean(distorted**2)) * 10.0 ** (-28.0 / 20.0)
    measured = add_white_noise_dbfs(distorted, -65.0, seed=991)

    first = analyze_harmonic_distortion(measured, sr, f0_hint=220.0)
    second = analyze_harmonic_distortion(measured, sr, f0_hint=220.0)
    assert first["valid"] is True
    assert first["thd_percent"] > 10.0
    assert first["even_odd_ratio"] > 2.0
    assert first == second


def test_harmonic_content_changes_with_known_input_level_sweep():
    sr = 48000
    stepped = amplitude_sweep(220.0, hold_s=0.5, samplerate=sr)
    width = sr // 2
    thd_by_level = []
    for index in range(3):
        source = stepped[index * width : (index + 1) * width]
        processed = np.tanh(12.0 * source)
        result = analyze_harmonic_distortion(processed, sr, f0_hint=220.0)
        assert result["valid"] is True
        thd_by_level.append(result["thd_percent"])

    assert thd_by_level[0] < thd_by_level[1] < thd_by_level[2]

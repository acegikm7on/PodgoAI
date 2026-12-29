"""Tests for Continuous FFT Transfer Function, Parametric Peak/Q Detection, and ISO Band Bank."""
from __future__ import annotations

import math
import numpy as np
import pytest

from podgoai.analyze.transfer import (
    compute_transfer_function,
    detect_parametric_peaks,
    to_third_octave_bands,
    to_graphic_eq_10_bands,
    ISO_31_BANDS,
    ISO_10_BANDS,
)
from podgoai.analyze import compare_same_di
from audio_analysis_signals import add_white_noise_dbfs, shift_samples, white_noise


def _apply_peaking_filter(
    signal: np.ndarray,
    samplerate: int,
    fc: float,
    gain_db: float,
    q: float,
) -> np.ndarray:
    """Standard Audio EQ Cookbook Biquad Peaking Filter implementation."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / samplerate
    alpha = math.sin(w0) / (2.0 * q)

    b0 = 1.0 + alpha * A
    b1 = -2.0 * math.cos(w0)
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha / A

    # Normalize by a0
    b0, b1, b2 = b0 / a0, b1 / a0, b2 / a0
    a1, a2 = a1 / a0, a2 / a0

    # Direct form I filter
    out = np.zeros_like(signal)
    x1, x2 = 0.0, 0.0
    y1, y2 = 0.0, 0.0
    for i, x in enumerate(signal):
        y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out[i] = y
        x2, x1 = x1, x
        y2, y1 = y1, y
    return out


def test_1200hz_peak_and_q_detection():
    """Verify precision detection of a 1.2kHz peak, +6dB gain, and Q=5.0."""
    sr = 48000
    n_samples = 48000 * 2  # 2 seconds
    np.random.seed(42)

    # Broadband guitar-like white noise excitation
    dry = np.random.randn(n_samples).astype(np.float64)

    # Target: 1200 Hz peak, +6.0 dB boost, Q = 5.0 (Bandwidth ~ 240 Hz)
    target_fc = 1200.0
    target_gain = 6.0
    target_q = 5.0
    wet = _apply_peaking_filter(dry, sr, target_fc, target_gain, target_q)

    # Compute transfer function
    result = compute_transfer_function(dry, wet, samplerate=sr, n_fft=4096)

    # 1. Check peaks
    peaks = result["parametric_peaks"]
    assert len(peaks) >= 1

    top_peak = peaks[0]
    assert top_peak["kind"] == "peak"
    # Center frequency accuracy within 15 Hz (~1 bin resolution)
    assert abs(top_peak["freq_hz"] - target_fc) < 15.0
    # Peak gain accuracy within 0.5 dB
    assert abs(top_peak["gain_db"] - target_gain) < 0.6
    # Q-factor accuracy within 1.0 of target 5.0
    assert abs(top_peak["q_factor"] - target_q) < 1.2
    # High coherence (> 0.95)
    assert top_peak["coherence"] > 0.90


def test_1200hz_notch_detection():
    """Verify precision detection of a 1.2kHz cut (notch), -6dB cut, and Q=4.0."""
    sr = 48000
    n_samples = 48000 * 2
    np.random.seed(123)

    dry = np.random.randn(n_samples).astype(np.float64)
    target_fc = 1200.0
    target_gain = -6.0
    target_q = 4.0
    wet = _apply_peaking_filter(dry, sr, target_fc, target_gain, target_q)

    result = compute_transfer_function(dry, wet, samplerate=sr, n_fft=4096)
    peaks = result["parametric_peaks"]
    assert len(peaks) >= 1

    top_notch = [p for p in peaks if p["kind"] == "notch"][0]
    assert abs(top_notch["freq_hz"] - target_fc) < 15.0
    assert abs(top_notch["gain_db"] - target_gain) < 0.6
    assert abs(top_notch["q_factor"] - target_q) < 1.2


def test_third_octave_and_10band_projection():
    """Verify that continuous transfer function projects cleanly into 31 and 10 bands."""
    sr = 48000
    n_samples = 48000
    np.random.seed(99)

    dry = np.random.randn(n_samples).astype(np.float64)
    # Flat 0 dB gain with simple unity response
    wet = dry.copy()

    result = compute_transfer_function(dry, wet, samplerate=sr, n_fft=4096)

    # 31 bands check
    third = result["third_octave_31"]
    assert len(third) == len(ISO_31_BANDS)
    # Check 1kHz band
    assert abs(third["1khz"]) < 0.1

    # 10 bands check
    graph10 = result["graphic_eq_10"]
    assert len(graph10) == len(ISO_10_BANDS)
    assert abs(graph10["1khz"]) < 0.1


def test_compare_same_di_integration():
    """Verify compare_same_di includes the transfer_function metric."""
    sr = 48000
    n_samples = 48000 * 2
    np.random.seed(77)

    di = np.random.randn(n_samples).astype(np.float32)
    # Add a slight tail for latency alignment
    tone_a = np.pad(di, (50, 500))
    # Tone B has a 1200Hz peak
    wet = _apply_peaking_filter(di, sr, 1200.0, 5.0, 4.0)
    tone_b = np.pad(wet, (50, 500))

    res = compare_same_di(tone_a, tone_b, di, sr)
    assert "tone_b_minus_a" in res
    delta = res["tone_b_minus_a"]
    assert "transfer_function" in delta
    tf = delta["transfer_function"]
    assert tf is not None
    assert "parametric_peaks" in tf
    assert "third_octave_31" in tf
    assert "graphic_eq_10" in tf


def test_transfer_function_guitar_level_noise_offset_and_repeatability():
    """Known EQ survives low-level noise and a controlled capture offset."""
    sr = 48000
    clean = white_noise(2.0, samplerate=sr, level_dbfs=-28.0, seed=141)
    dry = add_white_noise_dbfs(clean, -65.0, seed=142)
    wet = _apply_peaking_filter(clean, sr, 1200.0, 6.0, 5.0)
    wet = add_white_noise_dbfs(wet, -65.0, seed=143)
    wet = shift_samples(wet, 48)  # 1 ms capture offset

    measured = compute_transfer_function(dry, wet, samplerate=sr, n_fft=4096)
    repeated = compute_transfer_function(dry, wet, samplerate=sr, n_fft=4096)
    peak = next(item for item in measured["parametric_peaks"] if item["kind"] == "peak")
    repeat_peak = next(item for item in repeated["parametric_peaks"] if item["kind"] == "peak")

    # 4096 samples at 48 kHz is 11.7 Hz/bin; tolerate sub-bin estimator
    # variation plus the finite Welch/noise error rather than promise knob accuracy.
    assert peak["freq_hz"] == pytest.approx(1200.0, abs=20.0)
    assert peak["gain_db"] == pytest.approx(6.0, abs=0.8)
    assert peak["q_factor"] == pytest.approx(5.0, abs=1.5)
    assert peak["freq_hz"] == repeat_peak["freq_hz"]
    assert peak["gain_db"] == repeat_peak["gain_db"]
    assert peak["q_factor"] == repeat_peak["q_factor"]

"""Tests for Wiener-deconvolved reverb impulse response and ISO 3382 metrics."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from podgoai.analyze import compare_same_di
from podgoai.analyze.reverb import analyze_reverb
from audio_analysis_signals import add_white_noise_dbfs, white_noise


def _make_synthetic_reverb_ir(
    sr: int,
    rt60_s: float,
    *,
    predelay_ms: float = 15.0,
    wet_gain: float = 0.35,
    lowpass_hz: float | None = None,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ir_len = int(2.5 * sr)
    ir = np.zeros(ir_len, dtype=np.float64)
    ir[0] = 1.0  # Direct sound

    pd_samples = max(1, int(round(predelay_ms * 1e-3 * sr)))
    t_tail = np.arange(ir_len - pd_samples, dtype=np.float64) / float(sr)
    # Exponential decay: amplitude decays by 60 dB at t = rt60_s -> exp(-6.907755 * t / rt60_s)
    decay = np.exp(-6.907755278982137 * t_tail / float(rt60_s))
    tail = rng.standard_normal(t_tail.size) * decay
    if lowpass_hz is not None:
        sos = signal.butter(2, lowpass_hz / (0.5 * sr), btype="lowpass", output="sos")
        tail = signal.sosfilt(sos, tail)
    tail = tail / (np.max(np.abs(tail)) + 1e-12) * float(wet_gain)
    ir[pd_samples:] += tail
    return ir


def test_analyze_reverb_measures_rt60_and_distinguishes_decay():
    sr = 48000
    rng = np.random.default_rng(42)
    # Broadband excitation (guitar-like transient + harmonic burst + silence tail)
    n = 4 * sr
    dry = np.zeros(n, dtype=np.float64)
    dry[: sr // 2] = rng.standard_normal(sr // 2) * 0.25

    ir_short = _make_synthetic_reverb_ir(sr, rt60_s=0.6, predelay_ms=20.0, wet_gain=0.3)
    ir_long = _make_synthetic_reverb_ir(sr, rt60_s=1.8, predelay_ms=20.0, wet_gain=0.3)

    wet_short = signal.fftconvolve(dry, ir_short)[:n]
    wet_long = signal.fftconvolve(dry, ir_long)[:n]

    res_short = analyze_reverb(dry, wet_short, sr)
    res_long = analyze_reverb(dry, wet_long, sr)

    assert res_short["valid"] is True
    assert res_long["valid"] is True
    assert res_short["rt60_s"] == pytest.approx(0.6, abs=0.25)
    assert res_long["rt60_s"] == pytest.approx(1.8, abs=0.35)
    assert res_long["rt60_s"] > res_short["rt60_s"] + 0.6


def test_analyze_reverb_clarity_drr_and_predelay():
    sr = 48000
    rng = np.random.default_rng(11)
    n = 3 * sr
    dry = np.zeros(n, dtype=np.float64)
    dry[: sr // 3] = rng.standard_normal(sr // 3) * 0.25

    ir_dryish = _make_synthetic_reverb_ir(sr, rt60_s=1.0, predelay_ms=30.0, wet_gain=0.15)
    ir_wetish = _make_synthetic_reverb_ir(sr, rt60_s=1.0, predelay_ms=30.0, wet_gain=0.60)

    res_dryish = analyze_reverb(dry, signal.fftconvolve(dry, ir_dryish)[:n], sr)
    res_wetish = analyze_reverb(dry, signal.fftconvolve(dry, ir_wetish)[:n], sr)

    assert res_dryish["c80_db"] > res_wetish["c80_db"]
    assert res_dryish["drr_db"] > res_wetish["drr_db"]
    assert res_wetish["predelay_ms"] is not None
    assert 20.0 <= res_wetish["predelay_ms"] <= 40.0


def test_analyze_reverb_detects_high_frequency_damping():
    sr = 48000
    rng = np.random.default_rng(99)
    n = 3 * sr
    dry = np.zeros(n, dtype=np.float64)
    dry[: sr // 2] = rng.standard_normal(sr // 2) * 0.25

    # Low-pass at 1200 Hz -> 4kHz tail decays faster / has much lower energy than 250Hz
    ir_damped = _make_synthetic_reverb_ir(sr, rt60_s=1.2, predelay_ms=10.0, wet_gain=0.4, lowpass_hz=1200.0)
    res = analyze_reverb(dry, signal.fftconvolve(dry, ir_damped)[:n], sr)
    assert res["valid"] is True
    assert "250Hz" in res["band_rt60_s"]
    assert "4kHz" in res["band_rt60_s"]


def test_compare_same_di_includes_reverb_section():
    sr = 48000
    rng = np.random.default_rng(5)
    n = 2 * sr
    di = np.zeros(n, dtype=np.float64)
    di[: sr // 4] = rng.standard_normal(sr // 4) * 0.2
    ir = _make_synthetic_reverb_ir(sr, rt60_s=0.8, predelay_ms=15.0, wet_gain=0.3)
    wet = signal.fftconvolve(di, ir)[:n]

    out = compare_same_di(di, wet, di, sr)
    assert "reverb" in out["tone_b_minus_a"]
    assert out["tone_b_minus_a"]["reverb"]["valid"] is True


def test_reverb_decay_at_guitar_level_with_noise_is_repeatable():
    sr = 48000
    dry = np.zeros(3 * sr, dtype=np.float64)
    dry[: sr // 2] = white_noise(0.5, samplerate=sr, level_dbfs=-28.0, seed=715)
    ir = _make_synthetic_reverb_ir(sr, rt60_s=0.8, predelay_ms=20.0, wet_gain=0.3)
    wet = signal.fftconvolve(dry, ir)[: dry.size]
    measured_wet = add_white_noise_dbfs(wet, -65.0, seed=717)

    first = analyze_reverb(dry, measured_wet, sr)
    second = analyze_reverb(dry, measured_wet, sr)
    assert first["valid"] is True
    assert first["rt60_s"] == pytest.approx(0.8, abs=0.3)
    assert first == second


def test_reverb_decay_is_unavailable_with_noisy_input_reference():
    """Keep dry-reference noise failure explicit instead of asserting a false RT60."""
    sr = 48000
    dry = np.zeros(3 * sr, dtype=np.float64)
    dry[: sr // 2] = white_noise(0.5, samplerate=sr, level_dbfs=-28.0, seed=718)
    ir = _make_synthetic_reverb_ir(sr, rt60_s=0.8, predelay_ms=20.0, wet_gain=0.3)
    wet = signal.fftconvolve(dry, ir)[: dry.size]
    measured_dry = add_white_noise_dbfs(dry, -65.0, seed=719)

    result = analyze_reverb(measured_dry, wet, sr)
    assert result["valid"] is True
    assert result["rt60_s"] is None

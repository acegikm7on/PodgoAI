"""Tests for FX Analyzers: Delay, Modulation, Tremolo, Wah, and Pitch Shifter."""
from __future__ import annotations

import math
import numpy as np
import pytest

from podgoai.analyze import (
    analyze_delay_echo,
    analyze_modulation,
    analyze_tremolo,
    analyze_wah_filter,
    analyze_pitch_shift,
)
from audio_analysis_signals import (
    add_white_noise_dbfs,
    set_rms_dbfs,
    shift_samples,
    sine,
    tone_burst,
    white_noise,
)


def test_delay_echo_analyzer():
    """Verify detection of delay time (250ms), feedback ratio, and damping."""
    sr = 48000
    n = sr * 2
    t = np.arange(n) / float(sr)

    # Dry burst excitation
    dry = np.zeros(n, dtype=np.float64)
    dry[: int(0.05 * sr)] = np.sin(2 * np.pi * 440.0 * t[: int(0.05 * sr)])

    # Wet = Dry + Echo at 250ms (0.5 amp) + Echo at 500ms (0.25 amp)
    d_samples = int(0.250 * sr)  # 250 ms = 12,000 samples
    wet = dry.copy()
    wet[d_samples:] += 0.50 * dry[:-d_samples]
    if 2 * d_samples < n:
        wet[2 * d_samples :] += 0.25 * dry[: -2 * d_samples]

    res = analyze_delay_echo(dry, wet, sr)
    assert res["valid"]
    assert res["delay_time_ms"] is not None
    assert abs(res["delay_time_ms"] - 250.0) < 5.0
    assert res["feedback_pct"] is not None
    # 0.25 / 0.50 = 50% feedback ratio
    assert abs(res["feedback_pct"] - 50.0) < 15.0
    assert len(res["repeats_detected"]) >= 2


def test_modulation_analyzer():
    """Verify detection of chorus LFO rate (2.0 Hz) and effect classification."""
    sr = 48000
    n = sr * 2
    t = np.arange(n) / float(sr)

    # Synthesize Chorus: Carrier + LFO frequency modulated delay
    f_lfo = 2.0  # 2 Hz
    mono = np.sin(2 * np.pi * 330.0 * t) + 0.3 * np.sin(2 * np.pi * 1000.0 * t)
    # Pitch modulation
    mod = np.sin(2 * np.pi * (330.0 + 8.0 * np.sin(2 * np.pi * f_lfo * t)) * t)
    chorus_sig = 0.6 * mono + 0.4 * mod

    chorus_sig = add_white_noise_dbfs(set_rms_dbfs(chorus_sig, -28.0), -65.0, seed=201)
    res = analyze_modulation(chorus_sig, sr)
    repeated = analyze_modulation(chorus_sig, sr)
    assert res["valid"]
    assert res["lfo_rate_hz"] is not None
    assert abs(res["lfo_rate_hz"] - f_lfo) < 0.25
    assert res["effect_type"] in ("chorus", "vibrato")
    assert res == repeated


def test_tremolo_analyzer():
    """Verify detection of tremolo modulation speed (4.0 Hz) and depth."""
    sr = 48000
    n = sr * 2
    t = np.arange(n) / float(sr)

    f_trem = 4.0  # 4 Hz
    # Amplitude modulation
    carrier = np.sin(2 * np.pi * 400.0 * t)
    lfo = 0.5 * (1.0 + np.sin(2 * np.pi * f_trem * t))
    trem_sig = carrier * (0.1 + 0.9 * lfo)

    trem_sig = add_white_noise_dbfs(set_rms_dbfs(trem_sig, -28.0), -65.0, seed=202)
    res = analyze_tremolo(trem_sig, sr)
    repeated = analyze_tremolo(trem_sig, sr)
    assert res["valid"]
    assert res["speed_hz"] is not None
    assert abs(res["speed_hz"] - f_trem) < 0.25
    assert res["depth_db"] is not None and res["depth_db"] > 10.0
    assert res["waveform"] in ("sine", "triangle")
    assert res == repeated


def test_wah_filter_analyzer():
    """Verify swept resonance frequency detection across frames."""
    sr = 48000
    n = sr * 2
    dry = white_noise(n / sr, samplerate=sr, level_dbfs=-28.0, seed=203)

    # Create swept resonant peak from 400 Hz to 1800 Hz
    wet = dry.copy()
    n_frames = 20
    hop = n // n_frames
    for i in range(n_frames):
        fc = 400.0 + (1800.0 - 400.0) * (i / n_frames)
        # Apply resonant boost
        start = i * hop
        end = min(n, start + hop)
        t_seg = np.arange(end - start) / float(sr)
        # Boost near fc
        res_sine = 2.0 * np.sin(2 * np.pi * fc * t_seg)
        segment_rms = float(np.sqrt(np.mean(dry[start:end] ** 2)))
        wet[start:end] += segment_rms * res_sine

    wet = add_white_noise_dbfs(wet, -65.0, seed=204)

    res = analyze_wah_filter(dry, wet, sr)
    repeated = analyze_wah_filter(dry, wet, sr)
    assert res["valid"]
    assert res["fc_min_hz"] is not None and res["fc_min_hz"] < 800.0
    assert res["fc_max_hz"] is not None and res["fc_max_hz"] > 1200.0
    assert res["peak_boost_db"] is not None and res["peak_boost_db"] > 3.0
    assert res == repeated


def test_pitch_shift_analyzer():
    """Verify detection of +12 semitone (1-octave up) pitch shift."""
    sr = 48000
    # Dry: A2 (110 Hz)
    f0_dry = 110.0
    dry = sine(f0_dry, 1.5, samplerate=sr, level_dbfs=-28.0)

    # Wet: +12 Semitones -> A3 (220 Hz)
    f0_wet = 220.0
    wet = sine(f0_wet, 1.5, samplerate=sr, level_dbfs=-28.0)
    dry = add_white_noise_dbfs(dry, -65.0, seed=205)
    wet = add_white_noise_dbfs(wet, -65.0, seed=206)

    res = analyze_pitch_shift(dry, wet, sr)
    repeated = analyze_pitch_shift(dry, wet, sr)
    assert res["valid"]
    assert res["shift_semitones"] is not None
    assert abs(res["shift_semitones"] - 12.0) < 0.5
    assert abs(res["detune_cents"]) < 15.0
    assert res["effect_type"] in ("whammy_octave", "harmony_shifter")
    assert res == repeated


def test_delay_time_at_guitar_level_with_noise_and_sample_offset():
    sr = 48000
    dry = tone_burst(
        440.0,
        2.0,
        0.05,
        samplerate=sr,
        level_dbfs=-28.0,
        start_s=0.1,
    )
    delay_samples = int(0.4 * sr)
    wet = dry.copy()
    wet[delay_samples:] += 0.4 * dry[:-delay_samples]
    wet[2 * delay_samples :] += 0.2 * dry[: -2 * delay_samples]
    wet = shift_samples(wet, 48)  # 1 ms capture offset
    wet = add_white_noise_dbfs(wet, -65.0, seed=228)

    measured = analyze_delay_echo(dry, wet, sr)
    repeated = analyze_delay_echo(dry, wet, sr)
    assert measured["valid"] is True
    # Analyzer's envelope resolution is 2 ms; this wider bound also accounts
    # for burst-window interpolation rather than implying sample accuracy.
    assert measured["delay_time_ms"] == pytest.approx(400.0, abs=6.0)
    assert measured["feedback_pct"] == pytest.approx(50.0, abs=12.0)
    assert measured == repeated

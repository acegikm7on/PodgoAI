"""Tests for TC-06 rhythmic delay analysis metrics."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from podgoai.analyze.delay import analyze_rhythmic_delay, target_delay_ms


def test_target_delay_ms_from_bpm_and_subdivision():
    assert target_delay_ms(120.0, 0.75) == 375.0
    assert target_delay_ms(120.0, "dotted_eighth") == 375.0
    assert target_delay_ms(120.0, "quarter") == 500.0
    assert target_delay_ms(120.0, "eighth") == 250.0


def test_analyze_rhythmic_delay_five_core_metrics():
    sr = 48000
    n = int(2.5 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Short guitar-like harmonic burst at t = 0.1s (length 60 ms)
    dry = np.zeros(n, dtype=np.float64)
    burst_start = int(0.1 * sr)
    burst_len = int(0.06 * sr)
    bt = np.arange(burst_len, dtype=np.float64) / sr
    dry[burst_start : burst_start + burst_len] = np.exp(-25.0 * bt) * (
        0.5 * np.sin(2 * np.pi * 220.0 * bt)
        + 0.3 * np.sin(2 * np.pi * 880.0 * bt)
        + 0.1 * np.sin(2 * np.pi * 6500.0 * bt)
    )

    # Synthetic delay: 375 ms (120 BPM dotted-8th), first repeat -6 dB (0.5), feedback -6 dB per repeat
    d_samp = int(round(0.375 * sr))
    wet = dry.copy()
    for k, gain in ((1, 0.5), (2, 0.25), (3, 0.125)):
        end = min(n, burst_start + k * d_samp + burst_len)
        src_len = end - (burst_start + k * d_samp)
        if src_len > 0:
            if k == 1:
                # Low-pass first repeat at 3.5 kHz to verify high-band damping in repeat_spectrum
                sos = signal.butter(2, 3500.0 / (0.5 * sr), btype="lowpass", output="sos")
                echo = signal.sosfilt(sos, dry[burst_start : burst_start + src_len]) * gain
            else:
                echo = dry[burst_start : burst_start + src_len] * gain
            wet[burst_start + k * d_samp : end] += echo

    res = analyze_rhythmic_delay(dry, wet, sr, bpm=120.0, subdivision=0.75)
    assert res["valid"] is True
    assert res["target_delay_ms"] == 375.0
    assert abs(res["delay_time_error_ms"]) <= 4.0
    assert res["first_repeat_level_db"] == pytest.approx(-6.0, abs=1.2)
    assert res["repeat_decay_db"] == pytest.approx(-6.0, abs=1.2)
    assert res["dry_attack_preservation_db"] == pytest.approx(0.0, abs=0.2)
    assert res["repeat_spectrum_delta_db"]["high_5000_12000hz"] < res["repeat_spectrum_delta_db"]["low_100_400hz"]
    assert res["echo_to_ambience_ratio_db"] > 20.0
    assert res["tail_duration_s"] >= 1.0


def test_analyze_rhythmic_delay_reverb_bed_lowers_echo_to_ambience_ratio():
    sr = 48000
    n = int(2.0 * sr)
    dry = np.zeros(n, dtype=np.float64)
    b0, bl = int(0.1 * sr), int(0.05 * sr)
    rng = np.random.default_rng(12)
    dry[b0 : b0 + bl] = rng.standard_normal(bl) * 0.4
    d_samp = int(round(0.375 * sr))

    wet_clean = dry.copy()
    wet_clean[b0 + d_samp : b0 + d_samp + bl] += dry[b0 : b0 + bl] * 0.5

    # Add steady ambience bed between direct and first echo
    wet_amb = wet_clean.copy()
    wet_amb[b0 + bl : b0 + d_samp] += rng.standard_normal(d_samp - bl) * 0.05

    r_clean = analyze_rhythmic_delay(dry, wet_clean, sr, bpm=120.0, subdivision=0.75)
    r_amb = analyze_rhythmic_delay(dry, wet_amb, sr, bpm=120.0, subdivision=0.75)
    assert r_clean["echo_to_ambience_ratio_db"] > r_amb["echo_to_ambience_ratio_db"] + 10.0

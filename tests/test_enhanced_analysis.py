"""Tests for enhanced sample-accurate alignment and adaptive attack/sustain analysis."""
from __future__ import annotations

import numpy as np
import pytest

from podgoai.analyze.alignment import residual_delay
from podgoai.analyze.attack import attack_sustain


def test_sub_millisecond_sample_accurate_alignment():
    """Verify that residual_delay resolves arbitrary non-block delays (e.g. 53 samples != 48)."""
    rate = 48000
    rng = np.random.default_rng(42)
    # Synthetic bursty signal
    env = rng.uniform(0.05, 0.8, 400)
    dry = np.repeat(env, 48) * np.sin(np.arange(19200) * 0.45)

    # 53 samples delay: coarse 1ms is 48 samples, fine search must resolve exactly 53
    target_lag = 53
    delayed = np.pad(dry, (target_lag, 0))[:len(dry)]

    res = residual_delay(dry, delayed, rate)
    assert res["verified"]
    assert res["lag_samples"] == target_lag
    assert abs(res["lag_ms"] - (target_lag / rate * 1000.0)) < 0.01


def test_adaptive_attack_sustain_on_fast_riff():
    """Verify attack_sustain catches onsets in faster guitar riffs (180ms onset interval)."""
    rate = 48000
    t = np.arange(rate * 2) / rate  # 2 seconds
    envelope = np.zeros(len(t))

    # Fast riff: onsets at 0.1s, 0.28s, 0.46s (180ms apart, previously dropped by 250ms guard)
    onsets = [0.10, 0.28, 0.46, 0.80]
    for onset in onsets:
        inside = (t >= onset) & (t < onset + 0.16)
        envelope[inside] = np.exp(-12.0 * (t[inside] - onset))

    di = 0.3 * envelope * (np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 660 * t))

    # Processed B with boosted attack (+4dB on attack)
    b = di.copy()
    for onset in onsets:
        s_idx = round(onset * rate)
        e_idx = round((onset + 0.04) * rate)
        b[s_idx:e_idx] *= 1.5

    res = attack_sustain(di, di, b, rate)
    assert res["valid"]
    # Should catch at least 3 onsets instead of failing with no_isolated_di_attack
    assert len(res["events"]) >= 3
    assert res["b_minus_a_db"] is not None
    assert res["b_minus_a_db"] > 2.0

"""Held-note sustain stays separate from a phrase that has no single pitch."""

import numpy as np

from podgoai.analyze.note import note_report


def _tone(rate, seconds, freq, decay_db_per_s, harmonic=0.0):
    time = np.arange(int(rate * seconds)) / rate
    level = 10 ** (decay_db_per_s * time / 20.0)
    wave = level * np.sin(2 * np.pi * freq * time)
    if harmonic:
        wave = wave + harmonic * level * np.sin(2 * np.pi * (2 * freq) * time)
    return (0.4 * wave).astype(np.float32)


def test_a_slower_decay_holds_more_level_than_a_fast_one():
    rate = 48000
    di = _tone(rate, 1.5, 220, 0.0)
    fast = _tone(rate, 1.5, 220, -12.0)
    slow = _tone(rate, 1.5, 220, -3.0)
    report = note_report(di, fast, slow, rate)
    assert report is not None
    slopes = report["decay_slope_db_per_s"]
    assert slopes["a"] < slopes["b"]
    assert slopes["a"] < -4
    assert slopes["b"] > slopes["a"]
    assert report["sustain_gain_db"] > 0
    assert report["sustain_at_seconds"] > 0.5
    assert report["harmonic_ratio"]["a"] < 0.08
    assert "score" not in report


def test_a_second_harmonic_raises_the_ratio_and_a_chirp_has_no_note():
    rate = 48000
    di = _tone(rate, 1.2, 220, -2.0)
    pure = _tone(rate, 1.2, 220, -2.0)
    rich = _tone(rate, 1.2, 220, -2.0, harmonic=0.7)
    report = note_report(di, pure, rich, rate)
    assert report["harmonic_ratio"]["b"] > report["harmonic_ratio"]["a"] + 0.15
    assert report["harmonic_ratio"]["b_minus_a"] > 0.15
    time = np.arange(int(rate * 1.2)) / rate
    chirp = np.sin(2 * np.pi * (120 * time + 120 * time ** 2)).astype(np.float32)
    assert note_report(chirp, chirp, chirp, rate) is None


def test_a_short_note_is_not_a_sustain_measurement():
    rate = 48000
    brief = _tone(rate, 0.25, 220, -6.0)
    assert note_report(brief, brief, brief, rate) is None
    assert note_report(np.zeros(rate), np.zeros(rate), np.zeros(rate), rate) is None

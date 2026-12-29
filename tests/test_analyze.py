"""Analysis reports levels and band energy without judging the tone."""

import os

import numpy as np
import pytest

from podgoai.analyze import (
    analyze_stereo,
    band_shape_log,
    centroid_hz,
    compare_same_di,
    tilt_db_per_octave,
)
from podgoai.record.takes import analyze_take, last_take, store_take


def test_bass_sine_and_clipped_tone_are_numbers_only():
    rate = 48000
    time = np.arange(rate) / rate
    di = 0.5 * np.sin(2 * np.pi * 100 * time)
    tone = np.ones(rate, dtype=np.float32)
    report = analyze_stereo(np.column_stack([di, tone]), rate)
    text = str(report).lower()
    assert "good" not in text
    assert "bright" not in text
    assert "muddy" not in text
    di_report = report["channels"]["di"]
    guitar = [di_report["guitar_bands"][name] for name in (
        "80_250_hz",
        "250_800_hz",
        "800_2000_hz",
        "2000_5000_hz",
        "5000_12000_hz",
    )]
    assert sum(guitar) == pytest.approx(1.0, abs=0.002)
    assert di_report["guitar_bands"]["80_250_hz"] > 0.5
    assert di_report["centroid_hz"] == pytest.approx(100, abs=30)
    assert di_report["crest_db"] == pytest.approx(3.01, abs=0.15)
    assert report["channels"]["tone"]["clip_samples"] == rate
    assert report["channels"]["tone"]["peak_dbfs"] == 0.0
    assert report["channels"]["tone"]["crest_db"] == 0.0
    assert report["duration_seconds"] == 1.0
    assert report["delta"]["tone_minus_previous"] is None
    assert set(report["delta"]["tone_minus_di"]["guitar_bands"]) == {
        "80_250_hz",
        "250_800_hz",
        "800_2000_hz",
        "2000_5000_hz",
        "5000_12000_hz",
    }


def test_silence_has_no_level_and_empty_bands():
    report = analyze_stereo(np.zeros((1000, 2), dtype=np.float32), 48000)
    di = report["channels"]["di"]
    assert di["peak_dbfs"] is None
    assert di["rms_dbfs"] is None
    assert di["crest_db"] is None
    assert di["centroid_hz"] is None
    assert di["tilt_db_per_oct"] is None
    assert di["guitar_bands"]["80_250_hz"] is None
    assert di["active_rms_dbfs"] is None
    assert di["shape_200_5000_log10"] is None
    assert di["clip_samples"] == 0


def test_centroid_and_tilt_follow_the_spectrum():
    freqs = np.array([100.0, 200.0, 400.0, 800.0])
    power = np.array([0.0, 1.0, 0.25, 0.0625])
    total = 1.0 + 0.25 + 0.0625
    expected = (200.0 + 400.0 * 0.25 + 800.0 * 0.0625) / total
    assert centroid_hz(freqs, power) == pytest.approx(expected)
    assert centroid_hz(np.array([100.0, 1000.0, 20000.0]), np.array([1.0, 1.0, 50.0])) == pytest.approx(550.0)
    assert centroid_hz(freqs, np.zeros(4)) is None
    dense = np.linspace(200.0, 5000.0, 2000)
    assert tilt_db_per_octave(dense, 1.0 / np.maximum(dense, 1.0) ** 2) == pytest.approx(-6.02, abs=0.5)
    assert tilt_db_per_octave(np.array([1000.0]), np.array([1.0])) is None


def test_band_shape_is_gain_invariant():
    freqs = np.linspace(0, 6000, 601)
    power = np.zeros_like(freqs)
    for center, amount in (
        (250, 4.0),
        (400, 3.0),
        (600, 2.0),
        (1000, 1.5),
        (1500, 1.0),
        (2500, 0.7),
        (4000, 0.5),
    ):
        power[np.argmin(np.abs(freqs - center))] = amount
    quiet = band_shape_log(freqs, power)
    loud = band_shape_log(freqs, power * 8)
    assert quiet == pytest.approx(loud, abs=1e-6)


def test_gain_moves_rms_and_leaves_the_shape():
    rate = 48000
    time = np.arange(rate) / rate
    quiet = 0.25 * np.sin(2 * np.pi * 220 * time)
    loud = quiet * 2
    report = analyze_stereo(np.column_stack([quiet, loud]), rate)
    delta = report["delta"]["tone_minus_di"]
    assert delta["rms_db"] == pytest.approx(6.02, abs=0.05)
    assert delta["crest_db"] == pytest.approx(0.0, abs=0.05)
    assert delta["centroid_hz"] == pytest.approx(0.0, abs=5)
    for name, difference in delta["guitar_bands"].items():
        assert difference == pytest.approx(0.0, abs=0.002), name
    assert delta["shape_distance"] == pytest.approx(0.0, abs=0.002)


def test_quiet_frames_stay_out_of_the_spectrum():
    rate = 48000
    rng = np.random.default_rng(0)
    noise = 0.0005 * rng.standard_normal(rate * 2)
    tone = noise.copy()
    count = int(0.4 * rate)
    burst = np.arange(count) / rate
    tone[-count:] += 0.5 * np.sin(2 * np.pi * 3000 * burst)
    report = analyze_stereo(np.column_stack([tone, tone]), rate)
    assert report["channels"]["tone"]["guitar_bands"]["2000_5000_hz"] > 0.4


def test_tone_spectrum_uses_the_di_active_frames():
    rate = 48000
    count = rate
    time = np.arange(count) / rate
    low = 0.5 * np.sin(2 * np.pi * 100 * time)
    high = 0.5 * np.sin(2 * np.pi * 3000 * time)
    di = np.concatenate([np.zeros(count), high])
    tone = np.concatenate([low, high])
    report = analyze_stereo(np.column_stack([di, tone]), rate)
    bands = report["channels"]["tone"]["guitar_bands"]
    assert bands["2000_5000_hz"] > 0.8
    assert bands["80_250_hz"] < 0.1


def test_crest_delta_requires_the_same_length():
    rate = 48000
    time = np.arange(rate) / rate
    di = 0.4 * np.sin(2 * np.pi * 220 * time)
    longer = np.concatenate([di, np.zeros(rate)])
    report = compare_same_di(di, longer, di, rate)
    assert report["tone_b_minus_a"]["crest_db"] is None
    assert report["tone_b_minus_a"]["rms_db"] is not None
    assert len(report["tone_b_minus_a"]["shape_delta"]) == 10
    assert report["tone_b_minus_a"]["active_rms_db"] is not None


def test_second_take_does_not_treat_a_later_performance_as_the_same_di(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    os.environ["PODGOAI_TAKES"] = str(tmp_path)
    rate = 16000
    time = np.arange(rate) / rate
    first_tone = 0.4 * np.sin(2 * np.pi * 150 * time)
    second_tone = 0.4 * np.sin(2 * np.pi * 800 * time)
    di = 0.2 * np.sin(2 * np.pi * 150 * time)
    store_take(
        np.column_stack([di, first_tone]),
        rate,
        device="test",
        di_channel=1,
        tone_channel=2,
    )
    newer = store_take(
        np.column_stack([di, second_tone]),
        rate,
        device="test",
        di_channel=1,
        tone_channel=2,
    )
    stored = newer["analysis"]["delta"]["tone_minus_previous"]
    assert stored is None
    again = analyze_take(newer["id"])
    assert again["analysis"]["delta"]["tone_minus_previous"] is None
    latest, previous = last_take()
    assert latest["id"] == newer["id"]
    assert previous["analysis"]["delta"]["tone_minus_previous"] is None

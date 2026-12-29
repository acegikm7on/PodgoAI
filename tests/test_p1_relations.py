import json
import math

import numpy as np
import pytest
from scipy.signal import fftconvolve, iirpeak, lfilter, sawtooth, square

from podgoai.analyze.relations import analyze_ab, analyze_io, analyze_single
from podgoai.analyze.relations import timbre
from podgoai.analyze.relations.dynamics import envelope, separation_tail, strength_response
from podgoai.analyze.relations.features import resonance_peaks
from podgoai.analyze.relations.noise import noise_report

RATE = 48000
NOTE_S, GAP_S, DECAY = 0.4, 0.1, 6.0


def note(amp, freq=220.0, ramp_ms=0.0):
    t = np.arange(int(NOTE_S * RATE)) / RATE
    x = amp * np.sin(2 * np.pi * freq * t) * np.exp(-t * DECAY)
    if ramp_ms:
        x *= np.minimum(t / (ramp_ms / 1000.0), 1.0)
    return x


def phrase(amps, gain=lambda amp: 1.0, **kw):
    gap = np.zeros(int(GAP_S * RATE))
    return np.concatenate([np.concatenate([gain(a) * note(a, **kw), gap]) for a in amps])


STRONG_RANGE = np.geomspace(0.01, 0.3, 12)


def test_strength_response_linear_chain_has_unit_slope():
    di = phrase(STRONG_RANGE)
    result = strength_response(di, 0.5 * di, RATE)
    attack = result["attack"]
    assert result["valid"] and attack["events"] == 12
    assert attack["slope"] == pytest.approx(1.0, abs=0.01)
    assert attack["gain_spread_db"] == pytest.approx(0.0, abs=0.05)
    assert all(b["gain_db"] == pytest.approx(-6.02, abs=0.05) for b in attack["bins"])


def test_strength_response_compression_lowers_slope_and_gains_soft_notes():
    di = phrase(STRONG_RANGE)
    out = phrase(STRONG_RANGE, gain=lambda a: a ** -0.5)
    attack = strength_response(di, out, RATE)["attack"]
    assert attack["slope"] == pytest.approx(0.5, abs=0.02)
    assert attack["effective_ratio"] == pytest.approx(2.0, abs=0.1)
    assert attack["gain_spread_db"] > 10


def test_strength_response_needs_a_strength_range_to_fit():
    amps = np.geomspace(0.1, 0.13, 12)
    attack = strength_response(phrase(amps), phrase(amps), RATE)["attack"]
    assert attack["valid"] and attack["slope"] is None
    assert attack["fit_reason"] == "insufficient_strength_range"


def test_strength_groups_stay_fixed_by_di_attack_in_the_sustain():
    attacks = np.geomspace(0.05, 0.2, 12)
    bodies = attacks[::-1] * 0.5
    t = np.arange(int(NOTE_S * RATE)) / RATE
    gap = np.zeros(int(GAP_S * RATE))

    def two_stage(attack, body):
        level = np.where(t < 0.05, attack, body * np.exp(-2 * (t - 0.05)))
        return level * np.sin(2 * np.pi * 220 * t)

    gains = np.repeat([2.0, 1.0, 0.5], 4)
    di = np.concatenate([np.concatenate([two_stage(a, b), gap]) for a, b in zip(attacks, bodies)])
    out = np.concatenate([np.concatenate([g * two_stage(a, b), gap]) for a, b, g in zip(attacks, bodies, gains)])
    result = strength_response(di, out, RATE)
    assert result["grouping"] == "di_attack_rank"
    for part in ("attack", "sustain"):
        got = [b["gain_db"] for b in result[part]["bins"]]
        assert got == pytest.approx([6.02, 0.0, -6.02], abs=0.1), part


def test_envelope_decay_and_rise_match_construction():
    di = phrase([0.2] * 8, ramp_ms=20.0)
    result = envelope(di, RATE)
    assert result["valid"] and result["events"] == 8
    assert result["decay_db_per_s"] == pytest.approx(-20 * math.log10(math.e) * DECAY, abs=0.5)
    assert result["rise_ms"] == pytest.approx(16, abs=3)


def test_separation_reports_added_residual_and_tail():
    rng = np.random.default_rng(3)
    di = phrase([0.2] * 8) + rng.normal(0, 1e-5, int(8 * (NOTE_S + GAP_S) * RATE))
    tail = np.concatenate([di, np.zeros(int(1.5 * RATE))])
    t = np.arange(int(0.3 * RATE)) / RATE
    impulse = np.zeros(t.size)
    impulse[0] = 1.0
    reverb = impulse + 0.02 * rng.normal(0, 1, t.size) * np.exp(-t * 20)
    wet = fftconvolve(tail, reverb)[:tail.size]
    dry_result = separation_tail(di, tail, RATE)
    wet_result = separation_tail(di, wet, RATE)
    assert dry_result["valid"] and dry_result["gaps"] == 7
    assert dry_result["added_residual_db"] == pytest.approx(0.0, abs=0.5)
    assert wet_result["added_residual_db"] > 10
    assert wet_result["tail"]["energy_db"] > dry_result["tail"]["energy_db"]
    assert wet_result["tail"]["decay_to_floor_ms"] is not None


def test_separation_counts_digital_zero_instead_of_hiding_it():
    di = phrase([0.2] * 8)
    padded = np.concatenate([di, np.zeros(int(1.5 * RATE))])
    result = separation_tail(di, padded, RATE)
    assert result["digital_zero_gaps"] == {"output": 7, "di": 7}
    assert result["inter_note_residual_db"] is None
    assert result["tail"]["digital_zero"] is True and result["tail"]["energy_db"] is None


def noisy_phrase(seed, hum_hz=None, hiss=1e-3, hum_amp=3e-3):
    rng = np.random.default_rng(seed)
    body = np.concatenate([phrase([0.2] * 6), np.zeros(2 * RATE)])
    di = body + rng.normal(0, 1e-4, body.size)
    out = body + rng.normal(0, hiss, body.size)
    if hum_hz:
        t = np.arange(body.size) / RATE
        out += sum(hum_amp / k * np.sin(2 * np.pi * hum_hz * k * t) for k in (1, 2, 3))
    return di, out


@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_noise_detects_mains_hum_series(mains):
    di, out = noisy_phrase(1, hum_hz=mains)
    hum = noise_report(out, RATE, reference=di)["hum"]
    assert hum["valid"] and hum["detected"] and hum["mains_hz"] == mains


def test_noise_floor_and_hiss_without_false_hum():
    di, out = noisy_phrase(2)
    result = noise_report(out, RATE, reference=di)
    assert result["valid"] and result["windows"] == "reference_quiet"
    assert result["noise_floor_dbfs"] == pytest.approx(-60, abs=0.5)
    assert result["hiss_dbfs"] == pytest.approx(-60 + 10 * math.log10(1 / 3), abs=0.5)
    assert result["snr_db"] > 20
    assert result["hum"]["valid"] and result["hum"]["detected"] is False


def test_noise_in_gated_output_is_digital_zero_not_a_level():
    di, _ = noisy_phrase(4)
    gated = np.where(np.abs(di) > 1e-3, di, 0.0)
    result = noise_report(gated, RATE, reference=di)
    assert result["valid"] is False and result["reason"] == "noise_windows_digital_zero"
    assert result["digital_zero_in_noise_windows"] == result["noise_windows"]


def test_without_librosa_sections_say_so(monkeypatch):
    monkeypatch.setattr(timbre, "_librosa", lambda: None)
    result = analyze_single(phrase([0.2] * 8), RATE)
    for key in ("descriptors", "f0", "harmonics"):
        assert result[key]["valid"] is False and result[key]["reason"] == "librosa_not_installed", key
    assert result["resonance_peaks"]["valid"]
    json.dumps(result, allow_nan=False)


needs_librosa = pytest.mark.skipif(timbre._librosa() is None, reason="analysis extra not installed")


@needs_librosa
def test_descriptor_flatness_separates_noise_from_sine():
    rng = np.random.default_rng(5)
    t = np.arange(2 * RATE) / RATE
    noise = timbre.spectral_descriptors(0.1 * rng.normal(0, 1, t.size), RATE)
    sine = timbre.spectral_descriptors(0.1 * np.sin(2 * np.pi * 440 * t), RATE)
    assert noise["valid"] and sine["valid"]
    assert noise["flatness"] > 0.3 and sine["flatness"] < 0.01
    assert list(noise["contrast_db"]) == timbre.contrast_bands(RATE)


@pytest.fixture(scope="module")
def tones():
    t = np.arange(int(1.5 * RATE)) / RATE
    return {"saw": 0.2 * sawtooth(2 * np.pi * 220 * t), "square": 0.2 * square(2 * np.pi * 220 * t)}


@needs_librosa
def test_harmonics_of_sawtooth_fall_as_one_over_k(tones):
    result = timbre.harmonics(tones["saw"], RATE)
    assert result["valid"] and result["f0_median_hz"] == pytest.approx(220, abs=2)
    expected = [-20 * math.log10(k) for k in range(1, 13)]
    assert result["harmonic_db"] == pytest.approx(expected, abs=0.5)


@needs_librosa
def test_square_wave_has_no_even_harmonics(tones):
    result = timbre.harmonics(tones["square"], RATE)
    assert result["valid"] and result["even_odd_db"] < -40


def pluck(freq, seconds=0.6, seed=0):
    period = int(round(RATE / freq))
    excitation = np.zeros(int(seconds * RATE))
    excitation[:period] = np.random.default_rng(seed).uniform(-1, 1, period)
    a = np.zeros(period + 2)
    a[0], a[period], a[period + 1] = 1.0, -0.498, -0.498
    return lfilter([1.0], a, excitation)


@needs_librosa
def test_fixed_resonance_is_flagged_only_near_the_filter_with_a_di():
    notes = [82, 110, 147, 196, 247, 330, 123, 165, 220, 294]
    di = np.concatenate([0.2 * pluck(f, seed=i) for i, f in enumerate(notes)])
    b, a = iirpeak(1200, 5, RATE)
    out = di + 2.5 * lfilter(b, a, di)
    track = timbre.f0_track(di, RATE)
    peaks = resonance_peaks(out, RATE, track=track, reference=di)["peaks"]
    flagged = [p["freq_hz"] for p in peaks if p["fixed_resonance_candidate"]]
    assert flagged and all(1000 <= f <= 1450 for f in flagged)
    dry = resonance_peaks(di, RATE, track=track)["peaks"]
    assert not any(p["fixed_resonance_candidate"] for p in dry)


def test_io_and_ab_carry_p1_sections_json_safe():
    amps = STRONG_RANGE
    di = phrase(amps)
    a = np.concatenate([np.tanh(3 * di) * 0.5, np.zeros(int(1.5 * RATE))])
    b = np.concatenate([np.tanh(6 * di) * 0.4, np.zeros(int(1.5 * RATE))])
    rng = np.random.default_rng(7)
    a, b = a + rng.normal(0, 1e-5, a.size), b + rng.normal(0, 1e-5, b.size)
    io = analyze_io(di, a, RATE)
    assert io["alignment"]["verified"] and io["f0"]["source"] == "di"
    for key in ("envelope", "descriptors", "harmonics", "noise", "strength_response", "separation"):
        assert key in io, key
    assert io["strength_response"]["output"]["attack"]["slope"] < 1
    ab = analyze_ab(a, b, RATE, di=di)
    assert ab["paired_reference"] == "di"
    assert ab["strength_response"]["delta"]["attack"]["slope"] < 0
    json.dumps(io, allow_nan=False)
    json.dumps(ab, allow_nan=False)

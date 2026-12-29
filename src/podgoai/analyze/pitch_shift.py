"""Pitch Shifter and Octaver effect analyzer.

Quantifies pitch shifting and multi-octave generation:
- Pitch shift interval in semitones (-24 to +24 semitones)
- Microtonal detune in musical cents (-50 to +50 cents)
- Tracking latency (ms from dry attack to shifted output attack)
- Octave blend ratios: sub-octave (-1 Oct), dry direct, octave up (+1 Oct)
- Classification: "whammy_shift", "sub_octaver", "harmony_shifter", "detune_doubler"
"""
from __future__ import annotations

import math
from typing import TypedDict
import numpy as np


class PitchShiftResult(TypedDict):
    valid: bool
    shift_semitones: float | None     # Nominal semitone shift (e.g. +12.0, -7.0)
    detune_cents: float | None        # Fine detune error in cents
    dry_f0_hz: float | None           # Detected dry fundamental
    wet_f0_hz: float | None           # Shifted wet fundamental
    tracking_latency_ms: float | None # Pitch processing delay
    octave_mix: dict[str, float]      # {"sub_octave": %, "dry": %, "octave_up": %}
    effect_type: str                  # "whammy_shift", "sub_octaver", "harmony_shifter", "detune_doubler"


def _estimate_f0_autocorr(sig: np.ndarray, samplerate: int) -> float | None:
    """Robust fundamental frequency estimation using normalized autocorrelation."""
    x = np.asarray(sig, dtype=np.float64).reshape(-1)
    if len(x) < 2048:
        return None

    # Bandpass filter around guitar range (70 Hz to 1500 Hz) via rfft
    X = np.fft.rfft(x * np.hanning(len(x)))
    freqs = np.fft.rfftfreq(len(x), 1.0 / samplerate)
    X[(freqs < 60.0) | (freqs > 1800.0)] = 0.0
    x_filt = np.fft.irfft(X, len(x))

    size = 1 << (2 * len(x_filt) - 1).bit_length()
    F = np.fft.rfft(x_filt, size)
    ac = np.fft.irfft(F * np.conj(F), size)[: len(x_filt) // 2]
    ac /= (ac[0] + 1e-12)

    min_lag = int(samplerate / 1500.0)
    max_lag = int(samplerate / 65.0)
    if max_lag >= len(ac):
        max_lag = len(ac) - 2

    # Find highest peak in autocorrelation
    sub_ac = ac[min_lag:max_lag]
    if len(sub_ac) < 5:
        return None

    peak_local = int(np.argmax(sub_ac))
    peak_lag = min_lag + peak_local

    if ac[peak_lag] < 0.35:
        return None

    # Parabolic interpolation
    y1, y2, y3 = ac[peak_lag - 1], ac[peak_lag], ac[peak_lag + 1]
    denom = 2.0 * (y1 - 2.0 * y2 + y3)
    delta = (y1 - y3) / denom if abs(denom) > 1e-9 else 0.0
    exact_lag = peak_lag + delta

    return float(samplerate / exact_lag)


def analyze_pitch_shift(
    dry: np.ndarray,
    wet: np.ndarray,
    samplerate: int = 48000,
) -> PitchShiftResult:
    """Analyze pitch shifting ratio, cents detune, and octave synthesis."""
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")

    x = np.asarray(dry, dtype=np.float64).reshape(-1)
    y = np.asarray(wet, dtype=np.float64).reshape(-1)
    length = min(x.size, y.size)

    if length < samplerate * 0.4:
        return {
            "valid": False,
            "shift_semitones": None,
            "detune_cents": None,
            "dry_f0_hz": None,
            "wet_f0_hz": None,
            "tracking_latency_ms": None,
            "octave_mix": {},
            "effect_type": "insufficient_audio",
        }

    # Estimate F0 for dry and wet in stable mid section
    mid_start = int(length * 0.2)
    mid_end = int(length * 0.8)
    f0_dry = _estimate_f0_autocorr(x[mid_start:mid_end], samplerate)
    f0_wet = _estimate_f0_autocorr(y[mid_start:mid_end], samplerate)

    if f0_dry is None or f0_wet is None:
        return {
            "valid": False,
            "shift_semitones": None,
            "detune_cents": None,
            "dry_f0_hz": f0_dry,
            "wet_f0_hz": f0_wet,
            "tracking_latency_ms": None,
            "octave_mix": {},
            "effect_type": "no_pitch_lock",
        }

    # Ratio
    ratio = f0_wet / f0_dry
    total_cents = 1200.0 * math.log2(max(0.1, ratio))
    nominal_semitones = round(total_cents / 100.0)
    detune = round(total_cents - (nominal_semitones * 100.0), 1)

    # Octave mix estimation in Wet signal
    spec_wet = np.abs(np.fft.rfft(y[mid_start:mid_end] * np.hanning(mid_end - mid_start))) ** 2
    freqs = np.fft.rfftfreq(mid_end - mid_start, 1.0 / samplerate)
    df = samplerate / float(mid_end - mid_start)

    def _tone_power(target_f: float) -> float:
        idx = int(round(target_f / df))
        w = max(2, int(round(15.0 / df)))
        return float(np.sum(spec_wet[max(0, idx - w) : min(len(spec_wet), idx + w + 1)]))

    p_sub = _tone_power(f0_dry * 0.5)  # -1 Octave
    p_dry = _tone_power(f0_dry)        # Original Dry Pitch
    p_up  = _tone_power(f0_dry * 2.0)  # +1 Octave

    tot = p_sub + p_dry + p_up + 1e-12
    octave_mix = {
        "sub_octave_pct": round((p_sub / tot) * 100.0, 1),
        "dry_pitch_pct": round((p_dry / tot) * 100.0, 1),
        "octave_up_pct": round((p_up / tot) * 100.0, 1),
    }

    # Tracking latency estimation
    hop = max(1, int(samplerate * 0.002))
    n_hops = (mid_end - mid_start) // hop
    env_x = [np.sqrt(np.mean(x[mid_start + i * hop : mid_start + i * hop + hop] ** 2)) for i in range(n_hops)]
    env_y = [np.sqrt(np.mean(y[mid_start + i * hop : mid_start + i * hop + hop] ** 2)) for i in range(n_hops)]

    onset_x = np.argmax(np.diff(env_x)) * hop if len(env_x) > 2 else 0
    onset_y = np.argmax(np.diff(env_y)) * hop if len(env_y) > 2 else 0
    latency_ms = round(max(0.0, (onset_y - onset_x) / samplerate * 1000.0), 1)

    # Classification
    if abs(nominal_semitones) == 0 and abs(detune) > 5.0:
        effect_type = "detune_doubler"
    elif octave_mix["sub_octave_pct"] > 40.0:
        effect_type = "sub_octaver"
    elif abs(nominal_semitones) in (12, 24):
        effect_type = "whammy_octave"
    else:
        effect_type = "harmony_shifter"

    return {
        "valid": True,
        "shift_semitones": float(nominal_semitones),
        "detune_cents": detune,
        "dry_f0_hz": round(f0_dry, 1),
        "wet_f0_hz": round(f0_wet, 1),
        "tracking_latency_ms": latency_ms,
        "octave_mix": octave_mix,
        "effect_type": effect_type,
    }

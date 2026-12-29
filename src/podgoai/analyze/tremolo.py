"""Tremolo effect analyzer (Amplitude Modulation).

Quantifies volume-based periodic modulation:
- Tremolo Speed (Hz)
- Tremolo Depth (dB attenuation and percentage)
- LFO Waveform Shape: "sine" (smooth vintage), "triangle" (linear), "square" (stutter/slicer)
"""
from __future__ import annotations

import math
from typing import TypedDict
import numpy as np


class TremoloResult(TypedDict):
    valid: bool
    speed_hz: float | None       # Tremolo modulation rate in Hz
    depth_db: float | None       # Attenuation depth in dB
    depth_pct: float | None      # Modulation depth as percentage (0% to 100%)
    waveform: str                # "sine", "triangle", "square_slicer", "none"


def analyze_tremolo(
    signal: np.ndarray,
    samplerate: int = 48000,
    min_speed_hz: float = 0.5,
    max_speed_hz: float = 16.0,
) -> TremoloResult:
    """Analyze speed, depth, and LFO waveform shape of tremolo effect."""
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")

    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    if x.size < samplerate * 0.8:
        return {
            "valid": False,
            "speed_hz": None,
            "depth_db": None,
            "depth_pct": None,
            "waveform": "insufficient_audio",
        }

    # Short-time RMS envelope at 5ms resolution (200 Hz frame rate)
    hop = max(1, int(samplerate * 0.005))
    win = max(1, int(samplerate * 0.010))
    n_hops = (x.size - win) // hop + 1
    if n_hops < 40:
        return {
            "valid": False,
            "speed_hz": None,
            "depth_db": None,
            "depth_pct": None,
            "waveform": "insufficient_frames",
        }

    env = np.zeros(n_hops, dtype=np.float64)
    for i in range(n_hops):
        seg = x[i * hop : i * hop + win]
        env[i] = np.sqrt(np.mean(seg * seg))

    peak_env = float(np.max(env))
    if peak_env < 1e-5:
        return {
            "valid": False,
            "speed_hz": None,
            "depth_db": None,
            "depth_pct": None,
            "waveform": "silent_signal",
        }

    # Remove DC trend
    env_detrend = env - np.mean(env)

    # Autocorrelation of envelope
    size = 1 << (2 * len(env_detrend) - 1).bit_length()
    E = np.fft.rfft(env_detrend, size)
    ac = np.fft.irfft(E * np.conj(E), size)[: len(env_detrend)]
    ac /= (ac[0] + 1e-12)

    env_fs = samplerate / float(hop)  # 200 Hz
    min_lag = max(2, int(env_fs / max_speed_hz))
    max_lag = min(len(ac) - 1, int(env_fs / min_speed_hz))

    speed_hz = None
    lfo_strength = 0.0
    for lag in range(min_lag, max_lag - 1):
        if ac[lag] > 0.25 and ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1]:
            # Parabolic interpolation
            y1, y2, y3 = ac[lag - 1], ac[lag], ac[lag + 1]
            denom = 2.0 * (y1 - 2.0 * y2 + y3)
            delta = (y1 - y3) / denom if abs(denom) > 1e-9 else 0.0
            exact_lag = lag + delta
            speed_hz = env_fs / exact_lag
            lfo_strength = float(y2)
            break

    if speed_hz is None or lfo_strength < 0.30:
        return {
            "valid": False,
            "speed_hz": None,
            "depth_db": None,
            "depth_pct": None,
            "waveform": "none",
        }

    # Depth: 95th percentile vs 5th percentile of envelope
    p_high = float(np.percentile(env, 95))
    p_low = float(np.percentile(env, 5)) + 1e-12

    depth_db = round(20.0 * math.log10(p_high / p_low), 2)
    depth_pct = round(max(0.0, min(100.0, (1.0 - p_low / p_high) * 100.0)), 1)

    # Waveform shape classification via envelope harmonics
    # Single LFO period extraction
    period_samples = int(round(env_fs / speed_hz))
    if period_samples >= 8 and len(env_detrend) >= period_samples * 2:
        lfo_fft = np.abs(np.fft.rfft(env_detrend[: period_samples * 4]))
        # 1st harmonic (speed_hz) vs 3rd harmonic (3 * speed_hz)
        # Square wave has strong 3rd harmonic (~1/3 = 33% of 1st)
        h1 = lfo_fft[4] if len(lfo_fft) > 4 else 1.0
        h3 = lfo_fft[12] if len(lfo_fft) > 12 else 0.0
        h3_ratio = float(h3 / (h1 + 1e-12))
        if h3_ratio > 0.25 and depth_db > 15.0:
            waveform = "square_slicer"
        elif h3_ratio > 0.12:
            waveform = "triangle"
        else:
            waveform = "sine"
    else:
        waveform = "sine"

    return {
        "valid": True,
        "speed_hz": round(speed_hz, 2),
        "depth_db": depth_db,
        "depth_pct": depth_pct,
        "waveform": waveform,
    }

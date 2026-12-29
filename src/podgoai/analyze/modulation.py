"""Modulation effects analyzer (Chorus, Flanger, Phaser, Vibrato).

Quantifies LFO-based time/phase modulation:
- LFO Modulation Rate (Hz)
- Modulation Depth (cents / pitch deviation)
- Comb filter notch depth (dB) and density
- Stereo Phase Spread (degrees) for stereo chorus
- Classification: "chorus", "flanger", "phaser", "vibrato"
"""
from __future__ import annotations

import math
from typing import TypedDict
import numpy as np


class ModulationResult(TypedDict):
    valid: bool
    lfo_rate_hz: float | None        # LFO speed (e.g. 0.2 Hz to 10 Hz)
    depth_cents: float | None        # Pitch variation range in musical cents
    comb_depth_db: float | None      # Peak-to-notch contrast in dB
    stereo_spread_deg: float | None  # Phase offset between L and R (0 to 180 deg)
    effect_type: str                 # "chorus", "flanger", "phaser", "vibrato", "none"


def analyze_modulation(
    signal: np.ndarray,
    samplerate: int = 48000,
    min_rate_hz: float = 0.1,
    max_rate_hz: float = 12.0,
) -> ModulationResult:
    """Analyze LFO rate, pitch depth, and comb filtering in modulation effects."""
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")

    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 2 and sig.shape[1] >= 2:
        is_stereo = True
        mono = 0.5 * (sig[:, 0] + sig[:, 1])
    else:
        is_stereo = False
        mono = sig.reshape(-1)

    length = mono.size
    min_samples = int(samplerate * 1.0)  # At least 1 second
    if length < min_samples:
        return {
            "valid": False,
            "lfo_rate_hz": None,
            "depth_cents": None,
            "comb_depth_db": None,
            "stereo_spread_deg": None,
            "effect_type": "insufficient_audio",
        }

    # Short-time spectral centroid trajectory to trace LFO sweeping
    hop = max(1, int(samplerate * 0.010))  # 10 ms hop (100 Hz sampling of LFO)
    n_fft = 2048
    n_frames = (length - n_fft) // hop + 1
    if n_frames < 50:
        return {
            "valid": False,
            "lfo_rate_hz": None,
            "depth_cents": None,
            "comb_depth_db": None,
            "stereo_spread_deg": None,
            "effect_type": "insufficient_frames",
        }

    window = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / samplerate)
    centroids = np.zeros(n_frames, dtype=np.float64)
    flatness = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        seg = mono[i * hop : i * hop + n_fft] * window
        mag = np.abs(np.fft.rfft(seg))
        power = mag * mag
        tot_p = np.sum(power) + 1e-12
        centroids[i] = np.sum(freqs * power) / tot_p

        # Geometric mean / Arithmetic mean for spectral flatness
        g_mean = np.exp(np.mean(np.log(np.maximum(power, 1e-12))))
        a_mean = np.mean(power) + 1e-12
        flatness[i] = g_mean / a_mean

    # Remove DC drift from centroid trajectory
    c_detrend = centroids - np.mean(centroids)

    # Autocorrelation of centroid oscillation to find LFO rate
    size = 1 << (2 * len(c_detrend) - 1).bit_length()
    C = np.fft.rfft(c_detrend, size)
    ac = np.fft.irfft(C * np.conj(C), size)[: len(c_detrend)]
    ac /= (ac[0] + 1e-12)

    lfo_fs = samplerate / float(hop)  # ~100 Hz
    min_lag = max(2, int(lfo_fs / max_rate_hz))
    max_lag = min(len(ac) - 1, int(lfo_fs / min_rate_hz))

    lfo_rate = None
    lfo_strength = 0.0
    for lag in range(min_lag, max_lag - 1):
        if ac[lag] > 0.20 and ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1]:
            # Parabolic interpolation for exact lag
            y1, y2, y3 = ac[lag - 1], ac[lag], ac[lag + 1]
            denom = 2.0 * (y1 - 2.0 * y2 + y3)
            delta = (y1 - y3) / denom if abs(denom) > 1e-9 else 0.0
            exact_lag = lag + delta
            lfo_rate = lfo_fs / exact_lag
            lfo_strength = float(y2)
            break

    # Comb notch depth: examine ratio of max to min in spectrum
    avg_spec = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for i in range(min(n_frames, 100)):
        seg = mono[i * hop : i * hop + n_fft] * window
        avg_spec += np.abs(np.fft.rfft(seg)) ** 2
    avg_spec /= min(n_frames, 100)

    # Notch contrast in mid-frequencies (500 Hz to 4000 Hz)
    mid_mask = (freqs >= 500.0) & (freqs <= 4000.0)
    mid_spec = avg_spec[mid_mask]
    if len(mid_spec) > 10:
        p_max = np.percentile(mid_spec, 90)
        p_min = np.percentile(mid_spec, 10) + 1e-12
        comb_depth_db = round(10.0 * math.log10(p_max / p_min), 2)
    else:
        comb_depth_db = 0.0

    # Pitch variation depth in cents
    c_std = float(np.std(centroids))
    c_mean = float(np.mean(centroids)) + 1e-12
    # Fractional variation converted to cents (1200 * log2(1 + delta))
    depth_cents = round(1200.0 * math.log2(max(1.001, 1.0 + 2.0 * (c_std / c_mean))), 1)

    # Stereo phase spread
    stereo_spread = None
    if is_stereo:
        left = sig[:, 0]
        right = sig[:, 1]
        dot = np.dot(left, right)
        norm_l = np.linalg.norm(left) + 1e-12
        norm_r = np.linalg.norm(right) + 1e-12
        cos_theta = max(-1.0, min(1.0, dot / (norm_l * norm_r)))
        stereo_spread = round(float(math.degrees(math.acos(cos_theta))), 1)

    # Classification
    if lfo_rate is None or lfo_strength < 0.25:
        effect_type = "none"
        valid = False
    elif depth_cents > 45.0:
        effect_type = "vibrato"
        valid = True
    elif comb_depth_db > 12.0 and depth_cents < 15.0:
        effect_type = "flanger"
        valid = True
    elif comb_depth_db > 8.0 and depth_cents < 15.0:
        effect_type = "phaser"
        valid = True
    else:
        effect_type = "chorus"
        valid = True

    return {
        "valid": valid,
        "lfo_rate_hz": round(lfo_rate, 2) if lfo_rate is not None else None,
        "depth_cents": depth_cents if valid else None,
        "comb_depth_db": comb_depth_db if valid else None,
        "stereo_spread_deg": stereo_spread,
        "effect_type": effect_type,
    }

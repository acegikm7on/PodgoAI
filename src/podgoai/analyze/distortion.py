"""Harmonic distortion and clipping profile analysis (THD, THD+N, Even/Odd ratio).

Quantifies non-linear saturation characteristics of overdrive/distortion pedals and tube amps:
- Fundamental energy (f0)
- Even harmonics (2nd, 4th, ...): Asymmetric clipping, tube warmth
- Odd harmonics (3rd, 5th, ...): Symmetric hard clipping, TS808/fuzz bite
- THD (Total Harmonic Distortion %) and Even-to-Odd ratio
"""
from __future__ import annotations

import math
from typing import TypedDict
import numpy as np


class DistortionProfile(TypedDict):
    valid: bool
    fundamental_hz: float | None
    thd_percent: float | None
    thd_n_db: float | None
    even_odd_ratio: float | None
    harmonic_powers_db: dict[str, float]  # h1, h2, h3, h4, h5 relative to fundamental
    character: str  # "clean", "warm_asymmetric", "harsh_symmetric", "heavy_distortion"


def analyze_harmonic_distortion(
    signal: np.ndarray,
    samplerate: int = 48000,
    f0_hint: float | None = None,
    n_fft: int = 4096,
    max_harmonic: int = 7,
) -> DistortionProfile:
    """Analyze fundamental and harmonic series up to max_harmonic."""
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")

    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    if x.size < n_fft:
        return {
            "valid": False,
            "fundamental_hz": None,
            "thd_percent": None,
            "thd_n_db": None,
            "even_odd_ratio": None,
            "harmonic_powers_db": {},
            "character": "invalid_length",
        }

    # Average spectrum across active frames
    window = np.hanning(n_fft)
    hop = n_fft // 2
    n_frames = (x.size - n_fft) // hop + 1
    if n_frames <= 0:
        n_frames = 1

    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for i in range(n_frames):
        seg = x[i * hop : i * hop + n_fft] * window
        psd += np.abs(np.fft.rfft(seg)) ** 2
    psd /= n_frames

    freqs = np.fft.rfftfreq(n_fft, 1.0 / samplerate)
    df = samplerate / float(n_fft)

    # 1. Identify Fundamental f0
    if f0_hint is not None and f0_hint > 40.0:
        f0 = f0_hint
    else:
        # Search peak in guitar fundamental range (70 Hz to 1200 Hz)
        mask = (freqs >= 70.0) & (freqs <= 1200.0)
        idx_range = np.where(mask)[0]
        if len(idx_range) == 0:
            return {
                "valid": False,
                "fundamental_hz": None,
                "thd_percent": None,
                "thd_n_db": None,
                "even_odd_ratio": None,
                "harmonic_powers_db": {},
                "character": "no_fundamental",
            }
        peak_idx = idx_range[int(np.argmax(psd[idx_range]))]
        f0 = float(freqs[peak_idx])

    # Bandwidth around harmonics for integration (+/- 1.5 bins)
    half_width = max(2, int(round(1.5 * (f0 / 100.0))))

    def _band_power(target_f: float) -> float:
        center_idx = int(round(target_f / df))
        if center_idx >= len(psd):
            return 0.0
        start = max(0, center_idx - half_width)
        end = min(len(psd), center_idx + half_width + 1)
        return float(np.sum(psd[start:end]))

    p1 = _band_power(f0)
    if p1 <= 1e-15:
        return {
            "valid": False,
            "fundamental_hz": round(f0, 1),
            "thd_percent": None,
            "thd_n_db": None,
            "even_odd_ratio": None,
            "harmonic_powers_db": {},
            "character": "silent_fundamental",
        }

    # Extract harmonic powers
    harmonics: list[float] = [p1]
    even_sum = 0.0
    odd_sum = 0.0
    harmonic_db: dict[str, float] = {"h1": 0.0}

    for h in range(2, max_harmonic + 1):
        fh = f0 * h
        if fh >= (samplerate / 2.0) - 200.0:
            break
        ph = _band_power(fh)
        harmonics.append(ph)
        if h % 2 == 0:
            even_sum += ph
        else:
            odd_sum += ph
        ratio_db = 10.0 * math.log10(max(ph, 1e-15) / p1)
        harmonic_db[f"h{h}"] = round(ratio_db, 2)

    total_harmonic_power = sum(harmonics[1:])
    thd_ratio = math.sqrt(total_harmonic_power / p1)
    thd_pct = round(thd_ratio * 100.0, 2)

    # THD+N
    total_audio_power = float(np.sum(psd[(freqs >= 40.0) & (freqs < 20000.0)]))
    noise_and_harmonics = max(1e-15, total_audio_power - p1)
    thd_n_db = round(10.0 * math.log10(noise_and_harmonics / (total_audio_power + 1e-15)), 2)

    # Even / Odd ratio
    if odd_sum > 1e-15:
        even_odd = round(even_sum / odd_sum, 3)
    else:
        even_odd = 99.0 if even_sum > 1e-15 else 1.0

    # Qualitative Character Tag
    if thd_pct < 1.0:
        character = "clean"
    elif even_odd > 1.3:
        character = "warm_asymmetric"
    elif even_odd < 0.8:
        character = "harsh_symmetric"
    elif thd_pct > 25.0:
        character = "heavy_distortion"
    else:
        character = "moderate_distortion"

    return {
        "valid": True,
        "fundamental_hz": round(f0, 1),
        "thd_percent": thd_pct,
        "thd_n_db": thd_n_db,
        "even_odd_ratio": even_odd,
        "harmonic_powers_db": harmonic_db,
        "character": character,
    }

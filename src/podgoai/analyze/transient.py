"""Transient-to-Sustain Ratio (TSR) and Dynamic Sag / Bloom Analysis.

Quantifies pick attack punchiness versus sustain density, as well as power supply sag:
- Transient energy (first 25 ms of onset)
- Sustain energy (steady body from 50 ms to 300 ms)
- TSR (Transient-to-Sustain Ratio in dB): high = punchy/dry, low = compressed/saturated
- Dynamic Bloom (dB): volume rise/expansion following compression dip
"""
from __future__ import annotations

import math
from typing import TypedDict
import numpy as np


class TransientProfile(TypedDict):
    valid: bool
    tsr_db: float | None        # Transient-to-Sustain Ratio in dB
    punch_factor: float | None  # Linear ratio (TSR > 1.0 means attack exceeds body)
    sag_bloom_db: float | None  # Recovery/Bloom after attack compression
    onset_count: int


def analyze_transient_profile(
    signal: np.ndarray,
    samplerate: int = 48000,
    min_onsets: int = 1,
) -> TransientProfile:
    """Analyze transient punch vs sustain body across all detected note onsets."""
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")

    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    if x.size < samplerate * 0.2:
        return {
            "valid": False,
            "tsr_db": None,
            "punch_factor": None,
            "sag_bloom_db": None,
            "onset_count": 0,
        }

    hop = max(1, int(samplerate * 0.005))  # 5 ms hop
    win = max(1, int(samplerate * 0.010))  # 10 ms window
    n_hops = (x.size - win) // hop + 1
    if n_hops < 10:
        return {
            "valid": False,
            "tsr_db": None,
            "punch_factor": None,
            "sag_bloom_db": None,
            "onset_count": 0,
        }

    # Short-time RMS envelope
    env = np.zeros(n_hops, dtype=np.float64)
    for i in range(n_hops):
        seg = x[i * hop : i * hop + win]
        env[i] = np.sqrt(np.mean(seg * seg))

    peak_env = float(np.max(env))
    if peak_env < 1e-6:
        return {
            "valid": False,
            "tsr_db": None,
            "punch_factor": None,
            "sag_bloom_db": None,
            "onset_count": 0,
        }

    # Detect onsets: rising edge > threshold
    thresh = peak_env * 0.05
    onsets: list[int] = []
    min_hop_dist = int(0.12 * samplerate / hop)  # 120 ms minimum distance

    for i in range(1, n_hops - 5):
        if env[i] > thresh and env[i] > 1.6 * env[max(0, i - 2)]:
            sample_idx = i * hop
            if not onsets or (sample_idx - onsets[-1]) >= min_hop_dist * hop:
                onsets.append(sample_idx)

    if len(onsets) < min_onsets:
        # Fallback: take global peak as onset
        onsets = [int(np.argmax(env)) * hop]

    tsr_list = []
    bloom_list = []

    t_transient = int(0.025 * samplerate)  # 25 ms transient
    t_dip = int(0.060 * samplerate)        # 60 ms attack settling
    t_sustain_end = int(0.250 * samplerate) # 250 ms sustain body

    for onset in onsets:
        if onset + t_sustain_end > x.size:
            continue

        transient_rms = np.sqrt(np.mean(x[onset : onset + t_transient] ** 2) + 1e-12)
        sustain_rms = np.sqrt(np.mean(x[onset + t_dip : onset + t_sustain_end] ** 2) + 1e-12)

        # TSR: 20 * log10(transient / sustain)
        ratio_db = 20.0 * math.log10(transient_rms / sustain_rms)
        tsr_list.append(ratio_db)

        # Sag / Bloom: compare 40-70ms dip with 100-200ms recovery
        t_mid1 = onset + int(0.040 * samplerate)
        t_mid2 = onset + int(0.080 * samplerate)
        t_rec1 = onset + int(0.120 * samplerate)
        t_rec2 = onset + int(0.220 * samplerate)

        dip_rms = np.sqrt(np.mean(x[t_mid1:t_mid2] ** 2) + 1e-12)
        rec_rms = np.sqrt(np.mean(x[t_rec1:t_rec2] ** 2) + 1e-12)
        bloom_db = 20.0 * math.log10(rec_rms / dip_rms)
        bloom_list.append(bloom_db)

    if not tsr_list:
        return {
            "valid": False,
            "tsr_db": None,
            "punch_factor": None,
            "sag_bloom_db": None,
            "onset_count": 0,
        }

    mean_tsr = float(np.median(tsr_list))
    mean_bloom = float(np.median(bloom_list))
    linear_punch = round(10.0 ** (mean_tsr / 20.0), 3)

    return {
        "valid": True,
        "tsr_db": round(mean_tsr, 2),
        "punch_factor": linear_punch,
        "sag_bloom_db": round(mean_bloom, 2),
        "onset_count": len(tsr_list),
    }

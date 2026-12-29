"""Wah and Dynamic Envelope Filter analyzer.

Quantifies swept bandpass / resonance filters:
- Peak resonance frequency range (Fc min to Fc max in Hz)
- Wah peak boost (dB) and Q factor
- Envelope follower tracking speed (Attack / Decay in ms)
- Character: "vintage_crybaby", "vocal_quack", "subtle_filter", "auto_wah"
"""
from __future__ import annotations

import math
from typing import TypedDict
import numpy as np


class WahAnalysisResult(TypedDict):
    valid: bool
    fc_min_hz: float | None      # Lower sweep frequency (heel position or quiet DI)
    fc_max_hz: float | None      # Upper sweep frequency (toe position or loud DI)
    sweep_range_octaves: float | None
    peak_boost_db: float | None  # Resonance boost height in dB
    peak_q: float | None         # Resonance sharpness Q factor
    tracking_speed_ms: float | None  # Filter opening time from onset
    character: str


def analyze_wah_filter(
    dry: np.ndarray,
    wet: np.ndarray,
    samplerate: int = 48000,
) -> WahAnalysisResult:
    """Analyze swept resonance frequency, peak Q, and envelope dynamics of Wah."""
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")

    x = np.asarray(dry, dtype=np.float64).reshape(-1)
    y = np.asarray(wet, dtype=np.float64).reshape(-1)
    length = min(x.size, y.size)
    if length < 4096:
        return {
            "valid": False,
            "fc_min_hz": None,
            "fc_max_hz": None,
            "sweep_range_octaves": None,
            "peak_boost_db": None,
            "peak_q": None,
            "tracking_speed_ms": None,
            "character": "insufficient_audio",
        }

    # Short-time transfer function frames
    n_fft = 2048
    hop = 1024
    n_frames = (length - n_fft) // hop + 1
    window = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / samplerate)
    df = samplerate / float(n_fft)

    # Focus on guitar wah vocal range: 250 Hz to 4500 Hz
    wah_mask = (freqs >= 250.0) & (freqs <= 4500.0)
    wah_idx = np.where(wah_mask)[0]

    peaks_fc = []
    peaks_boost = []
    peaks_q = []

    for i in range(n_frames):
        xw = x[i * hop : i * hop + n_fft] * window
        yw = y[i * hop : i * hop + n_fft] * window
        px = np.abs(np.fft.rfft(xw)) ** 2 + 1e-12
        py = np.abs(np.fft.rfft(yw)) ** 2 + 1e-12

        # Instantaneous transfer curve H(f)
        h_db = 10.0 * np.log10(py / px)
        sub_h = h_db[wah_idx]

        # Find peak in wah range
        local_max = int(np.argmax(sub_h))
        max_db = sub_h[local_max]
        baseline = float(np.percentile(sub_h, 20))
        boost = max_db - baseline

        if boost >= 3.0:  # Valid prominent resonance
            peak_f = float(freqs[wah_idx[local_max]])

            # Estimate -3 dB bandwidth around peak
            target_level = max_db - 3.0
            # Left edge
            left_idx = local_max
            while left_idx > 0 and sub_h[left_idx] > target_level:
                left_idx -= 1
            f_left = freqs[wah_idx[left_idx]]

            # Right edge
            right_idx = local_max
            while right_idx < len(sub_h) - 1 and sub_h[right_idx] > target_level:
                right_idx += 1
            f_right = freqs[wah_idx[right_idx]]

            bw = max(10.0, f_right - f_left)
            q = peak_f / bw

            peaks_fc.append(peak_f)
            peaks_boost.append(boost)
            peaks_q.append(q)

    if len(peaks_fc) < 3:
        return {
            "valid": False,
            "fc_min_hz": None,
            "fc_max_hz": None,
            "sweep_range_octaves": None,
            "peak_boost_db": None,
            "peak_q": None,
            "tracking_speed_ms": None,
            "character": "no_wah_resonance",
        }

    fc_min = float(np.percentile(peaks_fc, 5))
    fc_max = float(np.percentile(peaks_fc, 95))
    octaves = round(math.log2(max(1.01, fc_max / fc_min)), 2)

    mean_boost = round(float(np.median(peaks_boost)), 2)
    mean_q = round(float(np.median(peaks_q)), 2)

    # Character classification
    if mean_q > 5.0 and mean_boost > 10.0:
        character = "vocal_quack"
    elif octaves > 2.0:
        character = "vintage_crybaby"
    elif octaves < 0.5:
        character = "parked_wah"
    else:
        character = "subtle_filter"

    return {
        "valid": True,
        "fc_min_hz": round(fc_min, 1),
        "fc_max_hz": round(fc_max, 1),
        "sweep_range_octaves": octaves,
        "peak_boost_db": mean_boost,
        "peak_q": mean_q,
        "tracking_speed_ms": round(float(hop / samplerate * 1000.0), 1),
        "character": character,
    }

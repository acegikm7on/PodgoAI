"""Continuous FFT Transfer Function, Parametric Peak/Q Detection, and ISO Band Bank.

Provides high-resolution spectral transfer analysis:
1. Continuous Transfer Function H(f) = Y(f) / X(f) and Coherence.
2. Parametric Peak & Notch detection (Center Frequency, Gain dB, Bandwidth, and Q factor).
3. Seamless downsampling / projection to ISO 31-band (1/3 octave) and 10-band Graphic EQ.
"""
from __future__ import annotations

import math
from typing import TypedDict
import numpy as np
from podgoai.analyze.weighting import metadata as weighting_metadata


# ISO 266 Standard 1/3-Octave (31-Band) Center Frequencies in Hz
ISO_31_BANDS: tuple[float, ...] = (
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0,
    200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
    2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0, 20000.0
)

# Standard 1-Octave (10-Band) Graphic EQ Center Frequencies in Hz (Line 6 POD Go / ISO)
ISO_10_BANDS: tuple[float, ...] = (
    31.25, 62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0
)


class ParametricPeak(TypedDict):
    kind: str             # "peak" (boost) or "notch" (cut)
    freq_hz: float        # Center frequency Fc (sub-bin interpolated)
    gain_db: float        # Peak gain / cut in dB relative to baseline
    bandwidth_hz: float   # -3 dB bandwidth delta_f
    q_factor: float       # Quality factor Q = Fc / delta_f
    coherence: float      # Transfer coherence at peak (0.0 to 1.0)


class TransferFunctionResult(TypedDict):
    freqs: list[float]              # High-resolution frequency axis (Hz)
    gain_db: list[float]            # Continuous transfer response 20*log10(|H(f)|)
    coherence: list[float]          # Frequency-dependent coherence gamma^2(f)
    parametric_peaks: list[ParametricPeak]  # Detected resonance peaks and notches
    third_octave_31: dict[str, float]      # 31-band 1/3-octave dB levels
    graphic_eq_10: dict[str, float]        # 10-band 1-octave Graphic EQ dB levels
    frequency_weighting: dict             # evaluation profile; raw response unchanged


def compute_transfer_function(
    dry: np.ndarray,
    wet: np.ndarray,
    samplerate: int = 48000,
    n_fft: int = 4096,
    hop_length: int = 2048,
    min_freq: float = 20.0,
    max_freq: float = 20000.0,
) -> TransferFunctionResult:
    """Calculate continuous frequency response H(f) and coherence between input (dry) and output (wet)."""
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")
    x = np.asarray(dry, dtype=np.float64).reshape(-1)
    y = np.asarray(wet, dtype=np.float64).reshape(-1)
    length = min(x.size, y.size)
    if length < n_fft:
        raise ValueError(f"Signal length ({length}) is smaller than n_fft ({n_fft})")

    x = x[:length]
    y = y[:length]

    # STFT with Hann window
    window = np.hanning(n_fft)
    window_norm = float(np.sum(window**2)) + 1e-12

    n_frames = (length - n_fft) // hop_length + 1
    pxx = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    pyy = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    pxy = np.zeros(n_fft // 2 + 1, dtype=np.complex128)

    for i in range(n_frames):
        start = i * hop_length
        xw = x[start : start + n_fft] * window
        yw = y[start : start + n_fft] * window
        X = np.fft.rfft(xw)
        Y = np.fft.rfft(yw)
        pxx += np.abs(X)**2
        pyy += np.abs(Y)**2
        pxy += Y * np.conj(X)

    pxx /= (n_frames * window_norm)
    pyy /= (n_frames * window_norm)
    pxy /= (n_frames * window_norm)

    # Cross-spectral transfer function H1(f) = Pxy / Pxx
    # H1 minimizes uncorrelated output noise / nonlinear residue
    eps = 1e-12
    h1 = np.abs(pxy) / (pxx + eps)
    gain_db = 20.0 * np.log10(np.maximum(h1, 1e-6))

    # Coherence gamma^2(f) = |Pxy|^2 / (Pxx * Pyy)
    coherence = (np.abs(pxy)**2) / ((pxx + eps) * (pyy + eps))
    coherence = np.clip(coherence, 0.0, 1.0)

    freqs = np.fft.rfftfreq(n_fft, 1.0 / samplerate)

    # Filter to active audible frequency band
    mask = (freqs >= min_freq) & (freqs <= max_freq)
    active_freqs = freqs[mask]
    active_gain = gain_db[mask]
    active_coh = coherence[mask]

    # Detect parametric peaks (Center freq, Gain, Q factor)
    peaks = detect_parametric_peaks(active_freqs, active_gain, active_coh)

    # Project to 31-band and 10-band banks
    third_oct = to_third_octave_bands(active_freqs, active_gain)
    graph_10 = to_graphic_eq_10_bands(active_freqs, active_gain)

    return {
        "freqs": [round(float(f), 1) for f in active_freqs],
        "gain_db": [round(float(g), 2) for g in active_gain],
        "coherence": [round(float(c), 3) for c in active_coh],
        "parametric_peaks": peaks,
        "third_octave_31": third_oct,
        "graphic_eq_10": graph_10,
        "frequency_weighting": weighting_metadata(),
    }


def detect_parametric_peaks(
    freqs: np.ndarray,
    gain_db: np.ndarray,
    coherence: np.ndarray | None = None,
    min_prominence_db: float = 1.2,
    min_q: float = 0.3,
    max_q: float = 25.0,
) -> list[ParametricPeak]:
    """Find resonance peaks and notches with sub-bin center frequency, gain, and Q-factor."""
    if len(freqs) < 5 or len(gain_db) < 5:
        return []

    f = np.asarray(freqs, dtype=np.float64)
    g = np.asarray(gain_db, dtype=np.float64)
    c = np.asarray(coherence, dtype=np.float64) if coherence is not None else np.ones_like(g)

    # Smooth curve with a 3-point moving average to suppress single-bin noise jitter
    smooth_g = np.copy(g)
    smooth_g[1:-1] = 0.25 * g[:-2] + 0.5 * g[1:-1] + 0.25 * g[2:]

    results: list[ParametricPeak] = []

    def _analyze_extrema(is_peak: bool):
        curve = smooth_g if is_peak else -smooth_g
        raw_curve = g if is_peak else -g

        for i in range(2, len(curve) - 2):
            # Check local maximum
            if not (curve[i] > curve[i - 1] and curve[i] >= curve[i + 1]):
                continue

            # Estimate local baseline / valley floor within a 1/2 octave window
            f_center = f[i]
            low_f = f_center * (2.0 ** -0.5)
            high_f = f_center * (2.0 ** 0.5)
            win_idx = np.where((f >= low_f) & (f <= high_f))[0]
            if len(win_idx) < 3:
                continue

            baseline = float(np.min(curve[win_idx]))
            prominence = float(curve[i] - baseline)
            if prominence < min_prominence_db:
                continue

            # Sub-bin parabolic interpolation for precision peak and gain
            y1, y2, y3 = float(raw_curve[i - 1]), float(raw_curve[i]), float(raw_curve[i + 1])
            denom = 2.0 * (y1 - 2.0 * y2 + y3)
            delta = 0.0
            if abs(denom) > 1e-9:
                delta = float((y1 - y3) / denom)
                delta = max(-0.8, min(0.8, delta))

            df = (f[i + 1] - f[i - 1]) / 2.0
            exact_fc = float(f[i] + delta * df)
            exact_gain = float(y2 - 0.25 * (y1 - y3) * delta)
            if not is_peak:
                exact_gain = -exact_gain

            # Find -3 dB bandwidth crossing points (relative to peak amplitude)
            target_level = curve[i] - 3.0

            # Left crossing
            f_left = f[max(0, i - 1)]
            for left_i in range(i, max(0, i - 100), -1):
                if curve[left_i] <= target_level:
                    # Linear interpolation
                    ratio = (target_level - curve[left_i]) / (curve[left_i + 1] - curve[left_i] + 1e-9)
                    f_left = f[left_i] + ratio * (f[left_i + 1] - f[left_i])
                    break
            else:
                f_left = f[win_idx[0]]

            # Right crossing
            f_right = f[min(len(f) - 1, i + 1)]
            for right_i in range(i, min(len(f), i + 100)):
                if curve[right_i] <= target_level:
                    ratio = (target_level - curve[right_i]) / (curve[right_i - 1] - curve[right_i] + 1e-9)
                    f_right = f[right_i] - ratio * (f[right_i] - f[right_i - 1])
                    break
            else:
                f_right = f[win_idx[-1]]

            bw = max(1.0, float(abs(f_right - f_left)))
            q = float(exact_fc / bw)
            if not (min_q <= q <= max_q):
                continue

            coh_val = float(c[i])
            results.append({
                "kind": "peak" if is_peak else "notch",
                "freq_hz": round(exact_fc, 1),
                "gain_db": round(exact_gain, 2),
                "bandwidth_hz": round(bw, 1),
                "q_factor": round(q, 2),
                "coherence": round(coh_val, 3),
            })

    # Detect both peaks (boosts) and notches (cuts)
    _analyze_extrema(is_peak=True)
    _analyze_extrema(is_peak=False)

    # Sort by prominence/gain absolute magnitude descending
    results.sort(key=lambda p: abs(p["gain_db"]), reverse=True)
    return results


def _format_band_label(fc: float) -> str:
    """Format center frequency into standard readable string label."""
    if fc < 1000.0:
        return f"{fc:.1f}hz" if fc != int(fc) else f"{int(fc)}hz"
    k = fc / 1000.0
    return f"{k:.2f}".rstrip("0").rstrip(".") + "khz"


def to_third_octave_bands(freqs: np.ndarray, gain_db: np.ndarray) -> dict[str, float]:
    """Project high-resolution frequency response onto ISO 31-band (1/3 octave) filter bank."""
    f = np.asarray(freqs, dtype=np.float64)
    g = np.asarray(gain_db, dtype=np.float64)
    res: dict[str, float] = {}

    factor = 2.0 ** (1.0 / 6.0)  # 1/6 octave each side for 1/3 octave band
    for fc in ISO_31_BANDS:
        f_low = fc / factor
        f_high = fc * factor
        mask = (f >= f_low) & (f < f_high)
        if np.any(mask):
            mean_db = float(np.mean(g[mask]))
        else:
            nearest_idx = int(np.argmin(np.abs(f - fc)))
            mean_db = float(g[nearest_idx])
        res[_format_band_label(fc)] = round(mean_db, 2)
    return res


def to_graphic_eq_10_bands(freqs: np.ndarray, gain_db: np.ndarray) -> dict[str, float]:
    """Project high-resolution frequency response onto standard 10-band Graphic EQ (1-octave)."""
    f = np.asarray(freqs, dtype=np.float64)
    g = np.asarray(gain_db, dtype=np.float64)
    res: dict[str, float] = {}

    factor = 2.0 ** 0.5  # 1/2 octave each side for 1-octave band
    for fc in ISO_10_BANDS:
        f_low = fc / factor
        f_high = fc * factor
        mask = (f >= f_low) & (f < f_high)
        if np.any(mask):
            mean_db = float(np.mean(g[mask]))
        else:
            nearest_idx = int(np.argmin(np.abs(f - fc)))
            mean_db = float(g[nearest_idx])
        res[_format_band_label(fc)] = round(mean_db, 2)
    return res

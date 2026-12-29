"""Reverb impulse-response deconvolution and ISO 3382 acoustic metrics (no audio I/O)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal, stats

_MIN_SAMPLES = 2048
_MIN_BAND_R2 = 0.80


def _next_pow2(n: int) -> int:
    return 1 << max(1, (n - 1).bit_length())


def estimate_rir(
    dry: np.ndarray,
    wet: np.ndarray,
    samplerate: int,
    *,
    reg: float = 1e-5,
    max_ir_seconds: float = 3.0,
) -> tuple[np.ndarray, float]:
    """Estimate the reverb impulse response from a Dry/Wet pair via Wiener deconvolution."""
    x = np.asarray(dry, dtype=np.float64).reshape(-1)
    y = np.asarray(wet, dtype=np.float64).reshape(-1)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    nfft = _next_pow2(n)
    X = np.fft.rfft(x, n=nfft)
    Y = np.fft.rfft(y, n=nfft)
    power_x = np.abs(X) ** 2
    max_px = float(np.max(power_x))
    if max_px <= 0.0:
        return np.zeros(0, dtype=np.float64), 0.0
    H = (Y * np.conj(X)) / (power_x + float(reg) * max_px)
    h_full = np.fft.irfft(H, n=nfft)

    # Direct sound peak should be near the start (first 250 ms) after alignment
    search_end = min(h_full.size, max(1, int(0.25 * samplerate)))
    t0 = int(np.argmax(np.abs(h_full[:search_end])))
    ir_len = min(h_full.size - t0, max(1, int(max_ir_seconds * samplerate)))
    rir = h_full[t0 : t0 + ir_len]

    peak = float(np.max(np.abs(rir))) if rir.size else 0.0
    tail_slice = rir[int(0.8 * rir.size) :] if rir.size >= 10 else rir
    floor = float(np.sqrt(np.mean(tail_slice * tail_slice))) if tail_slice.size else 0.0
    snr_db = 20.0 * math.log10(peak / floor) if peak > 0 and floor > 0 else 0.0
    return rir, round(snr_db, 2)


def schroeder_edc_db(rir: np.ndarray) -> np.ndarray:
    """Backward-integrated Energy Decay Curve in dB."""
    sq = np.asarray(rir, dtype=np.float64) ** 2
    edc = np.cumsum(sq[::-1])[::-1]
    peak = float(np.max(edc)) if edc.size else 0.0
    if peak <= 0.0:
        return np.zeros_like(edc)
    return 10.0 * np.log10(np.maximum(edc / peak, 1e-12))


def estimate_decay_time(
    edc_db: np.ndarray,
    samplerate: int,
    *,
    low_db: float = -5.0,
    high_db: float = -25.0,
) -> float | None:
    """Estimate RT60 (seconds) from a Schroeder EDC segment via linear regression."""
    if edc_db.size < 16 or samplerate <= 0:
        return None
    below_start = np.flatnonzero(edc_db <= low_db)
    below_end = np.flatnonzero(edc_db <= high_db)
    if not below_start.size or not below_end.size:
        return None
    i0 = int(below_start[0])
    i1 = int(below_end[0])
    if i1 - i0 < 5:
        return None
    times = np.arange(i0, i1 + 1, dtype=np.float64) / float(samplerate)
    res = stats.linregress(times, edc_db[i0 : i1 + 1])
    if not math.isfinite(res.slope) or res.slope >= -1e-3:
        return None
    if res.rvalue ** 2 < _MIN_BAND_R2:
        return None
    rt60 = -60.0 / float(res.slope)
    return round(rt60, 4) if math.isfinite(rt60) and 0.0 < rt60 < 30.0 else None


def compute_clarity_and_drr(rir: np.ndarray, samplerate: int) -> dict[str, float | None]:
    """Compute C50, C80 (dB) and Direct-to-Reverberant Ratio (dB)."""
    sq = np.asarray(rir, dtype=np.float64) ** 2
    total = float(np.sum(sq))
    if total <= 0.0 or samplerate <= 0:
        return {"c50_db": None, "c80_db": None, "drr_db": None}

    def _ratio_db(split_ms: float) -> float | None:
        idx = max(1, min(sq.size, int(round(split_ms * 1e-3 * samplerate))))
        early = float(np.sum(sq[:idx]))
        late = total - early
        if early <= 0.0 or late <= 1e-15:
            return None
        return round(10.0 * math.log10(early / late), 3)

    return {
        "c50_db": _ratio_db(50.0),
        "c80_db": _ratio_db(80.0),
        "drr_db": _ratio_db(5.0),
    }


def estimate_predelay_ms(rir: np.ndarray, samplerate: int) -> float | None:
    """Estimate reverb onset pre-delay (ms) after the direct-sound main lobe."""
    if rir.size < int(0.05 * samplerate) or samplerate <= 0:
        return None
    skip = max(1, int(0.003 * samplerate))
    win = max(1, int(0.002 * samplerate))
    tail = np.abs(rir[skip : min(rir.size, int(0.25 * samplerate))])
    if tail.size <= win:
        return None
    env = np.convolve(tail, np.ones(win, dtype=np.float64) / win, mode="valid")
    peak_tail = float(np.max(env)) if env.size else 0.0
    if peak_tail <= 0.0:
        return None
    # First point where tail envelope reaches 35% of tail peak after a quiet gap
    hits = np.flatnonzero(env >= 0.35 * peak_tail)
    if not hits.size:
        return None
    onset_samples = skip + int(hits[0])
    return round(1000.0 * onset_samples / float(samplerate), 2)


def band_rt60(
    rir: np.ndarray,
    samplerate: int,
    *,
    centers_hz: tuple[float, ...] = (250.0, 1000.0, 4000.0),
) -> dict[str, float | None]:
    """Estimate octave-band RT60 (seconds) via zero-phase Butterworth bandpass."""
    out: dict[str, float | None] = {}
    nyq = 0.5 * float(samplerate)
    for fc in centers_hz:
        label = f"{int(fc)}Hz" if fc < 1000 else f"{int(fc // 1000)}kHz"
        lo = fc / math.sqrt(2.0)
        hi = min(fc * math.sqrt(2.0), nyq * 0.95)
        if lo <= 0.0 or hi <= lo or rir.size < 32:
            out[label] = None
            continue
        sos = signal.butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        filtered = signal.sosfiltfilt(sos, rir)
        edc = schroeder_edc_db(filtered)
        rt = estimate_decay_time(edc, samplerate, low_db=-5.0, high_db=-35.0)
        if rt is None:
            rt = estimate_decay_time(edc, samplerate, low_db=-5.0, high_db=-25.0)
        out[label] = rt
    return out


def analyze_reverb(dry_ref: np.ndarray, wet: np.ndarray, samplerate: int) -> dict[str, Any]:
    """Analyze reverb decay (RT60/T20/T30), clarity (C50/C80), DRR, pre-delay, and band damping."""
    dry = np.asarray(dry_ref, dtype=np.float64).reshape(-1)
    w = np.asarray(wet, dtype=np.float64).reshape(-1)
    if samplerate <= 0 or min(dry.size, w.size) < _MIN_SAMPLES:
        return {"valid": False, "reason": "insufficient_samples_or_rate"}
    if not (np.isfinite(dry).all() and np.isfinite(w).all()):
        return {"valid": False, "reason": "non_finite_audio"}
    if float(np.max(np.abs(dry))) <= 1e-6 or float(np.max(np.abs(w))) <= 1e-6:
        return {"valid": False, "reason": "silent_input_or_output"}

    rir, snr_db = estimate_rir(dry, w, samplerate)
    if rir.size < 32:
        return {"valid": False, "reason": "empty_rir"}

    edc = schroeder_edc_db(rir)
    t20 = estimate_decay_time(edc, samplerate, low_db=-5.0, high_db=-25.0)
    t30 = estimate_decay_time(edc, samplerate, low_db=-5.0, high_db=-35.0)
    rt60 = t30 if t30 is not None else t20
    clarity = compute_clarity_and_drr(rir, samplerate)
    predelay = estimate_predelay_ms(rir, samplerate)
    bands = band_rt60(rir, samplerate)
    rt_low = bands.get("250Hz")
    rt_high = bands.get("4kHz")
    damping_ratio = round(rt_high / rt_low, 4) if (rt_low and rt_high and rt_low > 0) else None

    return {
        "valid": True,
        "rt60_s": rt60,
        "t20_rt60_s": t20,
        "t30_rt60_s": t30,
        "c50_db": clarity["c50_db"],
        "c80_db": clarity["c80_db"],
        "drr_db": clarity["drr_db"],
        "predelay_ms": predelay,
        "band_rt60_s": bands,
        "high_to_low_damping_ratio": damping_ratio,
        "rir_peak_to_floor_db": snr_db,
    }

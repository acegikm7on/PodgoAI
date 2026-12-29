"""Noise floor, SNR, mains hum, hiss and DC offset from the quiet windows of a recording.

Noise windows are the quietest 5% of non-zero 10 ms windows of the reference
(the DI for an output, so the output is judged where nothing is played).
Exact digital zero, as after a gate, is counted separately and never becomes
a noise level. Hum needs contiguous quiet runs (reference within 6 dB of that
cut) of at least 0.34 s totalling 0.5 s; in a gated recording the quietest
non-zero windows can be note tails rather than noise.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import welch

from podgoai.analyze.relations.features import _signal, level_distribution, window_levels_db

QUIET_SHARE = 0.05
MIN_NOISE_SECONDS = 0.5
MAINS_HZ = (50.0, 60.0)
HUM_HARMONICS = 5
HUM_NEIGHBOUR_HZ = (4.0, 20.0)
HUM_MIN_EXCESS_DB = 6.0
HISS_BAND_HZ = (4000.0, 12000.0)
WELCH_NFFT = 16384


def _round(value, digits=2):
    return None if value is None or not math.isfinite(value) else round(float(value), digits) + 0.0


def _db(power):
    return 10.0 * math.log10(power) if power and power > 0 else None


def _hum(freqs: np.ndarray, psd: np.ndarray) -> dict:
    """Peak over neighbouring median for 50 and 60 Hz series; the larger total is reported."""
    series = {}
    df = float(freqs[1] - freqs[0])
    half, inner, outer = max(1.5, df), max(HUM_NEIGHBOUR_HZ[0], 2 * df), max(HUM_NEIGHBOUR_HZ[1], 6 * df)
    for mains in MAINS_HZ:
        rows = []
        for k in range(1, HUM_HARMONICS + 1):
            f = mains * k
            peak = psd[(freqs >= f - half) & (freqs <= f + half)]
            near = psd[((freqs >= f - outer) & (freqs <= f - inner)) | ((freqs >= f + inner) & (freqs <= f + outer))]
            excess = _db(float(peak.max()) / float(np.median(near))) if peak.size and near.size and np.median(near) > 0 else None
            rows.append({"freq_hz": f, "excess_db": _round(excess)})
        series[mains] = rows
    total = {m: sum(max(r["excess_db"] or 0.0, 0.0) for r in rows) for m, rows in series.items()}
    mains = max(total, key=total.get)
    peak = max((r["excess_db"] for r in series[mains] if r["excess_db"] is not None), default=None)
    detected = peak is not None and peak >= HUM_MIN_EXCESS_DB
    return {"detected": detected, "mains_hz": mains if detected else None, "min_excess_db": HUM_MIN_EXCESS_DB,
            "harmonics": series[mains], "max_excess_db": _round(peak)}


def noise_report(signal, rate: int, reference=None) -> dict:
    """Noise floor, SNR against the active P50, hum, hiss and DC offset.

    noise_floor_dbfs is the median RMS of the noise windows. snr_db is the
    active-window P50 (on the reference's windows when given) minus that floor.
    hiss_dbfs is the 4-12 kHz RMS inside the noise windows.
    """
    data = _signal(signal)
    ref = data if reference is None else _signal(reference)
    n = min(data.size, ref.size)
    levels, size = window_levels_db(data[:n], rate)
    selector, _ = window_levels_db(ref[:n], rate)
    finite = np.isfinite(selector)
    base = {"windows": "reference_quiet" if reference is not None else "own_quiet", "quiet_share": QUIET_SHARE,
            "noise_floor_dbfs": None, "snr_db": None, "hum": None, "hiss_dbfs": None,
            "dc_offset": _round(float(np.mean(data)), 6) if data.size else None,
            "digital_zero_windows": int(np.sum(~np.isfinite(levels)))}
    if finite.sum() < 20:
        return {**base, "valid": False, "reason": "too_few_nonzero_windows"}
    cut = np.quantile(selector[finite], QUIET_SHARE)
    quiet = finite & (selector <= cut)
    signal_levels = levels[quiet]
    zero = int(np.sum(~np.isfinite(signal_levels)))
    base["noise_windows"] = int(quiet.sum())
    base["digital_zero_in_noise_windows"] = zero
    present = signal_levels[np.isfinite(signal_levels)]
    if not present.size:
        return {**base, "valid": False, "reason": "noise_windows_digital_zero"}
    floor = float(np.median(present))
    active = level_distribution(data[:n], rate, reference=None if reference is None else ref[:n])
    base.update(noise_floor_dbfs=_round(floor),
                snr_db=_round(active["p50_dbfs"] - floor) if active.get("valid") else None)
    index = np.nonzero(quiet & np.isfinite(levels))[0]
    base.update(noise_seconds=_round(index.size * size / rate), hiss_band_hz=list(HISS_BAND_HZ),
                hiss_dbfs=_round(_hiss(data, index, size, rate)))
    base["hum"] = _hum_on_runs(data, selector, finite, floor_cut=cut, size=size, rate=rate)
    return {**base, "valid": True, "reason": None}


def _hiss(data: np.ndarray, index: np.ndarray, size: int, rate: int) -> float | None:
    """Mean 4-12 kHz power of each noise window's own spectrum; windows are never concatenated."""
    window = np.hanning(size)
    norm = float(np.sum(window ** 2))
    freqs = np.fft.rfftfreq(size, 1.0 / rate)
    band = (freqs >= HISS_BAND_HZ[0]) & (freqs < min(HISS_BAND_HZ[1], rate / 2))
    if not band.any() or not index.size:
        return None
    powers = [2.0 * float(np.sum(np.abs(np.fft.rfft(data[i * size:(i + 1) * size] * window))[band] ** 2)) / (norm * size)
              for i in index if (i + 1) * size <= data.size]
    return _db(float(np.mean(powers))) if powers else None


def _hum_on_runs(data, selector, finite, *, floor_cut, size, rate) -> dict:
    """Hum on contiguous quiet runs only; joining separate windows would add a false 100 Hz comb."""
    quiet = finite & (selector <= floor_cut + 6.0)
    need = math.ceil(WELCH_NFFT / size)
    runs, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if i - start >= need:
                runs.append((start * size, i * size))
            start = None
    if not runs or sum(b - a for a, b in runs) / rate < MIN_NOISE_SECONDS:
        return {"valid": False, "reason": "no_quiet_run_long_enough", "min_run_seconds": _round(WELCH_NFFT / rate)}
    total, weight, freqs = None, 0, None
    for a, b in runs:
        freqs, psd = welch(data[a:b], rate, window="hann", nperseg=WELCH_NFFT)
        total = psd * (b - a) if total is None else total + psd * (b - a)
        weight += b - a
    return {"valid": True, "reason": None, "runs": len(runs), "seconds": _round(weight / rate),
            **_hum(freqs, total / weight)}


def noise_delta(a: dict, b: dict) -> dict:
    def minus(x, y):
        return None if x is None or y is None else _round(y - x)
    return {"noise_floor_db": minus(a.get("noise_floor_dbfs"), b.get("noise_floor_dbfs")),
            "snr_db": minus(a.get("snr_db"), b.get("snr_db")),
            "hiss_db": minus(a.get("hiss_dbfs"), b.get("hiss_dbfs"))}

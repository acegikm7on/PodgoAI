"""Timbre descriptors and harmonic distribution (librosa, optional extra "analysis").

Without librosa these return valid=False with reason librosa_not_installed;
nothing falls back to a different method. Descriptors are medians over active
frames chosen by the reference (normally the DI) so paired signals use the
same frames. Nothing here judges tone quality.
"""
from __future__ import annotations

import math
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from podgoai.analyze import ACTIVE_FLOOR_DB, active_mask
from podgoai.analyze.relations.features import _signal

N_FFT = 4096
HOP = 2048
CONTRAST_FMIN = 200.0
CONTRAST_BANDS = 6
ROLLOFF = 0.85
PITCH_RATE = 16000
PITCH_FRAME = 2048
PITCH_HOP = 512
PITCH_FMIN = 70.0
PITCH_FMAX = 1100.0
MIN_VOICED_PROB = 0.5
HARMONIC_NFFT = 8192
HARMONICS = 12
MIN_FRAMES = 5
MISSING = {"valid": False, "reason": "librosa_not_installed", "install": 'pip install -e ".[analysis]"'}


def _librosa():
    try:
        import librosa
    except ImportError:
        return None
    return librosa


def _round(value, digits=3):
    return None if value is None or not math.isfinite(value) else round(float(value), digits) + 0.0


def _median(values, digits=3):
    values = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    return _round(float(np.median(values)), digits) if values.size else None


def contrast_bands(rate: int) -> list[str]:
    edges = [0.0] + [CONTRAST_FMIN * 2 ** k for k in range(CONTRAST_BANDS)] + [rate / 2]
    return [f"{int(lo)}_{int(hi)}_hz" for lo, hi in zip(edges[:-1], edges[1:])]


def _frames(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = 1 if x.size < N_FFT else 1 + (x.size - N_FFT) // HOP
    padded = np.zeros(max(x.size, N_FFT))
    padded[:x.size] = x
    index = np.arange(N_FFT)[None, :] + HOP * np.arange(count)[:, None]
    frames = padded[index]
    levels = np.sqrt(np.mean(frames * frames, axis=1))
    magnitude = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1)).T
    return magnitude, levels


def spectral_descriptors(signal, rate: int, reference=None) -> dict:
    """Flatness, rolloff (85%), bandwidth, 7-band contrast and flux over active frames.

    flatness is the geometric over arithmetic mean of power (0 tonal .. 1 noise),
    also in dB. bandwidth is the power-weighted spread around the centroid in
    Hz. contrast is peak-over-valley dB per octave band from 200 Hz. flux is the
    mean positive frame-to-frame rise of log magnitude (dB) between consecutive
    active frames; it grows with note changes and modulation.
    """
    librosa = _librosa()
    if librosa is None:
        return dict(MISSING)
    data = _signal(signal)
    ref = data if reference is None else _signal(reference)
    magnitude, _levels = _frames(data)
    _m, ref_levels = _frames(ref[:data.size] if ref.size >= data.size else np.pad(ref, (0, data.size - ref.size)))
    mask = active_mask(ref_levels[:magnitude.shape[1]])
    base = {"frames": "reference" if reference is not None else "own", "active_frames": int(mask.sum()),
            "fft_size": N_FFT}
    if mask.sum() < MIN_FRAMES:
        return {**base, "valid": False, "reason": "too_few_active_frames"}
    flatness = librosa.feature.spectral_flatness(S=magnitude)[0]
    rolloff = librosa.feature.spectral_rolloff(S=magnitude, sr=rate, roll_percent=ROLLOFF)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=magnitude, sr=rate)[0]
    contrast = librosa.feature.spectral_contrast(S=magnitude, sr=rate, fmin=CONTRAST_FMIN, n_bands=CONTRAST_BANDS)
    log_mag = 20.0 * np.log10(np.maximum(magnitude, 1e-10))
    pairs = mask[1:] & mask[:-1]
    rise = np.maximum(np.diff(log_mag, axis=1), 0.0).mean(axis=0)[pairs]
    flat = flatness[mask]
    return {**base, "valid": True, "reason": None,
            "flatness": _median(flat, 4), "flatness_db": _median(10.0 * np.log10(np.maximum(flat, 1e-12)), 2),
            "rolloff_hz": _median(rolloff[mask], 1), "rolloff_percent": ROLLOFF,
            "bandwidth_hz": _median(bandwidth[mask], 1),
            "contrast_db": {name: _median(row[mask], 2) for name, row in zip(contrast_bands(rate), contrast)},
            "flux_db": _median(rise, 3), "flux_p90_db": _round(float(np.percentile(rise, 90)), 3) if rise.size else None}


def descriptor_delta(a: dict, b: dict) -> dict:
    """B minus A for descriptors measured on the same frames."""
    if not (a.get("valid") and b.get("valid")):
        return {"valid": False, "reason": "descriptors_invalid"}
    out = {"valid": True, "reason": None}
    for key in ("flatness_db", "rolloff_hz", "bandwidth_hz", "flux_db"):
        out[key] = None if a[key] is None or b[key] is None else _round(b[key] - a[key], 2)
    out["contrast_db"] = {k: None if a["contrast_db"][k] is None or b["contrast_db"][k] is None
                          else _round(b["contrast_db"][k] - a["contrast_db"][k], 2) for k in a["contrast_db"]}
    return out


def f0_track(source, rate: int) -> dict:
    """pYIN f0 of the source at 16 kHz with frame times and an activity mask.

    Unvoiced frames and frames below MIN_VOICED_PROB are NaN. Chords are often
    unvoiced; a voiced chord frame follows its strongest pitch.
    """
    librosa = _librosa()
    if librosa is None:
        return dict(MISSING)
    data = _signal(source)
    g = gcd(int(rate), PITCH_RATE)
    low = resample_poly(data, PITCH_RATE // g, int(rate) // g)
    if low.size < PITCH_FRAME:
        return {"valid": False, "reason": "signal_too_short"}
    f0, voiced, prob = librosa.pyin(low.astype(np.float32), fmin=PITCH_FMIN, fmax=PITCH_FMAX, sr=PITCH_RATE,
                                    frame_length=PITCH_FRAME, hop_length=PITCH_HOP)
    f0 = np.where(voiced & (prob >= MIN_VOICED_PROB), f0, np.nan)
    times = librosa.times_like(f0, sr=PITCH_RATE, hop_length=PITCH_HOP)
    half = HARMONIC_NFFT // 2
    centers = np.round(times * rate).astype(int)
    levels = np.array([np.sqrt(np.mean(data[max(0, c - half):c + half] ** 2)) if c < data.size else 0.0
                       for c in centers])
    active = levels >= float(levels.max(initial=0.0)) * 10 ** (-ACTIVE_FLOOR_DB / 20.0) if levels.size else levels
    active &= levels > 0
    return {"valid": True, "reason": None, "times_s": times, "f0_hz": f0, "active": active, "rate": rate,
            "voiced_share": _round(float(np.mean(np.isfinite(f0[active]))) if active.any() else 0.0, 3),
            "f0_median_hz": _median(f0[active & np.isfinite(f0)], 1)}


def _harmonic_powers(spectrum: np.ndarray, df: float, f0: float, rate: int) -> list[float | None]:
    powers = []
    for k in range(1, HARMONICS + 1):
        fk = k * f0
        if fk >= 0.45 * rate:
            powers.append(None)
            continue
        tol = min(max(2.0 * df, 0.015 * fk), 0.3 * f0)
        lo, hi = int(math.floor((fk - tol) / df)), int(math.ceil((fk + tol) / df))
        powers.append(float(spectrum[max(lo, 0):hi + 1].sum()))
    return powers


def harmonics(signal, rate: int, track: dict | None = None) -> dict:
    """H1..H12 relative to H1, even/odd and high-order ratios, harmonic centroid, residual.

    The f0 track (normally the DI's) chooses the frames and pitches, so a
    paired output is measured on exactly the same frames. Harmonic power sums
    bins within ±max(2 bins, 1.5%) of k*f0, never wider than 0.3*f0. Ratios are
    medians of per-frame ratios. inharmonic_residual_db is power between
    0.5*f0 and 12.5*f0 outside those windows over the harmonic power.
    """
    data = _signal(signal)
    track = f0_track(data, rate) if track is None else track
    if not track.get("valid"):
        return {"valid": False, "reason": track.get("reason"), "frames": 0}
    window = np.hanning(HARMONIC_NFFT)
    df = rate / HARMONIC_NFFT
    half = HARMONIC_NFFT // 2
    rows = []
    for t, f0, on in zip(track["times_s"], track["f0_hz"], track["active"]):
        c = int(round(t * rate))
        if not on or not np.isfinite(f0) or c - half < 0 or c + half > data.size:
            continue
        spectrum = np.abs(np.fft.rfft(data[c - half:c + half] * window)) ** 2
        powers = _harmonic_powers(spectrum, df, float(f0), rate)
        if not powers[0]:
            continue
        lo, hi = int(0.5 * f0 / df), min(int(12.5 * f0 / df), spectrum.size - 1)
        total = float(spectrum[lo:hi + 1].sum())
        harmonic = float(sum(p for p in powers if p))
        rows.append((powers, total, harmonic))
    base = {"frames": len(rows), "f0_source": track.get("source", "self"), "f0_median_hz": track.get("f0_median_hz"),
            "voiced_share": track.get("voiced_share"), "harmonic_db": None, "even_odd_db": None,
            "high_order_db": None, "harmonic_centroid": None, "inharmonic_residual_db": None}
    if len(rows) < MIN_FRAMES:
        return {**base, "valid": False, "reason": "too_few_voiced_frames"}

    def ratio(num, den):
        return 10.0 * math.log10(num / den) if num and den and num > 0 and den > 0 else None

    relative = [[ratio(p[k], p[0]) if p[k] is not None else None for k in range(HARMONICS)] for p, _t, _h in rows]
    even = [ratio(sum(p[k] for k in range(1, HARMONICS, 2) if p[k]), sum(p[k] for k in range(2, HARMONICS, 2) if p[k]))
            for p, _t, _h in rows]
    high = [ratio(sum(p[k] for k in range(5, HARMONICS) if p[k]), sum(p[k] for k in range(1, 5) if p[k]))
            for p, _t, _h in rows]
    centroid = [sum((k + 1) * p[k] for k in range(HARMONICS) if p[k]) / h for p, _t, h in rows if h > 0]
    residual = [ratio(t - h, h) for _p, t, h in rows]
    return {**base, "valid": True, "reason": None,
            "harmonic_db": [_median([r[k] for r in relative], 2) for k in range(HARMONICS)],
            "even_odd_db": _median(even, 2), "high_order_db": _median(high, 2),
            "harmonic_centroid": _median(centroid, 3), "inharmonic_residual_db": _median(residual, 2),
            "definitions": {"even_odd_db": "H2+H4+..+H12 over H3+H5+..+H11",
                            "high_order_db": "H6..H12 over H2..H5"}}


def harmonic_delta(a: dict, b: dict) -> dict:
    """B minus A harmonic distribution on the same f0 track."""
    if not (a.get("valid") and b.get("valid")):
        return {"valid": False, "reason": "harmonics_invalid"}
    def minus(x, y):
        return None if x is None or y is None else _round(y - x, 2)
    return {"valid": True, "reason": None,
            "harmonic_db": [minus(x, y) for x, y in zip(a["harmonic_db"], b["harmonic_db"])],
            **{k: minus(a[k], b[k]) for k in ("even_odd_db", "high_order_db", "harmonic_centroid",
                                               "inharmonic_residual_db")}}

"""Differential A/B analysis of two renders of one DI.

High-resolution level-matched delta, null test, attack/sustain segment delta
and A/A repeatability. A difference is significant only when it exceeds the
difference between two renders of the same setting; without an A/A pair the
significance flags stay None. Nothing here judges which side sounds better.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import welch

from podgoai.analyze import ACTIVE_FLOOR_DB, TONE_BANDS, active_mask
from podgoai.analyze.relations.features import (
    ATTACK_MS, SEGMENT_NFFT, _signal, _spectrum_summary, event_segments, shape_difference, unresolved_bands)

HIGH_RES_NFFT = 16384
HIGH_RES_HOP = 8192
HIGH_RES_PER_OCTAVE = 12
HIGH_RES_LOW_HZ = 80.0
HIGH_RES_HIGH_HZ = 16000.0
NULL_MAX_LAG_MS = 2.0
NULL_MIN_CORRELATION = 0.5
NULL_WINDOW_MS = 100.0
NULL_BAND_HZ = (1000.0, 4000.0)
REPEAT_MARGIN = 2.0
REPEAT_FLOOR_DB = 0.2
REPEAT_NULL_MARGIN_DB = 3.0


def _db_ratio(numerator: float, denominator: float) -> float | None:
    if not (numerator > 0 and denominator > 0) or not math.isfinite(numerator / denominator):
        return None
    return 10.0 * math.log10(numerator / denominator)


def _round(value, digits=3):
    return None if value is None else round(float(value), digits)


def _frames(x: np.ndarray, starts: list[int], nfft: int) -> tuple[np.ndarray, np.ndarray]:
    window = np.hanning(nfft)
    power = np.zeros((len(starts), nfft // 2 + 1))
    levels = np.zeros(len(starts))
    for i, start in enumerate(starts):
        piece = x[start:start + nfft]
        if not piece.size:
            continue
        frame = np.zeros(nfft)
        frame[:piece.size] = piece
        levels[i] = float(np.sqrt(np.mean(piece * piece)))
        power[i] = np.abs(np.fft.rfft(frame * window)) ** 2
    return power, levels


def high_res_bands(rate: int) -> list[tuple[float, float, float]]:
    """1/12-octave bands centred on 1 kHz multiples, from 80 Hz up to 16 kHz below Nyquist."""
    high = min(HIGH_RES_HIGH_HZ, rate * 0.45)
    lo = math.ceil(HIGH_RES_PER_OCTAVE * math.log2(HIGH_RES_LOW_HZ / 1000.0))
    hi = math.floor(HIGH_RES_PER_OCTAVE * math.log2(high / 1000.0))
    half = 2 ** (0.5 / HIGH_RES_PER_OCTAVE)
    centers = [1000.0 * 2 ** (k / HIGH_RES_PER_OCTAVE) for k in range(lo, hi + 1)]
    return [(c, c / half, c * half) for c in centers]


def _band_sums(freqs: np.ndarray, power: np.ndarray, bands) -> list[float | None]:
    sums = []
    for _center, low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        value = float(power[mask].sum()) if np.any(mask) else 0.0
        sums.append(value if value > 0 else None)
    return sums


def _level_matched(pa: list, pb: list) -> tuple[list[float | None], float | None]:
    pairs = [(a, b) for a, b in zip(pa, pb) if a is not None and b is not None]
    offset = _db_ratio(sum(b for _, b in pairs), sum(a for a, _ in pairs)) if pairs else None
    if offset is None:
        return [None] * len(pa), None
    return [None if a is None or b is None else _round(_db_ratio(b, a) - offset) for a, b in zip(pa, pb)], offset


def high_res_delta(a, b, rate: int, reference=None) -> dict:
    """Level-matched 1/12-octave B-minus-A delta over the reference's active frames.

    The reference (normally the DI) chooses the frames both sides are measured
    on; without it A's own active frames are used. level_offset_db is the
    overall B/A level removed before the per-band delta.
    """
    if rate <= 0:
        raise ValueError("rate must be positive")
    left, right = _signal(a), _signal(b)
    n = min(left.size, right.size)
    ref = left if reference is None else _signal(reference)
    starts = [0] if n < HIGH_RES_NFFT else list(range(0, n - HIGH_RES_NFFT + 1, HIGH_RES_HOP))
    _p, levels = _frames(ref, starts, HIGH_RES_NFFT)
    mask = active_mask(levels)
    base = {"resolution_octaves": f"1/{HIGH_RES_PER_OCTAVE}", "fft_size": HIGH_RES_NFFT,
            "frequency_resolution_hz": round(rate / HIGH_RES_NFFT, 2),
            "frame_reference": "di" if reference is not None else "a", "active_frames": int(mask.sum()),
            "centers_hz": None, "delta_db": None, "level_offset_db": None, "max_abs": None,
            "rms_delta_db": None, "octave_10_delta_db": None}
    if int(mask.sum()) < 2:
        return {**base, "valid": False, "reason": "too_few_active_frames"}
    starts = [s for s, keep in zip(starts, mask) if keep]
    pa = _frames(left[:n], starts, HIGH_RES_NFFT)[0].mean(axis=0)
    pb = _frames(right[:n], starts, HIGH_RES_NFFT)[0].mean(axis=0)
    freqs = np.fft.rfftfreq(HIGH_RES_NFFT, 1.0 / rate)
    bands = high_res_bands(rate)
    delta, offset = _level_matched(_band_sums(freqs, pa, bands), _band_sums(freqs, pb, bands))
    if offset is None:
        return {**base, "valid": False, "reason": "silent_render"}
    octave = [(name, low, min(high, rate / 2)) for name, low, high in TONE_BANDS if rate / 2 > math.sqrt(low * high)]
    octave_delta, _ = _level_matched(_band_sums(freqs, pa, octave), _band_sums(freqs, pb, octave))
    present = [(c[0], d) for c, d in zip(bands, delta) if d is not None]
    worst = max(present, key=lambda row: abs(row[1])) if present else None
    return {**base, "valid": True, "reason": None,
            "centers_hz": [round(c[0], 1) for c in bands], "delta_db": delta,
            "level_offset_db": _round(offset),
            "max_abs": None if worst is None else {"freq_hz": round(worst[0], 1), "delta_db": worst[1]},
            "rms_delta_db": _round(math.sqrt(np.mean([d * d for _, d in present]))) if present else None,
            "octave_10_delta_db": {name: d for (name, _, _), d in zip(octave, octave_delta)}}


def _fractional_shift(x: np.ndarray, tau: float, pad: int) -> np.ndarray:
    if tau == round(tau):
        k = int(tau)
        out = np.zeros_like(x)
        if k >= 0:
            out[k:] = x[:x.size - k]
        else:
            out[:k] = x[-k:]
        return out
    size = 1 << (x.size + 2 * pad).bit_length()
    freqs = np.fft.rfftfreq(size)
    return np.fft.irfft(np.fft.rfft(x, size) * np.exp(-2j * np.pi * freqs * tau), size)[:x.size]


def _lag(a: np.ndarray, b: np.ndarray, limit: int) -> tuple[float, float, bool]:
    """Sub-sample lag of b behind a, its normalised correlation, and whether it hit the limit."""
    size = 1 << (a.size + b.size).bit_length()
    spectrum = np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size))
    cross = np.fft.irfft(spectrum, size)
    lags = np.arange(-limit, limit + 1)
    values = cross[lags % size]
    k = int(np.argmax(values))
    norm = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    if k in (0, values.size - 1) or norm <= 0:
        return float(lags[k]), float(values[k]) / norm if norm > 0 else 0.0, True
    weights = np.full(spectrum.size, 2.0)
    weights[0] = weights[-1] = 1.0
    phase = 2j * np.pi * np.arange(spectrum.size) / size

    def at(tau):
        return float(np.real(np.sum(weights * spectrum * np.exp(phase * tau)))) / size

    found = minimize_scalar(lambda tau: -at(tau), bounds=(lags[k] - 1.0, lags[k] + 1.0),
                            method="bounded", options={"xatol": 1e-4})
    tau = float(found.x) if at(float(found.x)) > at(float(lags[k])) else float(lags[k])
    return tau, at(tau) / norm, False


def null_test(a, b, rate: int, *, max_lag_ms: float = NULL_MAX_LAG_MS, alignment_verified: bool = True) -> dict:
    """Residual r(t) = B(t) - alpha*A(t - tau) after sub-sample alignment and gain match.

    residual_to_b_db is the residual energy relative to B. Null tests are
    sensitive to sub-sample timing, phase and noise; compare with an A/A null
    of two renders of the same setting before treating a residual as a change.
    """
    if rate <= 0:
        raise ValueError("rate must be positive")
    fields = ("lag_samples", "lag_ms", "correlation", "alpha_db", "residual_rms_dbfs", "residual_to_b_db",
              "band_share", "band_residual_to_b_db", "share_1k_4k", "top10pct_window_share", "peak_windows")
    base = {"method": "FFT cross-correlation, band-limited sub-sample lag, least-squares gain",
            "max_lag_ms": max_lag_ms, **{k: None for k in fields}}
    if not alignment_verified:
        return {**base, "valid": False, "reason": "signal_alignment_unverified"}
    left, right = _signal(a), _signal(b)
    n = min(left.size, right.size)
    left, right = left[:n], right[:n]
    limit = max(1, round(max_lag_ms / 1000.0 * rate))
    if n < 4 * limit or n < SEGMENT_NFFT:
        return {**base, "valid": False, "reason": "signal_too_short"}
    if not np.any(left) or not np.any(right):
        return {**base, "valid": False, "reason": "silent_render"}
    tau, correlation, at_limit = _lag(left, right, limit)
    base.update(lag_samples=_round(tau, 3), lag_ms=_round(1000.0 * tau / rate, 4), correlation=_round(correlation, 4))
    if at_limit:
        return {**base, "valid": False, "reason": "lag_at_search_limit"}
    if correlation < NULL_MIN_CORRELATION:
        return {**base, "valid": False, "reason": "low_correlation"}
    shifted = _fractional_shift(left, tau, limit)
    margin = math.ceil(abs(tau)) + 1
    x, y = shifted[margin:n - margin], right[margin:n - margin]
    alpha = float(np.dot(x, y) / np.dot(x, x))
    residual = y - alpha * x
    er, eb = float(np.dot(residual, residual)), float(np.dot(y, y))
    freqs, pr = welch(residual, rate, window="hann", nperseg=SEGMENT_NFFT)
    _f, pb = welch(y, rate, window="hann", nperseg=SEGMENT_NFFT)
    audible = freqs >= 20.0
    total = float(pr[audible].sum())
    share, relative = {}, {}
    for name, low, high in TONE_BANDS:
        mask = (freqs >= low) & (freqs < high)
        if not np.any(mask) or rate / 2 <= math.sqrt(low * high):
            share[name] = relative[name] = None
            continue
        share[name] = _round(float(pr[mask].sum()) / total, 4) if total > 0 else None
        relative[name] = _round(_db_ratio(float(pr[mask].sum()), float(pb[mask].sum())), 2)
    band = (freqs >= NULL_BAND_HZ[0]) & (freqs < NULL_BAND_HZ[1])
    size = max(1, round(NULL_WINDOW_MS / 1000.0 * rate))
    count = residual.size // size
    wr = (residual[:count * size] ** 2).reshape(count, size).sum(axis=1)
    wb = (y[:count * size] ** 2).reshape(count, size).sum(axis=1)
    top = max(1, math.ceil(count * 0.1))
    loud = wb >= wb.max() * 10 ** (-ACTIVE_FLOOR_DB / 10.0) if count else np.zeros(0, bool)
    ratio = np.full(count, -np.inf)
    ratio[loud] = 10.0 * np.log10(np.maximum(wr[loud], 1e-30) / wb[loud])
    peaks = [{"start_s": round((margin + int(i) * size) / rate, 2), "residual_to_b_db": round(float(ratio[i]), 2)}
             for i in np.argsort(ratio)[::-1][:3] if np.isfinite(ratio[i])]
    return {**base, "valid": True, "reason": None, "alpha_db": _round(20.0 * math.log10(abs(alpha)), 3) if alpha else None,
            "residual_rms_dbfs": _round(_db_ratio(er / residual.size, 1.0), 2),
            "residual_to_b_db": _round(_db_ratio(er, eb), 2), "residual_exactly_zero": er == 0.0,
            "band_share": share, "band_residual_to_b_db": relative,
            "share_1k_4k": _round(float(pr[band].sum()) / total, 4) if total > 0 else None,
            "top10pct_window_share": _round(float(np.sort(wr)[::-1][:top].sum() / wr.sum()), 4) if count and wr.sum() > 0 else None,
            "window_ms": NULL_WINDOW_MS, "peak_windows": peaks}


def segment_delta(di, a, b, rate: int, *, attack_ms: float = ATTACK_MS, alignment_verified: bool = True) -> dict:
    """B-minus-A level and level-normalised 10-band shape in the attack and sustain windows.

    Windows come from DI onsets and the common voiced end of DI, A and B, so
    both renders are measured on identical samples.
    """
    if rate <= 0:
        raise ValueError("rate must be positive")
    dry, left, right = _signal(di), _signal(a), _signal(b)
    hide = unresolved_bands(attack_ms)
    base = {"attack_window_ms": attack_ms, "unresolved_bands": hide, "events_used": 0,
            "attack_level_db": None, "sustain_level_db": None,
            "attack_shape_delta_db": None, "sustain_shape_delta_db": None}
    if not alignment_verified:
        return {**base, "valid": False, "reason": "signal_alignment_unverified"}
    if min(left.size, right.size) < dry.size:
        return {**base, "valid": False, "reason": "render_length_mismatch"}
    rows, skipped = event_segments([dry, left[:dry.size], right[:dry.size]], rate, None, attack_ms)
    base.update(events_used=len(rows), events_skipped=len(skipped))
    if not rows:
        return {**base, "valid": False, "reason": "no_valid_di_events"}

    def level(lo, hi):
        values = [_db_ratio(float(np.mean(right[r[lo]:r[hi]] ** 2)), float(np.mean(left[r[lo]:r[hi]] ** 2)))
                  for r in rows]
        values = [v for v in values if v is not None]
        return _round(float(np.median(values))) if values else None

    def shape(lo, hi):
        pieces = lambda x: [x[r[lo]:r[hi]] for r in rows]
        return shape_difference(_spectrum_summary(pieces(right), rate, hide)["shape_db"],
                                _spectrum_summary(pieces(left), rate, hide)["shape_db"])

    return {**base, "valid": True, "reason": None,
            "attack_level_db": level("start_sample", "attack_end_sample"),
            "sustain_level_db": level("attack_end_sample", "sustain_end_sample"),
            "attack_shape_delta_db": shape("start_sample", "attack_end_sample"),
            "sustain_shape_delta_db": shape("attack_end_sample", "sustain_end_sample"),
            "aggregation": "median per-event level ratio; length-weighted Welch shape"}


def repeatability(a1, a2, rate: int, di=None) -> dict:
    """Differences between two renders of the same setting: the measurement noise floor.

    Pass di only when both renders are verified aligned to it.
    """
    result = {"high_res": high_res_delta(a1, a2, rate, reference=di), "null": null_test(a1, a2, rate),
              "segment": None if di is None else segment_delta(di, a1, a2, rate)}
    items = [result["high_res"]["valid"], result["null"]["valid"], bool(result["segment"] and result["segment"]["valid"])]
    result["valid"] = any(items)
    result["reason"] = None if result["valid"] else "aa_measurement_invalid"
    return result


def _exceeds(ab, aa):
    if ab is None or aa is None:
        return None
    return abs(ab) > max(REPEAT_MARGIN * abs(aa), REPEAT_FLOOR_DB)


def apply_repeatability(ab: dict, aa: dict | None) -> dict:
    """Mark which A/B differences exceed the A/A noise; None without a valid A/A pair.

    A band exceeds when |A/B| > max(2 x |A/A|, 0.2 dB); the null exceeds when its
    residual is at least 3 dB above the A/A residual. One A/A pair is a single
    noise sample, so these are screening flags, not statistical tests.
    """
    rule = {"band_margin": REPEAT_MARGIN, "band_floor_db": REPEAT_FLOOR_DB, "null_margin_db": REPEAT_NULL_MARGIN_DB}
    if aa is None:
        return {"exceeds_repeat_noise": None, "reason": "no_aa_pair", "rule": rule}
    if not aa.get("valid"):
        return {"exceeds_repeat_noise": None, "reason": "aa_invalid", "rule": rule}
    out = {"reason": None, "rule": rule}
    high, noise = ab.get("high_res") or {}, aa.get("high_res") or {}
    if high.get("valid") and noise.get("valid"):
        flags = [_exceeds(x, y) for x, y in zip(high["delta_db"], noise["delta_db"])]
        known = [f for f in flags if f is not None]
        out["high_res_exceeds"] = flags
        out["high_res_exceeding_hz"] = [c for c, f in zip(high["centers_hz"], flags) if f]
        out["high_res_exceeding_share"] = _round(sum(known) / len(known), 3) if known else None
        out["octave_10_exceeds"] = {k: _exceeds(v, noise["octave_10_delta_db"].get(k))
                                    for k, v in high["octave_10_delta_db"].items()}
    null, null_noise = ab.get("null") or {}, aa.get("null") or {}
    out["null_exceeds"] = (None if not null.get("valid") or not null_noise.get("valid")
                           or null["residual_to_b_db"] is None
                           or null_noise["residual_to_b_db"] is None else
                           null["residual_to_b_db"] - null_noise["residual_to_b_db"] >= REPEAT_NULL_MARGIN_DB)
    seg, seg_noise = ab.get("segment") or {}, aa.get("segment") or {}
    if seg.get("valid") and seg_noise.get("valid"):
        out["segment_exceeds"] = {k: _exceeds(seg[k], seg_noise[k]) for k in ("attack_level_db", "sustain_level_db")}
    flags = [out.get("null_exceeds"), *(out.get("octave_10_exceeds") or {}).values(),
             *(out.get("segment_exceeds") or {}).values()]
    known = [f for f in flags if f is not None]
    out["exceeds_repeat_noise"] = any(known) if known else None
    return out

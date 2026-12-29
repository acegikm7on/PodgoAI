"""Perceptual loudness, dynamic-region, and loudness-matched per-band tone evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from podgoai.analyze.weighting import CENTERS, k_spectral_db

DEFAULT_LEVEL_MATCH_TARGET_DB = 0.0
DEFAULT_REPEAT_ERROR_MARGIN = 0.05
_BAND_LABELS = ("31Hz", "62Hz", "125Hz", "250Hz", "500Hz", "1kHz", "2kHz", "4kHz", "8kHz", "16kHz")
_LOW_MID_BANDS = ("125Hz", "250Hz", "500Hz")
_CLARITY_BANDS = ("2kHz", "4kHz", "8kHz")
_N_FFT = 2048
_HOP = 512


def _db_ratio(a: float, b: float) -> float | None:
    if a <= 0 or b <= 0:
        return None
    val = 20.0 * math.log10(a / b)
    return round(val, 4) if math.isfinite(val) else None


def _dbfs(amp: float) -> float | None:
    if amp <= 0:
        return None
    val = 20.0 * math.log10(amp)
    return round(val, 4) if math.isfinite(val) else None


def _frame_starts(length: int) -> list[int]:
    if length < _N_FFT:
        return [0] if length > 0 else []
    return list(range(0, length - _N_FFT + 1, _HOP))


def _frames(signal: np.ndarray, starts: list[int]) -> tuple[np.ndarray, np.ndarray]:
    if not starts:
        return np.zeros((0, _N_FFT // 2 + 1), dtype=np.float64), np.zeros(0, dtype=np.float64)
    window = np.hanning(_N_FFT)
    specs = []
    levels = []
    for start in starts:
        seg = signal[start : start + _N_FFT]
        if seg.size < _N_FFT:
            seg = np.pad(seg, (0, _N_FFT - seg.size))
        levels.append(float(np.sqrt(np.mean(seg * seg))))
        specs.append(np.abs(np.fft.rfft(seg * window)) ** 2)
    return np.stack(specs), np.asarray(levels, dtype=np.float64)


def active_mask_with_attack_tail(
    levels: np.ndarray,
    *,
    floor_db: float = 45.0,
    pad_before: int = 2,
    pad_after: int = 4,
) -> np.ndarray:
    """Exclude silence while preserving attack onsets and decaying note tails."""
    loud = np.asarray(levels, dtype=np.float64).reshape(-1)
    if loud.size == 0:
        return np.zeros(0, dtype=bool)
    peak = float(loud.max())
    if peak <= 0:
        return np.zeros(loud.shape, dtype=bool)
    base = loud >= peak * 10.0 ** (-floor_db / 20.0)
    if not np.any(base):
        return base
    out = base.copy()
    active_idx = np.flatnonzero(base)
    for idx in active_idx:
        lo = max(0, idx - pad_before)
        hi = min(loud.size, idx + pad_after + 1)
        out[lo:hi] = True
    return out


def _graphic_10_db(freqs: np.ndarray, power: np.ndarray) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for label, center in zip(_BAND_LABELS, CENTERS):
        lo = center / math.sqrt(2.0)
        hi = center * math.sqrt(2.0)
        sel = (freqs >= lo) & (freqs < hi)
        if not np.any(sel):
            out[label] = None
            continue
        band_power = float(np.mean(power[sel]))
        out[label] = 10.0 * math.log10(band_power) if band_power > 0 and math.isfinite(band_power) else None
    return out


def _region_metrics(
    freqs: np.ndarray,
    pow_a: np.ndarray,
    pow_b: np.ndarray,
    lvl_a: np.ndarray,
    lvl_b: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    if not np.any(mask):
        return {
            "frames": 0,
            "rms_diff_db": None,
            "perceptual_loudness_diff_db": None,
            "level_matched_mean_abs_loss_db": None,
            "per_band_loss_db": {},
            "low_mid_weight_loss_db": None,
            "clarity_loss_db": None,
        }
    rms_a = float(np.sqrt(np.mean(lvl_a[mask] ** 2)))
    rms_b = float(np.sqrt(np.mean(lvl_b[mask] ** 2)))
    rms_diff = _db_ratio(rms_b, rms_a)

    mean_a = pow_a[mask].mean(axis=0)
    mean_b = pow_b[mask].mean(axis=0)
    k_a = k_spectral_db(freqs, mean_a)
    k_b = k_spectral_db(freqs, mean_b)
    k_diff = round(k_b - k_a, 4) if (k_a is not None and k_b is not None) else None

    match_db = k_diff if k_diff is not None else (rms_diff if rms_diff is not None else 0.0)
    scale_power = 10.0 ** (-match_db / 10.0)
    matched_b = mean_b * scale_power

    bands_a = _graphic_10_db(freqs, mean_a)
    bands_b = _graphic_10_db(freqs, matched_b)
    per_band: dict[str, float | None] = {}
    abs_losses: list[float] = []
    for label in _BAND_LABELS:
        va, vb = bands_a.get(label), bands_b.get(label)
        if va is not None and vb is not None:
            diff = round(vb - va, 4)
            per_band[label] = diff
            abs_losses.append(abs(diff))
        else:
            per_band[label] = None

    low_mid_vals = [per_band[b] for b in _LOW_MID_BANDS if per_band.get(b) is not None]
    clarity_vals = [per_band[b] for b in _CLARITY_BANDS if per_band.get(b) is not None]
    return {
        "frames": int(np.sum(mask)),
        "rms_diff_db": rms_diff,
        "perceptual_loudness_diff_db": k_diff,
        "level_matched_gain_db": round(-match_db, 4),
        "level_matched_mean_abs_loss_db": round(float(np.mean(abs_losses)), 4) if abs_losses else None,
        "per_band_loss_db": per_band,
        "low_mid_weight_loss_db": round(float(np.mean(low_mid_vals)), 4) if low_mid_vals else None,
        "clarity_loss_db": round(float(np.mean(clarity_vals)), 4) if clarity_vals else None,
    }


def _sustain_mask(levels: np.ndarray, *, floor_db: float = 30.0, max_step_db: float = 1.5) -> np.ndarray:
    """Identify steady sustain frames above floor_db below peak with small frame-to-frame dB change."""
    if levels.size < 2:
        return np.zeros(levels.size, dtype=bool)
    peak = float(np.max(levels))
    if peak <= 0.0:
        return np.zeros(levels.size, dtype=bool)
    active = levels >= peak * 10.0 ** (-floor_db / 20.0)
    db = 20.0 * np.log10(np.maximum(levels, 1e-12))
    diff = np.abs(np.diff(db))
    steady = np.zeros(levels.size, dtype=bool)
    steady[1:] = diff <= max_step_db
    steady[0] = diff[0] <= max_step_db
    return active & steady


def sustain_intersection_metrics(
    lvl_a: np.ndarray,
    lvl_b: np.ndarray,
    *,
    floor_db: float = 30.0,
    max_step_db: float = 1.5,
) -> dict[str, Any]:
    """Compare RMS over frames where both A and B are in steady sustain."""
    inter = _sustain_mask(lvl_a, floor_db=floor_db, max_step_db=max_step_db) & _sustain_mask(
        lvl_b, floor_db=floor_db, max_step_db=max_step_db
    )
    if not np.any(inter):
        return {
            "sustain_intersection_frames": 0,
            "sustain_intersection_rms_diff_db": None,
        }
    rms_a = float(np.sqrt(np.mean(lvl_a[inter] ** 2)))
    rms_b = float(np.sqrt(np.mean(lvl_b[inter] ** 2)))
    return {
        "sustain_intersection_frames": int(np.sum(inter)),
        "sustain_intersection_rms_diff_db": _db_ratio(rms_b, rms_a),
    }


def _crest_db(samples: np.ndarray) -> float | None:
    if samples.size == 0:
        return None
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak = float(np.max(np.abs(samples)))
    return _db_ratio(peak, rms)


def perceptual_report(
    tone_a: np.ndarray,
    tone_b: np.ndarray,
    di: np.ndarray,
    samplerate: int,
    *,
    attack_b_minus_a_db: float | None = None,
    include_visqol: bool = True,
) -> dict[str, Any]:
    """Compute multi-metric loudness, dynamic-region, and loudness-matched per-band tone report."""
    dry = np.asarray(di, dtype=np.float64).reshape(-1)
    a = np.asarray(tone_a, dtype=np.float64).reshape(-1)
    b = np.asarray(tone_b, dtype=np.float64).reshape(-1)
    n = min(dry.size, a.size, b.size)
    if n == 0 or samplerate <= 0:
        return {"valid": False, "reason": "empty_or_invalid_samplerate"}
    dry, a, b = dry[:n], a[:n], b[:n]

    starts = _frame_starts(n)
    freqs = np.fft.rfftfreq(_N_FFT, d=1.0 / samplerate)
    _, di_levels = _frames(dry, starts)
    pow_a, lvl_a = _frames(a, starts)
    pow_b, lvl_b = _frames(b, starts)

    mask = active_mask_with_attack_tail(di_levels)
    overall = _region_metrics(freqs, pow_a, pow_b, lvl_a, lvl_b, mask)
    sustain_inter = sustain_intersection_metrics(lvl_a, lvl_b)

    peak_a = float(np.max(np.abs(a)))
    peak_b = float(np.max(np.abs(b)))
    peak_diff = _db_ratio(peak_b, peak_a)
    crest_a = _crest_db(a)
    crest_b = _crest_db(b)
    compression_diff = round(crest_a - crest_b, 4) if (crest_a is not None and crest_b is not None) else None

    # Dynamic-level regions: soft / medium / loud based on active DI frame levels
    regions: dict[str, dict[str, Any]] = {}
    active_idx = np.flatnonzero(mask)
    if active_idx.size >= 3:
        active_lvls = di_levels[active_idx]
        q1, q2 = np.quantile(active_lvls, [1.0 / 3.0, 2.0 / 3.0])
        soft_mask = mask & (di_levels <= q1)
        med_mask = mask & (di_levels > q1) & (di_levels <= q2)
        loud_mask = mask & (di_levels > q2)
        regions["soft"] = _region_metrics(freqs, pow_a, pow_b, lvl_a, lvl_b, soft_mask)
        regions["medium"] = _region_metrics(freqs, pow_a, pow_b, lvl_a, lvl_b, med_mask)
        regions["loud"] = _region_metrics(freqs, pow_a, pow_b, lvl_a, lvl_b, loud_mask)
    else:
        for name in ("soft", "medium", "loud"):
            regions[name] = _region_metrics(freqs, pow_a, pow_b, lvl_a, lvl_b, np.zeros_like(mask))

    from podgoai.analyze.standard_perceptual import report
    standard=report(a,b,dry,samplerate,include_visqol=include_visqol)
    return {
        "valid": bool(np.any(mask)),
        "model":standard['model'],
        "standard":standard,
        "complete":standard['complete'],
        "legacy_diagnostic_model":"k_weighted_spectral_diagnostic_v1",
        "validation_scope":"standard contains BS1770 LUFS and ViSQOL Audio; legacy fields remain spectral diagnostics; not calibrated for this user",
        "level_match_target_db": DEFAULT_LEVEL_MATCH_TARGET_DB,
        "loudness_and_dynamics": {
            "rms_diff_db": overall["rms_diff_db"],
            "perceptual_loudness_diff_db": overall["perceptual_loudness_diff_db"],
            "sustain_intersection_rms_diff_db": sustain_inter["sustain_intersection_rms_diff_db"],
            "sustain_intersection_frames": sustain_inter["sustain_intersection_frames"],
            "peak_diff_db": peak_diff,
            "attack_diff_db": attack_b_minus_a_db,
            "compression_diff_db": compression_diff,
        },
        "level_matched_tone": {
            "gain_applied_to_b_db": overall.get("level_matched_gain_db"),
            "mean_abs_loss_db": overall["level_matched_mean_abs_loss_db"],
            "low_mid_weight_loss_db": overall["low_mid_weight_loss_db"],
            "clarity_loss_db": overall["clarity_loss_db"],
            "per_band_loss_db": overall["per_band_loss_db"],
        },
        "dynamic_regions": regions,
    }


def is_significant_improvement(
    new_score: float,
    old_score: float,
    *,
    repeat_error_margin: float = DEFAULT_REPEAT_ERROR_MARGIN,
) -> bool:
    """Return True only when improvement exceeds the repeatability error margin."""
    if not (math.isfinite(new_score) and math.isfinite(old_score)):
        return False
    return (old_score - new_score) > float(repeat_error_margin)

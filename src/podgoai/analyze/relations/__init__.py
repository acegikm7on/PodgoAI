"""Relationship-based analysis: single signal, input-output and differential A/B.

See docs/audio-analysis-taxonomy.md. These entry points add features on top of
the existing analysis; compare_same_di() and its output are unchanged. Every
result carries FEATURES_VERSION. Metrics describe signals and differences and
never decide whether a tone is good.
"""
from __future__ import annotations

import numpy as np

from podgoai.analyze import _file_levels, spectral_statistics
from podgoai.analyze.alignment import residual_delay
from podgoai.analyze.relations.differential import (
    apply_repeatability, high_res_delta, null_test, repeatability, segment_delta)
from podgoai.analyze.relations.dynamics import (
    envelope, envelope_delta, event_levels, separation_delta, separation_tail, strength_delta, strength_response)
from podgoai.analyze.relations.features import _signal, level_distribution, resonance_peaks, segment_spectra
from podgoai.analyze.relations.noise import noise_delta, noise_report
from podgoai.analyze.relations.timbre import (
    descriptor_delta, f0_track, harmonic_delta, harmonics, spectral_descriptors)
from podgoai.analyze.event_level import di_onsets

FEATURES_VERSION = 2  # 2: P1 dynamics, envelope, descriptors, noise, harmonics, resonance-vs-note
MAX_ALIGNED_LAG_MS = 2.0
LEVEL_KEYS = ("p10_dbfs", "p50_dbfs", "p90_dbfs", "dynamic_range_db")


def _public(section: dict) -> dict:
    return {k: v for k, v in section.items() if k != "rows"}


def _track(source: np.ndarray, rate: int, name: str) -> dict:
    track = f0_track(source, rate)
    return {**track, "source": name}


def _track_summary(track: dict) -> dict:
    return {k: track.get(k) for k in ("valid", "reason", "source", "voiced_share", "f0_median_hz")}


def _paired(rate, ref, a, b, track, *, label_a, label_b, dry=None):
    """P1 sections for two signals measured on the reference's notes, frames and pitches."""
    env_a, env_b = envelope(a, rate, ref), envelope(b, rate, ref)
    desc_a, desc_b = spectral_descriptors(a, rate, ref), spectral_descriptors(b, rate, ref)
    harm_a, harm_b = harmonics(a, rate, track), harmonics(b, rate, track)
    noise_a, noise_b = noise_report(a, rate, ref), noise_report(b, rate, ref)
    out = {"envelope": {label_a: _public(env_a), label_b: _public(env_b), "delta": envelope_delta(env_a, env_b)},
           "descriptors": {label_a: desc_a, label_b: desc_b, "delta": descriptor_delta(desc_a, desc_b)},
           "harmonics": {label_a: harm_a, label_b: harm_b, "delta": harmonic_delta(harm_a, harm_b)},
           "noise": {label_a: noise_a, label_b: noise_b, "delta": noise_delta(noise_a, noise_b)}}
    if dry is not None:
        sa, sb = strength_response(dry, a, rate), strength_response(dry, b, rate)
        ta, tb = separation_tail(dry, a, rate), separation_tail(dry, b, rate)
        out["strength_response"] = {label_a: sa, label_b: sb, "delta": strength_delta(sa, sb)}
        out["separation"] = {label_a: ta, label_b: tb, "delta": separation_delta(ta, tb)}
    return out


def _level_change(reference: dict, current: dict) -> dict:
    if not (reference.get("valid") and current.get("valid")):
        return {"valid": False, "reason": "level_distribution_invalid", **{k: None for k in LEVEL_KEYS}}
    return {"valid": True, "reason": None, **{k: round(current[k] - reference[k], 2) for k in LEVEL_KEYS}}


def analyze_single(audio, rate: int) -> dict:
    """Type A: features of one guitar signal with no reference."""
    data = _signal(audio)
    track = _track(data, rate, "self")
    return {"features_version": FEATURES_VERSION, "relation": "single", "samplerate": rate,
            "levels": _file_levels(data), "level_distribution": level_distribution(data, rate),
            "event_levels": event_levels(data, rate), "envelope": _public(envelope(data, rate)),
            "segment_spectra": segment_spectra(data, rate), "descriptors": spectral_descriptors(data, rate),
            "f0": _track_summary(track), "harmonics": harmonics(data, rate, track),
            "resonance_peaks": resonance_peaks(data, rate, track=track), "noise": noise_report(data, rate),
            "spectrum": spectral_statistics(data, rate)}


def _align_to_di(di: np.ndarray, output: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Remove a verified positive delay of output behind di; report the residual check."""
    before = residual_delay(di, output, rate)
    shift = int(before.get("lag_samples", 0)) if before.get("verified") else 0
    corrected = bool(before.get("verified")) and 0 < shift < output.size
    if corrected:
        output = output[shift:]
    n = min(di.size, output.size)
    after = residual_delay(di[:n], output[:n], rate)
    verified = bool(after.get("verified")) and abs(after.get("lag_ms", 999)) <= MAX_ALIGNED_LAG_MS
    return di, output, {"before": before, "correction_applied": corrected,
                        "shift_samples": shift if corrected else 0, "after": after, "verified": verified}


def analyze_io(di, output, rate: int) -> dict:
    """Type B: how one output transforms its DI.

    A verified delay is removed first; when the residual alignment is not
    verified every DI-relative section is invalid rather than estimated.
    """
    dry, wet = _signal(di), _signal(output)
    dry, wet, alignment = _align_to_di(dry, wet, rate)
    n = min(dry.size, wet.size)
    verified = alignment["verified"]
    di_levels, out_levels = level_distribution(dry, rate), level_distribution(wet, rate)
    out_common = level_distribution(wet[:n], rate, reference=dry[:n])
    unverified = {"valid": False, "reason": "signal_alignment_unverified"}
    result = {"features_version": FEATURES_VERSION, "relation": "input_output", "samplerate": rate,
              "alignment": alignment,
              "di": {"levels": _file_levels(dry), "level_distribution": di_levels,
                     "segment_spectra": segment_spectra(dry, rate)},
              "output": {"levels": _file_levels(wet), "level_distribution": out_levels,
                         "level_distribution_on_di_windows": out_common if verified else unverified,
                         "segment_spectra": segment_spectra(wet, rate, di_onsets(dry, rate)) if verified else unverified},
              "level_change_output_minus_di": ({**_level_change(di_levels, out_common), "windows": "di_active"}
                                               if verified else unverified),
              "segment_output_minus_di": segment_delta(dry[:n], dry[:n], wet, rate, alignment_verified=verified)}
    result["transfer"] = _transfer(dry[:n], wet[:n], rate) if verified else unverified
    if not verified:
        result["output"]["resonance_peaks"] = resonance_peaks(wet, rate)
        return result
    track = _track(dry, rate, "di")
    result["f0"] = _track_summary(track)
    result["output"]["resonance_peaks"] = resonance_peaks(wet, rate, track=track, reference=dry)
    result["di"]["event_levels"] = event_levels(dry, rate)
    result.update(_paired(rate, dry[:n], dry[:n], wet, track, label_a="di", label_b="output", dry=dry[:n]))
    return result


def _transfer(dry: np.ndarray, wet: np.ndarray, rate: int) -> dict:
    from podgoai.analyze.transfer import compute_transfer_function
    try:
        full = compute_transfer_function(dry, wet, rate)
    except ValueError as error:
        return {"valid": False, "reason": str(error)}
    freqs, coherence = np.asarray(full["freqs"]), np.asarray(full["coherence"])
    band = (freqs >= 80.0) & (freqs <= 8000.0)
    return {"valid": True, "reason": None, "graphic_eq_10_db": full["graphic_eq_10"],
            "third_octave_31_db": full["third_octave_31"], "parametric_peaks": full["parametric_peaks"],
            "mean_coherence_80_8000": round(float(coherence[band].mean()), 3) if band.any() else None,
            "note": "H1 = Pxy/Pxx; a non-linear block lowers coherence and makes H(f) a linear approximation"}


def _verified_against(di: np.ndarray, outputs: dict[str, np.ndarray], rate: int) -> tuple[bool, dict]:
    checks = {name: residual_delay(di, output[:di.size], rate) for name, output in outputs.items()}
    verified = all(r.get("verified") and abs(r.get("lag_ms", 999)) <= MAX_ALIGNED_LAG_MS for r in checks.values())
    if verified and min(output.size for output in outputs.values()) < di.size:
        return False, {**checks, "reason": "render_length_mismatch"}
    return verified, checks


def _common_levels(a: np.ndarray, b: np.ndarray, dry: np.ndarray | None, ab_aligned: bool, rate: int) -> dict:
    """Own distributions plus B-minus-A on shared windows: the DI's, else A's when A/B align."""
    result = {"a": level_distribution(a, rate), "b": level_distribution(b, rate)}
    if dry is None and not ab_aligned:
        result["b_minus_a"] = {"valid": False, "reason": "no_aligned_common_windows", **{k: None for k in LEVEL_KEYS}}
        return result
    reference = dry if dry is not None else a
    n = min(a.size, b.size, reference.size)
    on_a = level_distribution(a[:n], rate, reference=reference[:n])
    on_b = level_distribution(b[:n], rate, reference=reference[:n])
    result["common_windows"] = "di_active" if dry is not None else "a_active"
    result["b_minus_a"] = {**_level_change(on_a, on_b), "windows": result["common_windows"]}
    return result


def analyze_ab(output_a, output_b, rate: int, di=None, *, repeat_a=None) -> dict:
    """Type C: what changed between two renders of the same DI.

    The null test aligns B to A itself and is valid only with a strong A/B
    correlation inside its lag limit. DI-relative parts need both outputs
    already aligned to the DI (|lag| <= 2 ms): without that the segment delta
    is invalid and the high-resolution delta uses A's own active frames.
    repeat_a is a second render of A's setting; it supplies the A/A noise
    that the exceeds_repeat_noise flags compare against. It never changes the
    A/B alignment or sections: its own DI alignment only decides whether the
    A/A segment delta exists, and each flag uses only valid A/A items. compare_same_di()
    remains the established A/B measurement and is not replaced.

    The P1 sections (envelope, descriptors, harmonics, noise) use the DI's
    notes, frames and pitch when aligned to it, else A's when the null test
    aligns A and B, else are omitted; strength response and separation need
    the aligned DI.
    """
    a, b = _signal(output_a), _signal(output_b)
    repeat = None if repeat_a is None else _signal(repeat_a)
    dry = None if di is None else _signal(di)
    if dry is not None:
        verified, checks = _verified_against(dry, {"a": a, "b": b}, rate)
    else:
        verified, checks = False, {"reason": "no_di"}
    null = null_test(a, b, rate)
    result = {"features_version": FEATURES_VERSION, "relation": "differential_ab", "samplerate": rate,
              "alignment": {"di_verified": verified, "checks": checks, "max_lag_ms": MAX_ALIGNED_LAG_MS,
                            "null_test": "own A/B correlation and lag limit"},
              "high_res": high_res_delta(a, b, rate, reference=dry if verified else None),
              "null": null,
              "segment": None if dry is None else segment_delta(dry, a, b, rate, alignment_verified=verified),
              "level_distribution": _common_levels(a, b, dry if verified else None, null["valid"], rate)}
    reference = dry if verified else (a if null["valid"] else None)
    if reference is None:
        result["paired_reason"] = "no_di_or_ab_alignment"
        result["resonance_peaks"] = {"a": resonance_peaks(a, rate), "b": resonance_peaks(b, rate)}
    else:
        track = _track(reference, rate, "di" if verified else "a")
        result["f0"] = _track_summary(track)
        result["paired_reference"] = track["source"]
        ref_kw = {"reference": dry} if verified else {}
        result["resonance_peaks"] = {"a": resonance_peaks(a, rate, track=track, **ref_kw),
                                     "b": resonance_peaks(b, rate, track=track, **ref_kw)}
        result.update(_paired(rate, reference, a, b, track, label_a="a", label_b="b",
                              dry=dry if verified else None))
    aa = None
    if repeat is not None:
        aa = analyze_repeat(a, repeat, rate, dry if verified else None)
        result["repeatability"] = aa
    result["significance"] = apply_repeatability(result, aa)
    return result


def analyze_repeat(output_a, repeat_a, rate: int, di=None) -> dict:
    """A/A differences of two renders of one setting; the DI segment delta only when both align to the DI."""
    a, repeat = _signal(output_a), _signal(repeat_a)
    dry = None if di is None else _signal(di)
    if dry is not None:
        verified, checks = _verified_against(dry, {"a": a, "repeat_a": repeat}, rate)
    else:
        verified, checks = False, {"reason": "no_aligned_di"}
    return {"features_version": FEATURES_VERSION, **repeatability(a, repeat, rate, dry if verified else None),
            "di_verified": verified, "di_checks": checks}

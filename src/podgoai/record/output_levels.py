"""Absolute, sample-weighted output levels; never label processed output DI."""
import math
import numpy as np
from podgoai.analyze.modal_level import window_stats, aggregate

VERSION = 2


def signature():
    import hashlib
    from pathlib import Path
    from podgoai.analyze import modal_level
    digest = hashlib.sha256(np.__version__.encode())
    import podgoai.analyze as analysis
    for path in (Path(__file__),Path(modal_level.__file__),*sorted(Path(analysis.__file__).parent.glob("*.py"))):
        digest.update(path.read_bytes())
    return digest.hexdigest()

def db(power):
    return 10 * math.log10(power) if power > 0 else None


def levels(audio, rate):
    data = np.asarray(audio, dtype=np.float64).reshape(-1)
    if rate <= 0 or not data.size or not np.isfinite(data).all():
        raise ValueError("nonfinite or empty measurement")
    n = max(1, round(rate * .01))
    starts = np.arange(0, data.size, n)
    counts = np.minimum(n, data.size - starts)
    energy = np.add.reduceat(data * data, starts)
    powers = energy / counts
    active = powers > max(float(powers.max()) * .001, 1e-12)
    samples = int(counts[active].sum())
    peak = float(np.abs(data).max())
    from podgoai.analyze import spectral_statistics
    return {"frequency_analysis": spectral_statistics(data,rate), "samples": int(data.size), "energy_sum": float(np.sum(data * data)),
        "active_samples": samples, "active_energy_sum": float(energy[active].sum()),
        "rms_dbfs": db(float(np.mean(data * data))),
        "active_rms_dbfs": db(float(energy[active].sum()) / samples) if samples else None,
        "peak_dbfs": 20 * math.log10(peak) if peak else None,
        "peak_amplitude": peak, "clip_samples": int(np.count_nonzero(np.abs(data) >= .999)),
        "modal_windows": window_stats(data, data, rate),
        "active_policy": "own 10ms windows within 30dB of peak; above -120dBFS"}


def pooled(rows):
    if not rows:
        return {"valid": False, "reason": "no_measurements"}
    count = sum(r["samples"] for r in rows)
    active_count = sum(r["active_samples"] for r in rows)
    energy = sum(r["energy_sum"] for r in rows)
    active_energy = sum(r["active_energy_sum"] for r in rows)
    peak = max(r["peak_amplitude"] for r in rows)
    mode = aggregate([{"a_mode_level": r["modal_windows"]} for r in rows])
    modal = {"valid": mode["valid"], "window_ms": 10, "bin_db": .5}
    if mode["valid"]:
        modal.update(dbfs=mode["a_dbfs"], bin_dbfs=mode["a_modal_bin_dbfs"],
                     selected_windows=mode["selected_windows"], tied_bins=mode["tied_bins"])
    else:
        modal["reason"] = mode.get("reason")
    from podgoai.analyze.weighting import metadata
    return {"frequency_weighting": metadata(), "frequency_analysis_scope": "per-file capture diagnostics; no averaging of spectral dB across takes",
        "valid": bool(energy > 0 and active_count and mode["valid"]),
        "files": len(rows), "samples": count, "rms_dbfs": db(energy / count),
        "active_rms_dbfs": db(active_energy / active_count) if active_count else None,
        "peak_dbfs": 20 * math.log10(peak) if peak else None,
        "clip_samples": sum(r["clip_samples"] for r in rows), "mode_10ms": modal,
        "aggregation": "pooled energy/sample counts; pooled output modal histogram, not mean dB"}


def report(di, output, rate):
    return {"version": VERSION, "analysis_signature":signature(), "samplerate": rate,
            "di_input": levels(di, rate), "final_output": levels(output, rate)}


MAX_DELAY_MS = 100.0
ALIGNMENT_KEYS = ("verified", "reason", "method", "lag_samples", "lag_ms", "correlation",
                  "peak_margin", "peak_ratio", "polarity", "valid_segments", "supporting_segments",
                  "segment_agreement", "spread_ms", "chance_agreement_bound")


def align(di, output, rate):
    """DI-to-output delay evidence for one capture, stored with it.

    `output` is the phrase plus its captured tail. The delay left after the
    stream-latency skip is searched within +-MAX_DELAY_MS on the same replay
    that produced the output. Only verified evidence permits event analysis.
    """
    from podgoai.analyze.alignment import residual_delay
    dry = np.asarray(di, dtype=np.float64).reshape(-1)
    wet = np.asarray(output, dtype=np.float64).reshape(-1)[: dry.size + round(rate * MAX_DELAY_MS / 1000.0)]
    try:
        found = residual_delay(dry, wet, rate, MAX_DELAY_MS)
    except Exception as exc:  # unverifiable, never a zero delay
        found = {"verified": False, "reason": "alignment_error: " + str(exc)}
    if found.get("verified") and not 0 <= found.get("lag_samples", -1) <= round(rate * MAX_DELAY_MS / 1000.0):
        found = {**found, "verified": False, "reason": "delay_outside_causal_range"}
    if found.get("verified"):
        found.setdefault("method", "level_envelope")
    return {**found, "analysis_signature": signature(), "search_ms": MAX_DELAY_MS,
            "reference": "replayed DI vs captured output of the same pass"}


def alignment_brief(alignment):
    brief = {key: alignment.get(key) for key in ALIGNMENT_KEYS if key in alignment}
    brief.setdefault("verified", False)
    return brief


def event_report(di, output, rate, alignment):
    """63:37 attack/common-sustain level of the output relative to its own DI.

    A single output has no A/B partner; the replayed DI is the reference side,
    so the deltas read output minus input. Unverified alignment leaves every
    value empty with the reason, never zero.
    """
    from podgoai.analyze import event_level as ev
    empty = {"valid": False, "reason": None, "reference": "di_input", "direction": "output_minus_di",
             "model": ev.MODEL, "metric": ev.METRIC, "unit": "dB", "attack_window_ms": 30,
             "weights": {"attack": ev.ATTACK_WEIGHT, "common_sustain": ev.SUSTAIN_WEIGHT},
             "valid_events": 0, "skipped_events": 0, "events": [],
             "attack_db": None, "common_sustain_db": None, "attack_common_sustain_db": None,
             "sustain_duration_delta_ms": None}
    if not alignment.get("verified"):
        return {**empty, "reason": "signal_alignment_unverified",
                "alignment_reason": alignment.get("reason")}
    lag = int(alignment["lag_samples"])
    dry = np.asarray(di, dtype=np.float64).reshape(-1)
    wet = np.asarray(output, dtype=np.float64).reshape(-1)[lag:lag + dry.size]
    if wet.size < dry.size:
        return {**empty, "reason": "aligned_output_truncated"}
    measured = ev.measure(dry, dry, wet, rate, alignment_verified=True)
    result = {**empty, "valid": bool(measured["valid"]), "reason": measured.get("reason"),
              "valid_events": len(measured["events"]), "skipped_events": len(measured.get("skipped_events", [])),
              "aligned_lag_samples": lag}
    result["events"] = [{"start_sample": e["start_sample"], "attack_db": e["attack_db"],
                         "common_sustain_db": e["common_sustain_db"]} for e in measured["events"]]
    if measured["valid"]:
        for key in ev.FIELDS:
            result[key] = measured[key]
        result["aggregation"] = measured["aggregation"]
    return result


def analyze(di, output, rate, alignment=None):
    """Absolute levels plus timing and event levels for one capture (offline)."""
    data = np.asarray(output, dtype=np.float32).reshape(-1)
    if alignment is None or alignment.get("analysis_signature") != signature():
        alignment = align(di, data, rate)
    return {"levels": report(di, data[:len(di)], rate), "alignment": alignment,
            "event_level": event_report(di, data, rate, alignment)}


def current(capture):
    """True when a stored capture carries today's levels, alignment and events."""
    now = signature()
    return ((capture.get("levels") or {}).get("analysis_signature") == now
            and (capture.get("alignment") or {}).get("analysis_signature") == now
            and "event_level" in capture)


def summarize(rows):
    return {"di_input": pooled([r["di_input"] for r in rows]),
            "final_output": pooled([r["final_output"] for r in rows]),
            "level_reference": "absolute dBFS, no A/B comparison"}


def summarize_events(captures):
    """One response block: per-take timing and 63:37 values plus the pooled result.

    Pooled values use every valid DI event of every take (median per metric,
    then 63:37) and exist only when every take verified its alignment.
    """
    from podgoai.analyze import event_level as ev
    rows, failed = [], []
    for item in captures:
        event, alignment = item.get("event_level") or {}, item.get("alignment") or {}
        final = (item.get("levels") or {}).get("final_output") or {}
        rows.append({"take": item.get("take"), "rms_dbfs": final.get("rms_dbfs"),
            "peak_dbfs": final.get("peak_dbfs"), "valid": bool(event.get("valid")),
            "reason": event.get("reason"), "alignment_reason": event.get("alignment_reason"),
            "valid_events": event.get("valid_events", 0), "skipped_events": event.get("skipped_events", 0),
            "attack_db": event.get("attack_db"), "common_sustain_db": event.get("common_sustain_db"),
            "attack_common_sustain_db": event.get("attack_common_sustain_db"),
            "alignment": alignment_brief(alignment)})
        if not event.get("valid"):
            failed.append({"take": item.get("take"), "reason": event.get("reason") or "missing_event_analysis",
                           "alignment_reason": alignment.get("reason")})
    base = {"valid": False, "reason": None, "model": ev.MODEL, "metric": ev.METRIC, "unit": "dB",
            "reference": "di_input", "direction": "output_minus_di",
            "weights": {"attack": ev.ATTACK_WEIGHT, "common_sustain": ev.SUSTAIN_WEIGHT},
            "attack_window_ms": 30, "calibrated_for_user": False,
            "attack_db": None, "common_sustain_db": None, "attack_common_sustain_db": None,
            "valid_events": sum(r["valid_events"] for r in rows), "takes": rows,
            "failed_takes": failed,
            "alignment": {"all_verified": bool(rows) and all(r["alignment"]["verified"] for r in rows),
                "lag_ms": [r["alignment"].get("lag_ms") for r in rows],
                "min_correlation": min((r["alignment"]["correlation"] for r in rows
                                        if r["alignment"].get("correlation") is not None), default=None),
                "methods": [r["alignment"].get("method") for r in rows],
                "min_supporting_segments": min((r["alignment"]["supporting_segments"] for r in rows
                                                if r["alignment"].get("supporting_segments")), default=None)}}
    if not rows or failed:
        return {**base, "reason": "take_event_analysis_unavailable" if rows else "no_measurements"}
    events = [e for item in captures for e in item["event_level"]["events"]]
    if not events:
        return {**base, "reason": "no_valid_di_events"}
    attack = float(np.median([e["attack_db"] for e in events]))
    sustain = float(np.median([e["common_sustain_db"] for e in events]))
    return {**base, "valid": True, "attack_db": attack, "common_sustain_db": sustain,
            "attack_common_sustain_db": ev.ATTACK_WEIGHT * attack + ev.SUSTAIN_WEIGHT * sustain,
            "aggregation": "median over every valid DI event of every take; weighted 63:37",
            "release_and_extra_sustain_in_level": False}

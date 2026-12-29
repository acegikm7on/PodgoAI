"""Which parts of a DI suit which analysis, chosen from the DI itself.

Notes come from the DI's onsets and voiced ends; pitch from its pYIN track.
A single note is a monophonic, stably pitched note long enough for harmonic
and decay analysis. Each purpose reports whether the DI supports it and why
not, so a missing capability is explicit rather than an empty result.
Nothing here judges the playing or the tone.
"""
from __future__ import annotations

import math

import numpy as np

from podgoai.analyze.relations.dynamics import MIN_EVENTS, MIN_GAP_MS, MIN_STRENGTH_RANGE_DB, _event_windows, _power_db
from podgoai.analyze.relations.features import ATTACK_MS, MIN_NOTE_COVERAGE, _signal, window_levels_db
from podgoai.analyze.relations.noise import MIN_NOISE_SECONDS, QUIET_SHARE, WELCH_NFFT
from podgoai.analyze.relations.timbre import f0_track

MIN_VOICED_SHARE = 0.6
MAX_PITCH_IQR_CENTS = 30.0
MIN_SINGLE_NOTE_S = 0.3
MIN_DECAY_NOTE_S = 0.5
MIN_HARMONIC_NOTES = 3
QUIET_MARGIN_DB = 6.0
QUIET_BELOW_PEAK_DB = 40.0
MAX_LISTED = 12


def _round(value, digits=3):
    return None if value is None or not math.isfinite(value) else round(float(value), digits) + 0.0


def _note_pitch(track: dict, start_s: float, end_s: float) -> dict:
    if not track.get("valid"):
        return {"voiced_share": None, "f0_hz": None, "pitch_iqr_cents": None}
    times, f0 = np.asarray(track["times_s"]), np.asarray(track["f0_hz"], dtype=float)
    inside = (times >= start_s + ATTACK_MS / 1000.0) & (times <= end_s)
    if not inside.any():
        return {"voiced_share": 0.0, "f0_hz": None, "pitch_iqr_cents": None}
    values = f0[inside]
    voiced = values[np.isfinite(values)]
    share = float(voiced.size / values.size)
    if voiced.size < 3:
        return {"voiced_share": _round(share), "f0_hz": None, "pitch_iqr_cents": None}
    median = float(np.median(voiced))
    cents = 1200.0 * np.log2(voiced / median)
    iqr = float(np.percentile(cents, 75) - np.percentile(cents, 25))
    return {"voiced_share": _round(share), "f0_hz": _round(median, 1), "pitch_iqr_cents": _round(iqr, 1)}


def _quiet_runs(data: np.ndarray, rate: int) -> tuple[list[dict], float]:
    levels, size = window_levels_db(data, rate)
    finite = np.isfinite(levels)
    if finite.sum() < 20:
        return [], 0.0
    cut = min(float(np.quantile(levels[finite], QUIET_SHARE)) + QUIET_MARGIN_DB,
              float(np.max(levels[finite])) - QUIET_BELOW_PEAK_DB)
    quiet = finite & (levels <= cut)
    need = math.ceil(WELCH_NFFT / size)
    runs, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if i - start >= need:
                runs.append({"start_s": _round(start * size / rate), "end_s": _round(i * size / rate)})
            start = None
    return runs, sum(r["end_s"] - r["start_s"] for r in runs)


def select_segments(di, rate: int, track: dict | None = None) -> dict:
    """Notes, single notes, gaps and quiet runs of a DI, and which analyses it supports.

    single_notes: voiced share >= 0.6 after the attack, pitch IQR <= 30 cents
    and at least 0.3 s from onset to the DI's voiced end, longest first. Each
    note lists start_s (onset), end_s (voiced end) and limit_s (next onset or
    file end), so a crop to limit_s keeps the whole decay. quiet_runs are
    contiguous 10 ms windows within 6 dB of the quietest 5% and at least 40 dB
    below the loudest window, so note tails of a phrase without silence do not
    count, each at least as long as one hum analysis frame.
    """
    data = _signal(di)
    track = f0_track(data, rate) if track is None else track
    notes = []
    for e in _event_windows(data, rate):
        start_s, end_s, limit_s = e["start"] / rate, e["end"] / rate, e["limit"] / rate
        notes.append({"start_s": _round(start_s), "end_s": _round(end_s), "limit_s": _round(limit_s),
                      "duration_s": _round(end_s - start_s), "gap_after_s": None if e["last"] else _round(limit_s - end_s),
                      "attack_dbfs": _round(_power_db(data[e["start"]:e["attack_end"]]), 2),
                      **_note_pitch(track, start_s, end_s)})
    single = [n for n in notes if n["voiced_share"] is not None and n["voiced_share"] >= MIN_VOICED_SHARE
              and n["pitch_iqr_cents"] is not None and n["pitch_iqr_cents"] <= MAX_PITCH_IQR_CENTS
              and n["duration_s"] >= MIN_SINGLE_NOTE_S]
    single.sort(key=lambda n: (-n["duration_s"], n["start_s"]))
    pitches = sorted({int(round(12 * math.log2(n["f0_hz"] / 440.0))) for n in single if n["f0_hz"]})
    attacks = [n["attack_dbfs"] for n in notes if n["attack_dbfs"] is not None]
    spread = (float(np.percentile(attacks, 90) - np.percentile(attacks, 10)) if len(attacks) >= MIN_EVENTS else None)
    gaps = [n for n in notes if n["gap_after_s"] is not None and n["gap_after_s"] * 1000.0 >= MIN_GAP_MS]
    runs, quiet_s = _quiet_runs(data, rate)
    decay_notes = [n for n in single if n["duration_s"] >= MIN_DECAY_NOTE_S]

    def verdict(ok, reason, **extra):
        return {"supported": bool(ok), "reason": None if ok else reason, **extra}
    purposes = {
        "harmonics": verdict(len(single) >= MIN_HARMONIC_NOTES, "too_few_single_notes", single_notes=len(single)),
        "fixed_resonance": verdict(len(pitches) >= MIN_NOTE_COVERAGE, "too_few_distinct_pitches",
                                   distinct_pitches=len(pitches)),
        "decay": verdict(bool(decay_notes), "no_single_note_of_0.5_s", notes=len(decay_notes)),
        "strength_fit": verdict(spread is not None and spread >= MIN_STRENGTH_RANGE_DB,
                                "too_few_events" if spread is None else "strength_range_below_6_db",
                                attack_spread_db=_round(spread, 2), alternative="level_ladder"),
        "separation": verdict(len(gaps) >= MIN_EVENTS, "too_few_gaps_of_20_ms", gaps=len(gaps)),
        "hum": verdict(quiet_s >= MIN_NOISE_SECONDS, "no_quiet_run_long_enough", quiet_seconds=_round(quiet_s, 2),
                       min_run_seconds=_round(WELCH_NFFT / rate, 2)),
        "wet_tail": verdict(True, None, note="measure_output captures 1.5 s after the DI ends"),
    }
    return {"valid": bool(notes), "reason": None if notes else "no_notes", "seconds": _round(data.size / rate, 2),
            "notes": len(notes), "f0": {k: track.get(k) for k in ("valid", "reason", "voiced_share", "f0_median_hz")},
            "attack_spread_db": _round(spread, 2), "single_notes": single[:MAX_LISTED],
            "single_notes_total": len(single), "distinct_pitches": len(pitches), "gaps": len(gaps),
            "quiet_runs": runs, "purposes": purposes,
            "rules": {"single_note": {"min_voiced_share": MIN_VOICED_SHARE, "max_pitch_iqr_cents": MAX_PITCH_IQR_CENTS,
                                      "min_seconds": MIN_SINGLE_NOTE_S}}}

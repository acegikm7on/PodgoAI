"""Event dynamics: picking-strength response, envelope shape, note separation and wet tail.

Every paired measure uses the DI's onsets and the DI's own voiced end, so the
output is measured on the same playing as its input. Invalid values are None
with a reason; nothing here judges tone quality.
"""
from __future__ import annotations

import math

import numpy as np

from podgoai.analyze.event_level import _voiced_end, di_onsets
from podgoai.analyze.relations.features import ATTACK_MS, MIN_SUSTAIN_MS, _signal

MIN_EVENTS = 6
MIN_STRENGTH_RANGE_DB = 6.0
RISE_SEARCH_MS = 100.0
PRE_ONSET_MS = 10.0
MIN_DECAY_MS = 100.0
MIN_GAP_MS = 20.0
TAIL_FLOOR_DB = 40.0
STRENGTH_BINS = ("soft", "medium", "hard")


def _power_db(x: np.ndarray) -> float | None:
    if not x.size:
        return None
    power = float(np.mean(x * x))
    return 10.0 * math.log10(power) if power > 0 else None


def _round(value, digits=2):
    return None if value is None or not math.isfinite(value) else round(float(value), digits) + 0.0


def _median(values, digits=2):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return _round(float(np.median(values)), digits) if values else None


def _event_windows(reference: np.ndarray, rate: int, onsets=None) -> list[dict]:
    """Onset, attack end, the reference's own voiced end and the next onset for each event."""
    events = di_onsets(reference, rate) if onsets is None else list(onsets)
    attack = max(1, round(ATTACK_MS / 1000.0 * rate))
    minimum = max(1, round(MIN_SUSTAIN_MS / 1000.0 * rate))
    hop = max(1, round(0.01 * rate))
    rows = []
    for index, start in enumerate(events):
        limit = events[index + 1] if index + 1 < len(events) else reference.size
        if limit < start + attack + minimum:
            continue
        end = _voiced_end(reference, start, limit, round(0.03 * rate), hop)
        if end is None:
            continue
        rows.append({"start": int(start), "attack_end": int(start + attack), "end": int(end), "limit": int(limit),
                     "last": index + 1 == len(events)})
    return rows


def event_levels(signal, rate: int) -> dict:
    """Distribution of the signal's own per-note attack levels (first 50 ms of each onset).

    Unlike window percentiles it counts each note once and ignores pauses and
    noise between notes.
    """
    data = _signal(signal)
    values = [_power_db(data[e["start"]:e["attack_end"]]) for e in _event_windows(data, rate)]
    values = [v for v in values if v is not None]
    base = {"events": len(values), "window_ms": ATTACK_MS, "unit": "dBFS RMS",
            "p10_dbfs": None, "p50_dbfs": None, "p90_dbfs": None, "spread_db": None}
    if len(values) < MIN_EVENTS:
        return {**base, "valid": False, "reason": "too_few_events"}
    p10, p50, p90 = (float(np.percentile(values, q)) for q in (10, 50, 90))
    return {**base, "valid": True, "reason": None, "p10_dbfs": _round(p10), "p50_dbfs": _round(p50),
            "p90_dbfs": _round(p90), "spread_db": _round(p90 - p10)}


def _fit(x: list[float], y: list[float]) -> dict:
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * np.asarray(x) + intercept
    total = float(np.sum((np.asarray(y) - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum((np.asarray(y) - predicted) ** 2)) / total if total > 0 else None
    return {"slope": _round(slope, 3), "r2": _round(r2, 3),
            "effective_ratio": _round(1.0 / slope, 2) if slope > 0.05 else None}


def _assign_strength(rows: list[dict]) -> None:
    """Soft/medium/hard thirds by DI attack-level rank, fixed per note for every section."""
    ranked = sorted((i for i, r in enumerate(rows) if r["di_attack"] is not None), key=lambda i: rows[i]["di_attack"])
    for label, part in zip(STRENGTH_BINS, np.array_split(np.array(ranked, dtype=int), 3)):
        for i in part:
            rows[int(i)]["strength"] = label


def _response(rows: list[dict], key: str) -> dict:
    used = [r for r in rows if r.get("strength") and r["di_" + key] is not None and r["out_" + key] is not None]
    if len(used) < MIN_EVENTS:
        return {"valid": False, "reason": "too_few_events", "events": len(used)}
    x = np.array([r["di_" + key] for r in used])
    y = np.array([r["out_" + key] for r in used])
    labels = np.array([r["strength"] for r in used])
    spread = float(np.percentile(x, 90) - np.percentile(x, 10))
    groups = [labels == label for label in STRENGTH_BINS]
    bins = [{"strength": label, "events": int(g.sum()), "di_dbfs": _median(x[g]), "output_dbfs": _median(y[g]),
             "gain_db": _median(y[g] - x[g])} for label, g in zip(STRENGTH_BINS, groups)]
    result = {"valid": True, "reason": None, "events": len(used), "input_spread_db": _round(spread), "bins": bins,
              "gain_spread_db": (None if bins[0]["gain_db"] is None or bins[2]["gain_db"] is None
                                 else _round(bins[0]["gain_db"] - bins[2]["gain_db"]))}
    if spread < MIN_STRENGTH_RANGE_DB:
        return {**result, "slope": None, "r2": None, "effective_ratio": None,
                "fit_reason": "insufficient_strength_range"}
    return {**result, **_fit(list(x), list(y)), "fit_reason": None}


def strength_response(di, output, rate: int) -> dict:
    """Output level against DI level per note, for the attack and the sustain.

    Notes are grouped once into soft/medium/hard thirds by DI attack-level rank
    and keep that group in the sustain bins, so a hard but fast-decaying note
    stays "hard". The sustain fit still regresses sustain levels.
    gain_spread_db is soft gain minus hard gain (positive: hard notes gain less).
    slope is the output-dB per input-dB fit across notes and effective_ratio its
    inverse; with drive or saturation it describes the chain, not a static
    compressor curve. The output must already be aligned to the DI.
    """
    dry, wet = _signal(di), _signal(output)
    if wet.size < dry.size:
        return {"valid": False, "reason": "render_length_mismatch"}
    rows = []
    for e in _event_windows(dry, rate):
        sustain = e["end"] >= e["attack_end"] + round(MIN_SUSTAIN_MS / 1000.0 * rate)
        rows.append({"di_attack": _power_db(dry[e["start"]:e["attack_end"]]),
                     "out_attack": _power_db(wet[e["start"]:e["attack_end"]]),
                     "di_sustain": _power_db(dry[e["attack_end"]:e["end"]]) if sustain else None,
                     "out_sustain": _power_db(wet[e["attack_end"]:e["end"]]) if sustain else None})
    _assign_strength(rows)
    attack, sustain = _response(rows, "attack"), _response(rows, "sustain")
    return {"valid": attack["valid"], "reason": attack.get("reason"), "attack_window_ms": ATTACK_MS,
            "grouping": "di_attack_rank",
            "attack": attack, "sustain": sustain,
            "note": "fit across notes of this phrase; not a static compressor curve"}


def strength_delta(a: dict, b: dict) -> dict:
    """B-minus-A gain per strength third and change of slope, for responses on the same DI."""
    out = {}
    for key in ("attack", "sustain"):
        ra, rb = a.get(key) or {}, b.get(key) or {}
        if not (ra.get("valid") and rb.get("valid")):
            out[key] = None
            continue
        out[key] = {"gain_db": {x["strength"]: (None if x["gain_db"] is None or y["gain_db"] is None
                                                else _round(y["gain_db"] - x["gain_db"]))
                                for x, y in zip(ra["bins"], rb["bins"])},
                    "gain_spread_db": (None if ra["gain_spread_db"] is None or rb["gain_spread_db"] is None
                                       else _round(rb["gain_spread_db"] - ra["gain_spread_db"])),
                    "slope": (None if ra.get("slope") is None or rb.get("slope") is None
                              else _round(rb["slope"] - ra["slope"], 3))}
    return out


def _envelope_row(x: np.ndarray, e: dict, rate: int) -> dict | None:
    ms = max(1, round(rate / 1000.0))
    first = max(0, e["start"] - round(PRE_ONSET_MS / 1000.0 * rate))
    stop = min(e["limit"], e["start"] + round(RISE_SEARCH_MS / 1000.0 * rate))
    seg = x[first:stop]
    count = seg.size // ms
    if count < 3:
        return None
    env = np.sqrt(np.mean(seg[:count * ms].reshape(count, ms) ** 2, axis=1))
    peak_index = int(np.argmax(env))
    peak = float(env[peak_index])
    if peak <= 0:
        return None
    rising = env[:peak_index + 1]
    i90 = int(np.argmax(rising >= 0.9 * peak))
    i10 = int(np.argmax(rising >= 0.1 * peak))
    hop = max(1, round(0.01 * rate))
    end = _voiced_end(x, e["start"], e["limit"], round(0.03 * rate), hop)
    if end is None:
        return None
    peak_sample = first + peak_index * ms
    body_start = peak_sample + round(0.03 * rate)
    decay = overshoot = None
    if end - body_start >= round(MIN_DECAY_MS / 1000.0 * rate):
        body = x[body_start:end]
        frames = body.size // hop
        levels = np.sqrt(np.mean(body[:frames * hop].reshape(frames, hop) ** 2, axis=1))
        keep = levels > 0
        if keep.sum() >= 5:
            t = np.arange(frames)[keep] * hop / rate
            decay = float(np.polyfit(t, 20.0 * np.log10(levels[keep]), 1)[0])
        rms = math.sqrt(float(np.mean(body * body)))
        overshoot = 20.0 * math.log10(peak / rms) if rms > 0 else None
    return {"rise_ms": float(i90 - i10), "overshoot_db": overshoot, "decay_db_per_s": decay,
            "sustain_ms": 1000.0 * (end - e["start"]) / rate, "capped": end >= e["limit"]}


ENVELOPE_KEYS = ("rise_ms", "overshoot_db", "decay_db_per_s", "sustain_ms")


def envelope(signal, rate: int, reference=None) -> dict:
    """Per-note envelope: 10-90% rise, attack overshoot, sustain decay and duration.

    Notes come from the reference's onsets (normally the DI) or the signal's
    own. rise_ms has 1 ms resolution; overshoot_db is the 1 ms attack peak over
    the sustain RMS; decay_db_per_s fits the 10 ms level in dB from 30 ms after
    the peak to the signal's own voiced end (30 dB below its first 30 ms).
    capped_share counts notes still sounding at the next onset.
    """
    data = _signal(signal)
    ref = data if reference is None else _signal(reference)
    rows = [_envelope_row(data, e, rate) for e in _event_windows(ref, rate)] if data.size >= ref.size else []
    rows = [r for r in rows if r is not None]
    base = {"onsets": "own" if reference is None else "reference", "events": len(rows), "rows": rows}
    if len(rows) < MIN_EVENTS:
        return {**base, "valid": False, "reason": "too_few_events", **{k: None for k in ENVELOPE_KEYS},
                "capped_share": None}
    return {**base, "valid": True, "reason": None, **{k: _median([r[k] for r in rows]) for k in ENVELOPE_KEYS},
            "capped_share": _round(float(np.mean([r["capped"] for r in rows])), 3)}


def envelope_delta(a: dict, b: dict) -> dict:
    """Median per-note B-minus-A envelope differences; both must use the same onsets."""
    if not (a.get("valid") and b.get("valid")) or len(a["rows"]) != len(b["rows"]):
        return {"valid": False, "reason": "envelope_invalid_or_unpaired", **{k: None for k in ENVELOPE_KEYS}}
    return {"valid": True, "reason": None,
            **{k: _median([None if x[k] is None or y[k] is None else y[k] - x[k] for x, y in zip(a["rows"], b["rows"])])
               for k in ENVELOPE_KEYS}}


def separation_tail(di, output, rate: int) -> dict:
    """Output energy left between notes and after the last note, relative to the note body.

    inter_note_residual_db: per note with a DI gap of at least 20 ms, output
    energy per sample in the gap over the note body (onset to DI voiced end);
    more negative means more separated. di_inter_note_residual_db is the same on
    the DI. wet tail: output energy after the last note's DI end over that
    note's body, and the time until the output stays 40 dB below the body RMS
    (None when it does not within the captured audio).
    """
    dry, wet = _signal(di), _signal(output)
    if wet.size < dry.size:
        return {"valid": False, "reason": "render_length_mismatch"}
    events = _event_windows(dry, rate)
    gap_min = round(MIN_GAP_MS / 1000.0 * rate)
    out_res, di_res = [], []
    zero = {"output": 0, "di": 0}
    gaps = 0
    for e in events:
        if e["last"] or e["limit"] - e["end"] < gap_min:
            continue
        gaps += 1
        for name, x, values in (("output", wet, out_res), ("di", dry, di_res)):
            b, g = _power_db(x[e["start"]:e["end"]]), _power_db(x[e["end"]:e["limit"]])
            if b is not None and g is None:
                zero[name] += 1
            elif b is not None:
                values.append(g - b)
    result = {"gaps": gaps, "digital_zero_gaps": zero, "inter_note_residual_db": _median(out_res),
              "di_inter_note_residual_db": _median(di_res)}
    result["added_residual_db"] = (None if result["inter_note_residual_db"] is None
                                   or result["di_inter_note_residual_db"] is None
                                   else _round(result["inter_note_residual_db"] - result["di_inter_note_residual_db"]))
    result["tail"] = _tail(wet, events[-1], rate) if events else None
    result["valid"] = bool(gaps) or result["tail"] is not None
    result["reason"] = None if result["valid"] else "no_gaps_or_final_note"
    return result


def _tail(wet: np.ndarray, last: dict, rate: int) -> dict:
    body = wet[last["start"]:last["end"]]
    tail = wet[last["end"]:]
    energy_body = float(np.sum(body * body))
    hop = max(1, round(0.01 * rate))
    frames = tail.size // hop
    out = {"available_ms": _round(1000.0 * tail.size / rate, 1), "energy_db": None, "digital_zero": None,
           "decay_to_floor_ms": None}
    if energy_body <= 0 or not frames:
        return out
    energy_tail = float(np.sum(tail * tail))
    out["digital_zero"] = energy_tail == 0.0
    out["energy_db"] = _round(10.0 * math.log10(energy_tail / energy_body)) if energy_tail > 0 else None
    floor = math.sqrt(energy_body / body.size) * 10 ** (-TAIL_FLOOR_DB / 20.0)
    levels = np.sqrt(np.mean(tail[:frames * hop].reshape(frames, hop) ** 2, axis=1))
    above = np.nonzero(levels >= floor)[0]
    last_above = int(above[-1]) + 1 if above.size else 0
    out["decay_to_floor_ms"] = None if last_above >= frames else _round(1000.0 * last_above * hop / rate, 1)
    return out


def separation_delta(a: dict, b: dict) -> dict:
    def minus(x, y):
        return None if x is None or y is None else _round(y - x)
    ta, tb = a.get("tail") or {}, b.get("tail") or {}
    return {"inter_note_residual_db": minus(a.get("inter_note_residual_db"), b.get("inter_note_residual_db")),
            "tail_energy_db": minus(ta.get("energy_db"), tb.get("energy_db")),
            "tail_decay_to_floor_ms": minus(ta.get("decay_to_floor_ms"), tb.get("decay_to_floor_ms"))}

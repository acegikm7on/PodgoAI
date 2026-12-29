"""Virtual replay inputs generated in memory: a crop and/or digital gain of a take, or a test signal.

References are plain strings accepted wherever a take id is:

- ``<take_id>@start=1.25,end=3.5,gain=-6`` crops the take's DI to start..end
  seconds (5 ms fades at cut edges) and applies a digital gain in dB.
- ``signal:<kind>@name=value,...`` generates a test signal (see
  analyze.relations.test_signals.SIGNALS for kinds, defaults and bounds).

Nothing is written to disk and the source take is never modified. The
measurement identity stays the content hash of the generated samples, so the
same reference always maps to the same capture cache and a different crop or
gain to a different one. Digital gain changes input level only; it does not
reproduce how picking harder changes the guitar's own tone.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from podgoai.analyze.relations import test_signals

SIGNAL_PREFIX = "signal:"
SEPARATOR = "@"
TAKE_KEYS = ("start", "end", "gain")
GAIN_RANGE_DB = (-40.0, 12.0)
MIN_SEGMENT_S = 0.25
EDGE_FADE_MS = 5.0
DEFAULT_LADDER_DB = (-18.0, -15.0, -12.0, -9.0, -6.0, -3.0, 0.0)


def is_virtual(ref) -> bool:
    return isinstance(ref, str) and (ref.startswith(SIGNAL_PREFIX) or SEPARATOR in ref)


def _number(value: float) -> str:
    return f"{float(value):.6g}"


def _arguments(text: str) -> dict[str, str]:
    out = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, equals, value = item.partition("=")
        name, value = name.strip(), value.strip()
        if not equals or not name or not value:
            raise ValueError(f"virtual input argument {item!r} must be name=value")
        if name in out:
            raise ValueError(f"virtual input argument {name} given twice")
        out[name] = value
    return out


def _float(name: str, value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"virtual input {name} must be a number") from None
    if not np.isfinite(number):
        raise ValueError(f"virtual input {name} must be finite")
    return number


def parse(ref: str) -> dict:
    """Validated specification of a virtual reference; raises ValueError."""
    ref = str(ref).strip()
    if ref.startswith(SIGNAL_PREFIX):
        kind, _, args = ref[len(SIGNAL_PREFIX):].partition(SEPARATOR)
        params = {k: _float(k, v) for k, v in _arguments(args).items()}
        return {"type": "signal", "kind": kind, "params": test_signals.normalize(kind, params)}
    parent, _, args = ref.partition(SEPARATOR)
    values = _arguments(args)
    if not parent.strip() or not values:
        raise ValueError("virtual take input must be <take_id>@start=..,end=..,gain=..")
    unknown = set(values) - set(TAKE_KEYS)
    if unknown:
        raise ValueError(f"virtual take input does not take {', '.join(sorted(unknown))}")
    start = round(_float("start", values.get("start", "0")), 3)
    end = round(_float("end", values["end"]), 3) if "end" in values else None
    gain = round(_float("gain", values.get("gain", "0")), 1)
    if start < 0 or (end is not None and end - start < MIN_SEGMENT_S):
        raise ValueError(f"virtual take segment must start at >= 0 and last at least {MIN_SEGMENT_S:g} s")
    if not GAIN_RANGE_DB[0] <= gain <= GAIN_RANGE_DB[1]:
        raise ValueError(f"virtual take gain must be within {GAIN_RANGE_DB[0]:g}..{GAIN_RANGE_DB[1]:g} dB")
    if is_virtual(parent.strip()):
        raise ValueError("virtual inputs cannot be nested")
    return {"type": "take", "parent": parent.strip(), "start": start, "end": end, "gain_db": gain}


def format_ref(spec: dict) -> str:
    """Canonical reference: fixed argument order, defaults omitted for takes, all values for signals."""
    if spec["type"] == "signal":
        args = ",".join(f"{k}={_number(v)}" for k, v in sorted(spec["params"].items()))
        return f"{SIGNAL_PREFIX}{spec['kind']}{SEPARATOR}{args}"
    args = []
    if spec.get("start"):
        args.append(f"start={_number(spec['start'])}")
    if spec.get("end") is not None:
        args.append(f"end={_number(spec['end'])}")
    if spec.get("gain_db"):
        args.append(f"gain={_number(spec['gain_db'])}")
    return spec["parent"] + (SEPARATOR + ",".join(args) if args else "")


def canonical(ref: str) -> str:
    """The canonical form of a virtual reference; a plain take id is returned stripped."""
    ref = str(ref).strip()
    return format_ref(parse(ref)) if is_virtual(ref) else ref


def _fade(x: np.ndarray, rate: int, head: bool, tail: bool) -> np.ndarray:
    n = min(int(EDGE_FADE_MS / 1000.0 * rate), x.size // 2)
    if n > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))
        if head:
            x[:n] *= ramp
        if tail:
            x[-n:] *= ramp[::-1]
    return x


def presets(ref: str) -> list[dict]:
    """Preset tags of a virtual input: its parent take's, or COMMON for a test signal."""
    from podgoai.record.takes import _common_record, find_take
    spec = parse(ref)
    if spec["type"] == "signal":
        return [_common_record()]
    return list(find_take(spec["parent"]).get("presets") or [])


def resolve(ref: str) -> tuple[dict, np.ndarray, int]:
    """(take-like record, float32 mono samples, rate) generated in memory."""
    from podgoai.analyze import CLIP_LEVEL
    from podgoai.record.reamp import di_from_take
    from podgoai.record.takes import _common_record, find_take, read_wav
    spec = parse(ref)
    name = format_ref(spec)
    if spec["type"] == "signal":
        samples = test_signals.generate(spec["kind"], spec["params"])
        return ({"id": name, "name": f"test {spec['kind']}", "virtual": spec, "presets": [_common_record()],
                 "di_channel": 1}, samples, test_signals.RATE)
    parent = find_take(spec["parent"])
    audio, rate = read_wav(Path(parent["path"]))
    di = np.asarray(di_from_take(parent, audio), dtype=np.float64)
    first = int(round(spec["start"] * rate))
    last = di.size if spec["end"] is None else int(round(spec["end"] * rate))
    if first >= di.size or last > di.size + int(0.01 * rate):
        raise ValueError(f"segment {spec['start']:g}..{spec['end']} s is outside take {spec['parent']} "
                         f"({di.size / rate:.3f} s)")
    x = _fade(di[first:min(last, di.size)].copy(), rate, first > 0, last < di.size)
    x *= 10 ** (spec["gain_db"] / 20.0)
    peak = float(np.max(np.abs(x), initial=0.0))
    if peak >= CLIP_LEVEL:
        raise ValueError(f"gain {spec['gain_db']:+g} dB clips take {spec['parent']} (peak {peak:.3f})")
    return ({"id": name, "name": f"{parent.get('name') or spec['parent']} {name.partition(SEPARATOR)[2]}",
             "parent": spec["parent"], "virtual": spec, "presets": list(parent.get("presets") or []),
             "di_channel": 1}, x.astype(np.float32), rate)


def level_ladder(take_id: str, steps=DEFAULT_LADDER_DB, start: float | None = None,
                 end: float | None = None) -> list[str]:
    """Canonical references of one take (or one segment of it) at each digital gain step."""
    return [format_ref({"type": "take", "parent": take_id, "start": round(float(start or 0.0), 3),
                        "end": None if end is None else round(float(end), 3), "gain_db": round(float(g), 1)})
            for g in steps]


def suggest(take_id: str, steps=DEFAULT_LADDER_DB) -> dict:
    """Segment selection of a take's DI and ready-to-measure virtual references.

    The level ladder uses the longest single note, cropped from 20 ms before its
    onset to the next onset so its whole decay is included; the full-DI ladder
    keeps the playing. Steps that would clip are listed under clipped_steps.
    """
    from podgoai.analyze.relations.segments import select_segments
    from podgoai.record.ab_capture import load_di
    if is_virtual(take_id):
        raise ValueError("suggest needs a stored take id, not a virtual input")
    take, di, rate = load_di(take_id)
    selection = select_segments(di, rate)
    out = {"take_id": take["id"], "name": take.get("name"), "selection": selection}
    notes = selection.get("single_notes") or []
    note = notes[0] if notes else None
    crop = None
    if note:
        first = max(0.0, note["start_s"] - 0.02)
        last = note["limit_s"] if note["limit_s"] - first >= MIN_SEGMENT_S else min(first + MIN_SEGMENT_S, di.size / rate)
        crop = (round(first, 3), round(last, 3)) if last - first >= MIN_SEGMENT_S else None

    def usable(refs):
        good, clipped = [], []
        for ref in refs:
            try:
                resolve(ref) if is_virtual(ref) else None
                good.append(ref)
            except ValueError:
                clipped.append(ref)
        return good, clipped
    full, full_clipped = usable(level_ladder(take["id"], steps))
    out["level_ladder_full"] = full
    if crop:
        single, single_clipped = usable(level_ladder(take["id"], steps, *crop))
        out["level_ladder_note"] = {"note": note, "refs": single}
    else:
        single_clipped = []
        out["level_ladder_note"] = {"note": None, "refs": [], "reason": "no_single_note"}
    out["clipped_steps"] = full_clipped + single_clipped
    seen, picks = set(), []
    for n in notes:
        pitch = None if not n.get("f0_hz") else int(round(12 * np.log2(n["f0_hz"] / 440.0)))
        if pitch in seen or n["limit_s"] - n["start_s"] < MIN_SEGMENT_S:
            continue
        seen.add(pitch)
        picks.append(format_ref({"type": "take", "parent": take["id"], "start": round(max(0.0, n["start_s"] - 0.02), 3),
                                 "end": round(n["limit_s"], 3), "gain_db": 0.0}))
    out["single_note_refs"] = picks[:6]
    out["test_signals"] = {kind: format_ref({"type": "signal", "kind": kind, "params": test_signals.normalize(kind)})
                           for kind in test_signals.SIGNALS}
    out["note"] = ("digital gain changes input level only; real picking-strength tone changes need played DIs. "
                   "Pass any reference as a take id to podgo_measure_output.")
    return out

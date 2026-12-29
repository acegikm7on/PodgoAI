"""Offline relation analysis of stored takes and output captures; no USB, no audio I/O."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from podgoai.record.output_job import RATE, load_input
from podgoai.record.output_listen import ListenError, aligned_body, completed_captures, load_output, usable

RELATIONS = ("single", "io", "ab", "repeat", "signal")


class RelationError(ValueError):
    pass


def _take_channels(take_id: str) -> tuple[np.ndarray, np.ndarray, int]:
    from podgoai.record.takes import find_take, read_wav
    take = find_take(take_id)
    samples, rate = read_wav(Path(take["path"]))
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise RelationError("a take must be stereo: DI on the left, tone on the right")
    return samples[:, 0].astype(np.float64), samples[:, 1].astype(np.float64), int(rate)


def _measured_job(store, job_id: str) -> dict:
    try:
        job = store.snapshot(job_id)
    except KeyError:
        raise RelationError(f"no job {job_id}") from None
    good, reason = usable(job)
    if not good:
        raise RelationError(f"job {job_id} is not a cleanly finished output measurement: {reason}")
    return job


def _job_inputs(job: dict, take: str, unavailable: list) -> list[dict]:
    """Captures with their verified replay DI; an input that can no longer be loaded is listed, not fatal."""
    from podgoai.record.reamp import resample
    captures = completed_captures(job)
    order = [t for t in job["definition"]["takes"] if t in captures and (not take or t == take)]
    if take and not order:
        raise RelationError(f"job {job['id']} has no capture of take {take}")
    pairs = []
    for take_id in order:
        capture = captures[take_id]
        try:
            dry, rate, identity = load_input(take_id)
        except (FileNotFoundError, OSError, ValueError) as error:
            unavailable.append({"job_id": job["id"], "take": take_id, "reason": str(error)})
            continue
        if identity != capture.get("input_id"):
            unavailable.append({"job_id": job["id"], "take": take_id, "reason": "replay input changed since the measurement"})
            continue
        pairs.append({"take": take_id, "capture": capture, "di": resample(dry, rate, RATE)})
    return pairs


def _body(pair: dict, full: bool = False) -> tuple[np.ndarray, bool]:
    """The DI-aligned phrase, or with full=True the aligned output including the captured tail."""
    output = load_output(pair["capture"])
    body, aligned = aligned_body(output, len(pair["di"]), pair["capture"].get("alignment"))
    if full:
        alignment = pair["capture"].get("alignment") or {}
        body = output[int(alignment["lag_samples"]) if aligned else 0:]
    return np.asarray(body, dtype=np.float64), aligned


def _capture_identity(capture: dict) -> dict:
    """Capture key (DI, audible chain, external chain, driver, device) and output hash from the cache."""
    import json
    try:
        with np.load(Path(capture["cache"]), allow_pickle=False) as cached:
            meta = json.loads(str(cached["metadata"]))
    except (OSError, ValueError, KeyError):
        return {"key": None, "output_sha256": None}
    return {"key": meta.get("key"), "output_sha256": meta.get("output_sha256")}


def repeat_check(job_a: dict, job_b: dict, repeat: dict, capture_a: dict, capture_repeat: dict) -> dict:
    """Whether repeat is an independent recording of A's exact setting; otherwise why not.

    The capture key covers the DI, audible chain digest, external chain,
    driver and device, so equal keys mean the same setting. An equal output
    hash means the same audio was read again (for example a cache reuse) and
    would understate the measurement noise.
    """
    if repeat["id"] in (job_a["id"], job_b["id"]):
        return {"valid": False, "reason": "repeat_is_a_or_b"}
    a, r = _capture_identity(capture_a), _capture_identity(capture_repeat)
    evidence = {"same_capture_key": None, "distinct_output": None,
                "repeat_reused_output": capture_repeat.get("reused_output")}
    if not (a["key"] and r["key"] and a["output_sha256"] and r["output_sha256"]):
        return {"valid": False, "reason": "capture_identity_unavailable", **evidence}
    evidence.update(same_capture_key=a["key"] == r["key"], distinct_output=a["output_sha256"] != r["output_sha256"])
    if not evidence["same_capture_key"]:
        return {"valid": False, "reason": "repeat_setting_differs", **evidence}
    if not evidence["distinct_output"]:
        return {"valid": False, "reason": "repeat_is_same_recording", **evidence}
    return {"valid": True, "reason": None, **evidence}


def _record_repeat(job: dict, repeat: dict, pair_a: dict, pair_r: dict, repeatability: dict) -> bool:
    from podgoai.record import repeat_noise
    a, r = _capture_identity(pair_a["capture"]), _capture_identity(pair_r["capture"])
    return repeat_noise.record(sha_a=a["output_sha256"], sha_b=r["output_sha256"], capture_key=a["key"],
                               input_id=pair_a["capture"]["input_id"], take=pair_a["take"],
                               jobs=[job["id"], repeat["id"]], repeatability=repeatability)


def _order(job: dict, side: dict):
    return lambda key: job["definition"]["takes"].index(side[key]["take"])


def _repeat_rows(store, job: dict, repeat_job: str, take: str, unavailable: list) -> dict:
    """A/A only: each shared input's repeat_check and, when it passes, the recorded differences."""
    from podgoai.analyze.relations import analyze_repeat
    repeat = _measured_job(store, repeat_job)
    if repeat["id"] == job["id"]:
        raise RelationError("A and the repeat are the same measurement")
    a_side = {p["capture"]["input_id"]: p for p in _job_inputs(job, take, unavailable)}
    r_side = {p["capture"]["input_id"]: p for p in _job_inputs(repeat, take, unavailable)}
    shared = sorted(set(a_side) & set(r_side), key=_order(job, a_side))
    if not shared:
        raise RelationError(f"A and the repeat share no loadable DI input; unavailable: {unavailable}")
    rows = []
    for key in shared:
        check = repeat_check(job, {"id": None}, repeat, a_side[key]["capture"], r_side[key]["capture"])
        row = {"take": a_side[key]["take"], "input_id": key, "repeat_check": check}
        if check["valid"]:
            aa = analyze_repeat(_body(a_side[key], full=True)[0], _body(r_side[key], full=True)[0], RATE,
                                a_side[key]["di"])
            row.update(repeatability=aa, repeat_noise_recorded=_record_repeat(job, repeat, a_side[key], r_side[key], aa))
        rows.append(row)
    return {"job_a": job["id"], "repeat_job": repeat["id"], "inputs": rows,
            "unshared_inputs": sorted((set(a_side) | set(r_side)) - set(shared)), "unavailable_inputs": unavailable}


def _signal_rows(job: dict, take: str, unavailable: list) -> dict:
    """Test-signal captures analysed against the stimulus generated from their reference."""
    from podgoai.analyze.relations.test_signals import analyze as analyze_signal
    from podgoai.record.virtual_di import is_virtual, parse
    rows = []
    for pair in _job_inputs(job, take, unavailable):
        spec = parse(pair["take"]) if is_virtual(pair["take"]) else None
        if not spec or spec["type"] != "signal":
            rows.append({"take": pair["take"], "result": {"valid": False, "reason": "not_a_test_signal"}})
            continue
        body, aligned = _body(pair, full=True)
        rows.append({"take": pair["take"], "stored_delay_applied": aligned,
                     "result": analyze_signal(spec["kind"], body, RATE, spec["params"])})
    if not rows:
        raise RelationError(f"no loadable capture in job {job['id']}: {unavailable}")
    return {"job_id": job["id"], "inputs": rows, "unavailable_inputs": unavailable}


def _source(pair: dict, job: dict, aligned: bool) -> dict:
    return {"job_id": job["id"], "take": pair["take"], "input_id": pair["capture"]["input_id"],
            "stored_delay_applied": aligned}


def analyze_relation(relation: str, *, take_id: str = "", channel: str = "tone", job_id: str = "",
                     job_b: str = "", take: str = "", repeat_job: str = "", store_path=None) -> dict:
    """Run analyze_single/io/ab on stored audio only.

    single: take_id + channel (di|tone), or job_id (+ take) for a capture's DI-aligned output.
    io: take_id (its DI and tone), or job_id (+ take) for the replay DI and the capture.
    ab: job_id (A) and job_b (B), two measure_output jobs from the same DI inputs and
    external chain; take limits it to one input; repeat_job is a second render of A's
    setting that supplies the A/A noise. Only A and B decide the analysed inputs and
    their alignment. The repeat is used per input only when repeat_check proves the
    same capture key and a different recording; otherwise (or when it lacks that
    input) the A/B analysis still runs and only the significance flags stay None
    with the reason. A verified repeat is added to the repeat-noise record.
    repeat: job_id (A) and repeat_job, A/A only; verified pairs are recorded.
    signal: job_id of a measurement whose inputs are test-signal references;
    each is analysed against its generated stimulus.
    """
    from podgoai.analyze.relations import analyze_ab, analyze_io, analyze_single
    if relation not in RELATIONS:
        raise RelationError(f"relation must be one of {', '.join(RELATIONS)}")
    if take_id and relation != "ab" and not job_id:
        di, tone, rate = _take_channels(take_id)
        if relation == "single":
            if channel not in ("di", "tone"):
                raise RelationError("channel must be di or tone")
            return {"source": {"take_id": take_id, "channel": channel},
                    "result": analyze_single(di if channel == "di" else tone, rate)}
        return {"source": {"take_id": take_id}, "result": analyze_io(di, tone, rate)}
    if not job_id:
        raise RelationError("give take_id, or job_id for stored output captures")
    from podgoai.record.experiments import database
    from podgoai.record.jobs import JobStore
    store = JobStore(store_path or database())
    unavailable = []
    try:
        job = _measured_job(store, job_id)
        if relation == "signal":
            return _signal_rows(job, take, unavailable)
        if relation == "repeat":
            if not repeat_job:
                raise RelationError("repeat needs job_id (A) and repeat_job")
            return _repeat_rows(store, job, repeat_job, take, unavailable)
        if relation != "ab":
            rows = []
            for pair in _job_inputs(job, take, unavailable):
                body, aligned = _body(pair, full=relation == "io")
                result = analyze_single(body, RATE) if relation == "single" else analyze_io(pair["di"], body, RATE)
                rows.append({"source": _source(pair, job, aligned), "result": result})
            if not rows:
                raise RelationError(f"no loadable capture in job {job_id}: {unavailable}")
            return {"inputs": rows, "unavailable_inputs": unavailable}
        if not job_b:
            raise RelationError("ab needs job_id (A) and job_b (B)")
        other = _measured_job(store, job_b)
        if other["id"] == job["id"]:
            raise RelationError("A and B are the same measurement")
        repeat = _measured_job(store, repeat_job) if repeat_job else None
        if job["definition"].get("external_token") != other["definition"].get("external_token"):
            raise RelationError("A and B used different external chains")
        sides = [{p["capture"]["input_id"]: p for p in _job_inputs(j, take, unavailable)} for j in (job, other)]
        shared = set(sides[0]) & set(sides[1])
        if not shared:
            raise RelationError(f"A and B share no loadable DI input; unavailable: {unavailable}")
        repeats = ({} if repeat is None or repeat["id"] in (job["id"], other["id"]) else
                   {p["capture"]["input_id"]: p for p in _job_inputs(repeat, take, unavailable)})
        rows = []
        for key in sorted(shared, key=lambda k: job["definition"]["takes"].index(sides[0][k]["take"])):
            bodies = [_body(side[key], full=True) for side in sides]
            check, repeat_audio = None, None
            if repeat is not None:
                if repeat["id"] in (job["id"], other["id"]) or key in repeats:
                    check = repeat_check(job, other, repeat, sides[0][key]["capture"],
                                         repeats[key]["capture"] if key in repeats else sides[0][key]["capture"])
                else:
                    check = {"valid": False, "reason": "repeat_input_missing"}
                if check["valid"]:
                    repeat_audio = _body(repeats[key], full=True)[0]
            result = analyze_ab(bodies[0][0], bodies[1][0], RATE, di=sides[0][key]["di"], repeat_a=repeat_audio)
            if check and not check["valid"]:
                result["significance"]["reason"] = "repeat_rejected: " + check["reason"]
            row = {"take": sides[0][key]["take"], "input_id": key, "repeat_check": check,
                   "stored_delay_applied": [aligned for _body_, aligned in bodies], "result": result}
            if repeat_audio is not None:
                row["repeat_noise_recorded"] = _record_repeat(job, repeat, sides[0][key], repeats[key],
                                                              result["repeatability"])
            rows.append(row)
        return {"job_a": job["id"], "job_b": other["id"], "repeat_job": repeat["id"] if repeat else None,
                "unshared_inputs": sorted((set(sides[0]) | set(sides[1])) - shared),
                "repeat_missing_inputs": (sorted(shared - set(repeats)) if repeat is not None
                                          and repeat["id"] not in (job["id"], other["id"]) else []),
                "unavailable_inputs": unavailable, "inputs": rows}
    except ListenError as error:
        raise RelationError(str(error)) from None
    finally:
        store.close()

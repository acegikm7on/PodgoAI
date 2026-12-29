"""A/B listening on two stored output measurements, in the dedicated A/B window.

Reads the output audio already stored by finished `measure_output` jobs. It never
records, never opens USB and never changes a preset. The window plays the same
5 s the band graph is computed from, at the level that was measured.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from podgoai.record.output_job import KIND, RATE, load_input

DEFAULT_SECONDS = 5.0
PEAK_LEAD_SECONDS = 1.0  # the peak sits this far into the listening window
READY_STAGES = ("process_started", "window_visible", "audio_ready")

_lock = threading.RLock()
_active = None  # (session_id, process, request)


class ListenError(ValueError):
    """A request that cannot be played; nothing was recorded or opened."""


# ---- session files ---------------------------------------------------------

def folder():
    from podgoai.record.takes import takes_dir
    path = takes_dir() / "output-listening"
    path.mkdir(parents=True, exist_ok=True)
    return path


def session_path(session_id):
    if not re.fullmatch(r"[a-f0-9]{32}", session_id):
        raise ValueError("invalid output listening session id")
    return folder() / (session_id + ".json")


def write_json(path, data):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# ---- choosing the two measurements ------------------------------------------

def slot_of(store, job):
    """The User slot label a measurement was taken on, or None."""
    from podgoai.tone.common import parse_slot, slot_label
    definition = job["definition"]
    if definition.get("source_slot") is not None:
        try:
            return slot_label(parse_slot(definition["source_slot"]))
        except Exception:
            return None
    row = store.receipt("output:" + job["id"] + ":origin")
    if row:
        try:
            return slot_label(int(json.loads(row["payload"])["slot"]))
        except Exception:
            return None
    return None


def completed_captures(job):
    return {t["result"]["take"]: t["result"] for t in job["tasks"]
            if t["kind"] == "output_capture" and t["state"] == "completed" and t["result"]}


def usable(job):
    """(True, None) when the measurement finished cleanly; otherwise the reason."""
    if job["definition"].get("kind") != KIND:
        return False, "not_a_single_output_measurement"
    if job["state"] != "completed":
        return False, "job_state_" + str(job["state"])
    captures = completed_captures(job)
    if set(captures) != set(job["definition"].get("takes", [])) or not captures:
        return False, "capture_missing"
    if not any(t["kind"] == "output_aggregate" and t["state"] == "completed" for t in job["tasks"]):
        return False, "aggregate_missing"
    return True, None


def latest_usable(store, slot, skipped, exclude=()):
    """Newest cleanly finished measurement of `slot`; skipped jobs are listed with why."""
    rows = store.db.execute(
        "SELECT id FROM jobs WHERE definition LIKE ? ORDER BY rowid DESC",
        ('%"kind": "' + KIND + '"%',)).fetchall()
    for row in rows:
        if row["id"] in exclude:
            continue
        job = store.snapshot(row["id"])
        if slot_of(store, job) != slot:
            continue
        good, reason = usable(job)
        if good:
            return job
        skipped.append({"job_id": job["id"], "slot": slot, "reason": reason})
    raise ListenError(f"no cleanly finished output measurement for slot {slot}")


def pick(store, slot, job_id, label, skipped, exclude=()):
    if job_id:
        try:
            job = store.snapshot(job_id)
        except KeyError:
            raise ListenError(f"unknown measurement job for {label}: {job_id}") from None
        good, reason = usable(job)
        if not good:
            raise ListenError(f"measurement job for {label} is not usable: {reason}")
        if slot and slot_of(store, job) != slot:
            raise ListenError(f"job {job_id} was measured on {slot_of(store, job)}, not {slot}")
        return job
    if not slot:
        raise ListenError(f"give slot_{label.lower()} or job_{label.lower()}")
    return latest_usable(store, slot, skipped, exclude)


# ---- stored audio -----------------------------------------------------------

def load_output(capture):
    """The cached output of one capture, verified against its stored hash."""
    from podgoai.record.takes import takes_dir
    path = Path(capture["cache"]).resolve()
    root = (takes_dir() / "output").resolve()
    if root not in path.parents:
        raise ListenError("capture cache is outside the output folder")
    if not path.is_file():
        raise ListenError("stored output audio is missing; nothing was recorded")
    try:
        with np.load(path, allow_pickle=False) as cached:
            output = np.asarray(cached["output"], dtype=np.float32)
            meta = json.loads(str(cached["metadata"]))
    except (OSError, ValueError, KeyError) as exc:
        raise ListenError("stored output audio is unreadable: " + str(exc)) from None
    if hashlib.sha256(output.tobytes()).hexdigest() != meta.get("output_sha256") or not np.isfinite(output).all():
        raise ListenError("stored output audio changed since it was measured")
    return output


def aligned_body(output, samples, alignment):
    """The phrase-length output on the DI time axis, and whether a verified delay was applied."""
    lag = int(alignment["lag_samples"]) if (alignment or {}).get("verified") else 0
    body = output[lag:lag + samples]
    if len(body) < samples:
        raise ListenError("stored output is shorter than its replay input")
    return body, bool((alignment or {}).get("verified"))


def inputs_for(store, job):
    """take -> (capture, DI at the render rate); the DI must be the one measured."""
    from podgoai.record.reamp import resample
    out = {}
    for take, capture in completed_captures(job).items():
        dry, rate, identity = load_input(take)
        if identity != capture.get("input_id"):
            raise ListenError(f"replay input {take} changed since the measurement")
        out[capture["input_id"]] = {"take": take, "capture": capture, "di": resample(dry, rate, RATE)}
    return out


# ---- the listening window and the graph over it ------------------------------

def choose_window(a, b, rate, seconds=DEFAULT_SECONDS, lead=PEAK_LEAD_SECONDS):
    """(start, length) of `seconds` that contains the largest peak of either side."""
    n = min(len(a), len(b))
    if n <= 0:
        raise ListenError("empty measurement")
    length = min(n, round(seconds * rate))
    peak = int(np.argmax(np.maximum(np.abs(a[:n]), np.abs(b[:n]))))
    start = min(max(0, peak - round(lead * rate)), n - length)
    return int(start), int(length)


def level_db(power):
    return 10 * math.log10(power) if power > 0 and math.isfinite(power) else None


def segment_stats(x):
    data = np.asarray(x, dtype=np.float64).reshape(-1)
    peak = float(np.max(np.abs(data), initial=0.0))
    return {"rms_dbfs": level_db(float(np.mean(data * data))) if data.size else None,
            "peak_dbfs": 20 * math.log10(peak) if peak > 0 else None, "samples": int(data.size)}


def band_levels(x, rate):
    """POD Go 10 Band Graphic centers: mean FFT power per band, in dB (not calibrated dBFS)."""
    from podgoai.analyze.perceptual import _graphic_10_db
    data = np.asarray(x, dtype=np.float64).reshape(-1)
    if not data.size:
        raise ListenError("empty listening window")
    window = np.hanning(data.size)
    power = np.abs(np.fft.rfft(data * window)) ** 2 / max(float(np.sum(window ** 2)), 1e-12)
    freqs = np.fft.rfftfreq(data.size, 1.0 / rate)
    return _graphic_10_db(freqs, power)


def difference(a, b):
    if a is None or b is None:
        return None
    return b - a


PLAYBACK_CEILING_DBFS = -1.0


def playback_gains(a, b, ceiling_dbfs=PLAYBACK_CEILING_DBFS):
    """Gains for the 'normalized' playback mode of one segment; measurements are not changed.

    B is matched to A by RMS over the same segment. When that would push either
    peak above the ceiling, both sides get the same extra attenuation, so the
    relative correction stays exact. A silent side has no level and no gain.
    """
    sa, sb = segment_stats(a), segment_stats(b)
    if None in (sa["rms_dbfs"], sb["rms_dbfs"], sa["peak_dbfs"], sb["peak_dbfs"]):
        return {"available": False, "reason": "silent_side", "gain_a_db": None, "gain_b_db": None}
    match = sa["rms_dbfs"] - sb["rms_dbfs"]
    over = max(sa["peak_dbfs"], sb["peak_dbfs"] + match) - ceiling_dbfs
    common = -over if over > 0 else 0.0
    return {"available": True, "method": "segment_rms_b_to_a", "reference": "a",
            "gain_a_db": common, "gain_b_db": match + common, "common_attenuation_db": common,
            "ceiling_dbfs": ceiling_dbfs}


def playback_buffers(a, b, mode, gains=None):
    """New playback arrays for 'raw' or 'normalized'; the inputs are never modified."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if mode == "raw":
        return a.copy(), b.copy(), {"mode": "raw", "gain_a_db": 0.0, "gain_b_db": 0.0}
    if mode != "normalized":
        raise ValueError("mode must be raw or normalized")
    gains = gains or playback_gains(a, b)
    if not gains["available"]:
        raise ListenError("normalized playback needs a level on both sides: " + gains["reason"])
    scale = lambda db: np.float32(10 ** (db / 20))
    return a * scale(gains["gain_a_db"]), b * scale(gains["gain_b_db"]), {"mode": "normalized", **gains}


def input_report(pair, a_body, b_body, start, length, aligned_a, aligned_b):
    window_a, window_b = a_body[start:start + length], b_body[start:start + length]
    stats_a, stats_b = segment_stats(window_a), segment_stats(window_b)
    full_a, full_b = segment_stats(a_body), segment_stats(b_body)
    bands_a, bands_b = band_levels(window_a, RATE), band_levels(window_b, RATE)
    return {"take_id": pair["take"], "input_id": pair["input_id"],
        "window": {"start_sample": start, "samples": length, "start_seconds": start / RATE,
                   "seconds": length / RATE, "contains_peak_of": "a_or_b_max_abs"},
        "a": {**stats_a, "bands_db": bands_a, "full_take": full_a, "delay_applied": aligned_a},
        "b": {**stats_b, "bands_db": bands_b, "full_take": full_b, "delay_applied": aligned_b},
        "b_minus_a": {"window_rms_db": difference(stats_a["rms_dbfs"], stats_b["rms_dbfs"]),
                      "window_peak_db": difference(stats_a["peak_dbfs"], stats_b["peak_dbfs"]),
                      "full_take_rms_db": difference(full_a["rms_dbfs"], full_b["rms_dbfs"]),
                      "bands_db": {k: difference(bands_a[k], bands_b[k]) for k in bands_a}},
        "normalized_playback": playback_gains(window_a, window_b),
        "full_seconds": min(len(a_body), len(b_body)) / RATE,
        "alignment_verified": bool(aligned_a and aligned_b)}


def prepare(store, *, slot_a="", slot_b="", job_a="", job_b="", seconds=DEFAULT_SECONDS):
    """Verify two measurements and write the audio and the numbers the window shows."""
    if not 1.0 <= float(seconds) <= 30.0:
        raise ListenError("seconds must be between 1 and 30")
    skipped = []
    a = pick(store, slot_a, job_a, "A", skipped)
    b = pick(store, slot_b, job_b, "B", skipped, exclude=(a["id"],))
    if a["id"] == b["id"]:
        raise ListenError("A and B are the same measurement")
    if a["definition"].get("external_token") != b["definition"].get("external_token"):
        raise ListenError("A and B were measured with different external chains")
    slots = (slot_of(store, a), slot_of(store, b))
    pairs_a, pairs_b = inputs_for(store, a), inputs_for(store, b)
    if set(pairs_a) != set(pairs_b):
        raise ListenError("A and B were not measured from the same DI inputs: "
                          f"only A={sorted(set(pairs_a) - set(pairs_b))} only B={sorted(set(pairs_b) - set(pairs_a))}")
    order = sorted(pairs_a, key=lambda k: a["definition"]["takes"].index(pairs_a[k]["take"]))
    pairs = [(pairs_a[key], pairs_b[key]) for key in order]
    return write_session(pairs, seconds, {
        "labels": {"a": f"A · {slots[0] or a['id'][:8]}", "b": f"B · {slots[1] or b['id'][:8]}"},
        "slot_a": slots[0], "slot_b": slots[1], "job_a": a["id"], "job_b": b["id"],
        "skipped_jobs": skipped, "external_token": a["definition"].get("external_token"),
        "same_di": True, "interpretation": None})


def write_session(pairs, seconds, meta):
    """Bundle the default window and the full aligned bodies; playback mode never changes them."""
    arrays, reports = {}, []
    for index, (pa, pb) in enumerate(pairs):
        body_a, aligned_a = aligned_body(load_output(pa["capture"]), len(pa["di"]), pa["capture"].get("alignment"))
        body_b, aligned_b = aligned_body(load_output(pb["capture"]), len(pb["di"]), pb["capture"].get("alignment"))
        start, length = choose_window(body_a, body_b, RATE, float(seconds))
        arrays[f"a_{index}"] = np.ascontiguousarray(body_a[start:start + length], dtype=np.float32)
        arrays[f"b_{index}"] = np.ascontiguousarray(body_b[start:start + length], dtype=np.float32)
        n = min(len(body_a), len(body_b))
        arrays[f"a_full_{index}"] = np.ascontiguousarray(body_a[:n], dtype=np.float32)
        arrays[f"b_full_{index}"] = np.ascontiguousarray(body_b[:n], dtype=np.float32)
        report = input_report({"take": pa["take"], "input_id": pa["capture"]["input_id"]}, body_a, body_b,
                              start, length, aligned_a, aligned_b)
        if pb["take"] != pa["take"]:
            report.update(take_id_b=pb["take"], input_id_b=pb["capture"]["input_id"])
        reports.append(report)
    session_id = uuid.uuid4().hex
    manifest = session_path(session_id)
    bundle = manifest.with_suffix(".npz")
    np.savez(bundle, samplerate=RATE, **arrays)
    record = {"session_id": session_id, **meta,
        "bundle": str(bundle), "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
        "samplerate": RATE, "seconds": float(seconds), "playback_level": "as_measured",
        "playback_modes": {"raw": "as measured", "normalized": "segment RMS of B matched to A; "
                           "equal extra attenuation on both sides when peaks need headroom; playback only"},
        "inputs": reports, "graph": "10-band mean FFT power of the playing window; not calibrated dBFS",
        "new_recordings": 0, "preset_changed": False, "preset_adopted": False,
        "output": "POD Go shared USB 1/2"}
    write_json(manifest, record)
    return record


TONE_KIND = "tone_job"
DIFFERENT_DI_NOTE = "Different DI inputs. This comparison cannot isolate the effect of the settings."


def prepare_tone(store, job_id, seconds=DEFAULT_SECONDS):
    """A/B of one tone job's capture_a and capture_b. Same DI is required only for setting_change."""
    from podgoai.record.comparison_spec import job_of
    from podgoai.record.reamp import resample
    if not 1.0 <= float(seconds) <= 30.0:
        raise ListenError("seconds must be between 1 and 30")
    try:
        job = store.snapshot(job_id)
    except KeyError:
        raise ListenError("unknown tone job: " + job_id) from None
    if job["definition"].get("kind") != TONE_KIND:
        raise ListenError("not a tone job")
    listen_task = next((t for t in job["tasks"] if t["kind"] == "listen"), None)
    if not listen_task or listen_task["state"] != "completed" or not (listen_task["result"] or {}).get("ab_ready"):
        raise ListenError("A/B is not ready: " + str(((listen_task or {}).get("result") or {}).get("reason")))
    sides = {side: [t["result"] for t in job["tasks"] if t["kind"] == "capture_" + side and t["state"] == "completed"]
             for side in ("a", "b")}
    purpose = job_of(job["definition"])["purpose"]
    if len(sides["a"]) != len(sides["b"]):
        raise ListenError("A and B have different numbers of captures")
    pairs = []
    for ca, cb in zip(sides["a"], sides["b"]):
        if purpose == "setting_change" and ca["input_id"] != cb["input_id"]:
            raise ListenError("setting_change compares one DI on both sides")
        pair = []
        for capture in (ca, cb):
            dry, rate, identity = load_input(capture["take"])
            if identity != capture["input_id"]:
                raise ListenError(f"replay input {capture['take']} changed since the measurement")
            pair.append({"take": capture["take"], "capture": capture, "di": resample(dry, rate, RATE)})
        pairs.append(tuple(pair))
    same = all(a["capture"]["input_id"] == b["capture"]["input_id"] for a, b in pairs)
    return write_session(pairs, seconds, {
        "labels": {"a": "A · " + job_id[:8], "b": "B · " + job_id[:8]},
        "slot_a": None, "slot_b": None, "job_a": job_id, "job_b": job_id, "tone_job": job_id,
        "purpose": purpose, "skipped_jobs": [], "external_token": job["definition"].get("external_token"),
        "same_di": same, "interpretation": None if purpose == "setting_change" else (
            DIFFERENT_DI_NOTE if purpose == "guitar_operation" or not same else "preset output comparison")})


# ---- launching and readiness --------------------------------------------------

def ready_path(session_id):
    return session_path(session_id).with_suffix(".ready.json")


def read_ready(session_id):
    path = ready_path(session_id)
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def stages(session_id, process=None):
    """Process start, window display and audio readiness are separate facts."""
    ready = read_ready(session_id)
    alive = process is not None and process.poll() is None
    stage = {name: bool(ready.get(name)) for name in READY_STAGES}
    stage["process_started"] = stage["process_started"] or alive
    state = ("ready" if stage["window_visible"] and stage["audio_ready"]
             else "process_exited" if process is not None and not alive and not stage["window_visible"]
             else "audio_not_ready" if stage["window_visible"] and ready.get("audio_error")
             else "window_not_visible" if stage["process_started"] else "process_not_started")
    return {"state": state, "stages": stage, "stream_opened": bool(ready.get("stream_opened")),
            "output_device": ready.get("output_device"), "audio_error": ready.get("audio_error")}


def wait_ready(session_id, process, timeout):
    deadline = time.monotonic() + timeout
    while True:
        found = stages(session_id, process)
        if found["state"] in ("ready", "process_exited", "audio_not_ready") or time.monotonic() >= deadline:
            return found
        time.sleep(0.1)


def launch(session_id):
    from podgoai.win_process import hidden_kwargs
    manifest = session_path(session_id)
    ready_path(session_id).unlink(missing_ok=True)
    with manifest.with_suffix(".stderr.log").open("w", encoding="utf-8") as log:
        return subprocess.Popen([sys.executable, "-m", "podgoai.record.output_ab", str(manifest)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                                **hidden_kwargs())


def listen(*, slot_a="", slot_b="", job_a="", job_b="", seconds=DEFAULT_SECONDS,
           launch_window=True, ready_timeout=10.0, store_path=None, tone_job=""):
    global _active
    request = (slot_a, slot_b, job_a, job_b, float(seconds), tone_job)
    with _lock:
        if launch_window and _active and _active[1].poll() is None:
            same = _active[2] == request
            return {"ok": same, "state": "window_open" if same else "listening_active",
                    "session_id": _active[0], "reused_session": same, "new_recordings": 0,
                    **stages(_active[0], _active[1]),
                    "instruction": "use the open window" if same else "finish the open A/B window first"}
        from podgoai.record.experiments import database
        from podgoai.record.jobs import JobStore
        store = JobStore(store_path or database())
        try:
            record = (prepare_tone(store, tone_job, seconds) if tone_job else
                      prepare(store, slot_a=slot_a, slot_b=slot_b, job_a=job_a, job_b=job_b, seconds=seconds))
        except (ListenError, KeyError, OSError, RuntimeError) as error:
            return {"ok": False, "error": str(error), "new_recordings": 0, "audio_opened": False}
        finally:
            store.close()
        summary = {k: record[k] for k in ("session_id", "labels", "slot_a", "slot_b", "job_a", "job_b",
                   "skipped_jobs", "seconds", "playback_level", "playback_modes", "same_di", "interpretation",
                   "graph", "new_recordings", "preset_changed", "output", "inputs")}
        if not launch_window:
            return {"ok": True, "state": "prepared", **summary,
                    "manifest": str(session_path(record["session_id"]))}
        process = launch(record["session_id"])
        _active = (record["session_id"], process, request)
        shown = wait_ready(record["session_id"], process, ready_timeout)
        return {"ok": shown["state"] == "ready", **shown, **summary,
                "manifest": str(session_path(record["session_id"])),
                "result_tool": "podgo_listen_outputs_result",
                "note": "playing side is not a tone rating or save approval"}


def result(session_id):
    path = session_path(session_id)
    record = json.loads(path.read_text(encoding="utf-8"))
    choice_path = path.with_suffix(".choice.json")
    error_path = path.with_suffix(".error.json")
    choice = json.loads(choice_path.read_text(encoding="utf-8")) if choice_path.is_file() else None
    error = json.loads(error_path.read_text(encoding="utf-8")) if error_path.is_file() else None
    process = _active[1] if _active and _active[0] == session_id else None
    found = stages(session_id, process)
    state = "finished" if choice else "awaiting_user"
    if not choice and found["state"] == "process_exited":
        log = path.with_suffix(".stderr.log")
        state = "window_failed"
        error = error or {"exit_code": process.returncode if process else None,
                          "detail": log.read_text(encoding="utf-8")[-2000:] if log.is_file() else ""}
    preference = (choice or {}).get("preference")
    return {"ok": True, "session_id": session_id, "state": state, **found,
            "preference": preference,
            "preferred": {"a": record["job_a"], "b": record["job_b"]}.get(preference),
            "choice": choice, "playback_error": error, "labels": record["labels"],
            "preset_adopted": False}

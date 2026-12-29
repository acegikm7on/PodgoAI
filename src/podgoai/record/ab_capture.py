"""Replay input DI and capture two chain outputs for A/B comparison.

For pedal tuning, A is target-off output and B is target-on output.
The input DI supplies the same performance and analysis timing to both.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from podgoai.analyze import compare_same_di, MEASUREMENT_VERSION
from podgoai.record.reamp import ReampSession, _note_time, di_from_take, reamp_di, resample
from podgoai.record.takes import find_take, last_take, read_wav, takes_dir, write_wav

# Match the user-verified Windows/Line 6 format. Endpoint defaults can remain
# 44.1 kHz even while the driver is configured for 48 kHz.
REAMP_SAMPLE_RATE = 48000
from podgoai.record.performance import timed, span, count



@timed("input.load")
def load_di(take_id: str | None) -> tuple[dict, np.ndarray, int]:
    from podgoai.record import virtual_di
    if virtual_di.is_virtual(take_id):
        return virtual_di.resolve(take_id)
    if take_id:
        take = find_take(take_id)
    else:
        take, _previous = last_take()
        if take is None:
            raise FileNotFoundError("no takes yet")
    samples, samplerate = read_wav(Path(take["path"]))
    return take, di_from_take(take, samples), samplerate


def write_pair(
    tone_a: np.ndarray,
    tone_b: np.ndarray,
    samplerate: int,
    meta: dict,
) -> Path:
    folder = takes_dir() / "ab"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}.wav"
    left = np.asarray(tone_a, dtype=np.float32).reshape(-1)
    right = np.asarray(tone_b, dtype=np.float32).reshape(-1)
    length = max(left.size, right.size)
    if left.size < length:
        left = np.pad(left, (0, length - left.size))
    if right.size < length:
        right = np.pad(right, (0, length - right.size))
    write_wav(path, np.column_stack([left[:length], right[:length]]), samplerate)
    path.with_suffix(".json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    return path


def output_peak_excerpt(job: dict) -> tuple[np.ndarray, int, dict]:
    """Select five seconds around the loudest sample of a completed output job."""
    if job["definition"].get("kind") != "measure_output" or job["state"] != "completed":
        raise ValueError("peak listening requires a completed output measurement")
    captures = [task["result"] for task in job["tasks"]
                if task["kind"] == "output_capture" and task["state"] == "completed"]
    if len(captures) != len(job["definition"]["takes"]) or not captures:
        raise ValueError("output measurement capture set is incomplete")
    capture = max(captures, key=lambda item: item["levels"]["final_output"]["peak_dbfs"])
    if not capture["state"]["readback_verified"]:
        raise ValueError("output capture was not verified")
    with np.load(capture["cache"], allow_pickle=False) as cached:
        output = cached["output"]
        meta = json.loads(str(cached["metadata"]))
    if hashlib.sha256(output.tobytes()).hexdigest() != meta["output_sha256"]:
        raise ValueError("output capture checksum mismatch")
    levels = capture["levels"]
    rate = int(levels["samplerate"])
    audio = output[:levels["di_input"]["samples"]]
    count = 5 * rate
    if rate <= 0 or len(audio) < count or not np.isfinite(audio).all():
        raise ValueError("output capture has less than five valid seconds")
    peak = int(np.argmax(np.abs(audio)))
    start = min(max(0, peak - count // 2), len(audio) - count)
    return audio[start:start + count], rate, {
        "job_id": job["id"], "preset": job["definition"].get("source_slot"),
        "take": capture["take"], "start_s": start / rate, "peak_s": peak / rate,
        "peak_offset_s": (peak - start) / rate,
    }


def reamp_preset(status: dict) -> dict:
    """The chain about to render. This is not the preset from the original take."""
    return {
        "setlist": status.get("setlist"),
        "slot": status.get("slot"),
        "slot_label": status.get("slot_label"),
        "name": status.get("name"),
        "snapshot": status.get("snapshot"),
        "input": status.get("input"),
        "output": status.get("output"),
        "chain": status.get("chain"),
    }


def compact_preset(preset: dict) -> dict:
    """Chain listing for a tool result. Bypassed blocks omit their knobs."""
    chain = []
    for block in preset.get("chain") or []:
        if block.get("empty"):
            chain.append({"slot": block.get("slot"), "empty": True})
            continue
        item = {
            "slot": block.get("slot"),
            "model": block.get("model"),
            "model_id": block.get("model_id"),
            "enabled": block.get("enabled"),
        }
        if block.get("enabled"):
            item["params"] = block.get("params")
        chain.append(item)
    return {
        "setlist": preset.get("setlist"),
        "slot": preset.get("slot"),
        "slot_label": preset.get("slot_label"),
        "name": preset.get("name"),
        "snapshot": preset.get("snapshot"),
        "input": preset.get("input"),
        "chain": chain,
    }


def listen_trial(
    *,
    take_id: str,
    target: str,
    snapshot_a: int,
    snapshot_b: int,
    preset_a: dict,
    preset_b: dict,
    tone_a: np.ndarray,
    tone_b: np.ndarray,
    di: np.ndarray,
    samplerate: int,
    preference: str | None,
) -> dict:
    """One comparison. preference is the user's choice, not a distance score."""
    compared = compare_same_di(tone_a, tone_b, di, samplerate)
    measured_a = compared["tone_a"]
    measured_b = compared["tone_b"]
    liked = None
    if preference == "a":
        liked = int(snapshot_a)
    elif preference == "b":
        liked = int(snapshot_b)
    stated = target.strip()
    return {
        "take": take_id,
        "target": stated or None,
        "snapshot_a": int(snapshot_a),
        "snapshot_b": int(snapshot_b),
        "preset_a": preset_a,
        "preset_b": preset_b,
        "tone_a": measured_a,
        "tone_b": measured_b,
        "delta": {"tone_b_minus_tone_a": compared["tone_b_minus_a"]},
        "preference": preference if preference in ("a", "b") else None,
        "liked_snapshot": liked,
        "settings_captured": "reamp",
    }


def write_trial(path: Path, record: dict) -> Path:
    dest = path.with_name(path.stem + ".trial.json")
    dest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return dest


def launch_window(path: Path) -> subprocess.Popen:
    executable = Path(sys.executable)
    windowed = executable.with_name("pythonw.exe")
    if windowed.exists():
        executable = windowed
    from podgoai.win_process import hidden_kwargs
    return subprocess.Popen(
        [str(executable), "-m", "podgoai.record.ab", str(path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **hidden_kwargs(),
    )


def wait_for_choice(path: Path, process: subprocess.Popen) -> str | None:
    """Block until the window writes a choice. None means neither tone was kept."""
    choice = path.with_name(path.stem + ".choice.json")
    while process.poll() is None:
        time.sleep(0.05)
    if not choice.exists():
        return None
    data = json.loads(choice.read_text(encoding="utf-8"))
    preference = data.get("preference")
    if preference not in ("a", "b"):
        return None
    return preference


def _check_snapshots(snapshot_a: int, snapshot_b: int) -> None:
    if snapshot_a == snapshot_b:
        raise ValueError("choose two different snapshots")
    for index in (snapshot_a, snapshot_b):
        if not 0 <= int(index) <= 3:
            raise ValueError("snapshot index must be 0-3")


def _reamp_route():
    from podgoai.record.devices import (
        find_podgo_input,
        find_podgo_output,
        list_input_devices,
        list_output_devices,
    )

    incoming = find_podgo_input(list_input_devices())
    outgoing = find_podgo_output(list_output_devices())
    if incoming is None or outgoing is None:
        raise RuntimeError("POD Go 4-channel WDM-KS I/O not found. Please close the recorder window if it is holding the device.")
    return incoming, outgoing


def _render(pedal, dry: np.ndarray, rate: int, incoming: dict, outgoing: dict, snapshot: int):
    pedal.set_snapshot(int(snapshot))
    preset = reamp_preset(pedal.status())
    tone = reamp_di(dry, rate, int(incoming["index"]), int(outgoing["index"]))
    return tone, preset


def _blank_timings() -> dict:
    return {
        "route_s": None,
        "input_switch_s": None,
        "stream_open_s": None,
        "stream_close_s": None,
        "parameter_apply_s": None,
        "render_a_s": None,
        "render_b_s": None,
        "analyze_s": None,
    }


@timed("audio.route_and_recovery")
def _with_reamp(pedal, di: np.ndarray, take_rate: int, body, timings: dict | None = None):
    clock = timings if timings is not None else {}
    started = time.perf_counter()
    incoming, outgoing = _reamp_route()
    _note_time(clock, "route_s", time.perf_counter() - started)
    rate = REAMP_SAMPLE_RATE
    dry = resample(di, take_rate, rate)
    original = pedal.read_input_source()
    source = original.get("source") or "Guitar"
    current = int(pedal.status()["snapshot"])
    clock['devices']={'input':incoming,'output':outgoing}
    operation_error=None
    try:
        switched = time.perf_counter()
        with span("device.route_switch_settle"):
            pedal.set_input_source("USB 3/4")
            time.sleep(0.3)
        _note_time(clock,"input_switch_s",time.perf_counter()-switched)
        return body(dry,rate,incoming,outgoing)
    except Exception as exc:
        operation_error=exc
        raise
    finally:
        with span('device.route_restore_verify'):
            recovery={'attempted':True,'verified':False,'expected_input':source,
                      'expected_snapshot':current,'errors':[]}
            try:
                try: pedal.set_snapshot(current)
                finally: pedal.set_input_source(source)
                state=pedal.status(); observed_source=pedal.read_input_source().get('source')
                recovery['observed']={'snapshot':state.get('snapshot'),'input':observed_source}
                recovery['verified']=state.get('snapshot')==current and observed_source==source
                if not recovery['verified']: raise RuntimeError('route recovery readback mismatch')
            except Exception as restore_error:
                recovery['errors'].append(str(restore_error))
                error=RuntimeError('route recovery required: '+str(restore_error))
                error.details={'state':'recovery_required','recovery':recovery}
                raise error from operation_error
            if operation_error is not None:
                operation_error.details={'state':'failed','recovery':recovery}


class ReampBundle:
    """Input, snapshot, and one stream kept open for an optimization loop."""

    def __init__(self, pedal, session: ReampSession | None, source: str, snapshot: int, timings: dict):
        self.pedal = pedal
        self.session = session
        self.source = source
        self.snapshot = snapshot
        self.timings = timings
        self.incoming = None
        self.outgoing = None
        self.rate = 0


def open_reamp_session(pedal) -> ReampBundle:
    """Switch to USB reamp once and open one stream. A single measure does not call this."""
    timings = _blank_timings()
    started = time.perf_counter()
    incoming, outgoing = _reamp_route()
    _note_time(timings, "route_s", time.perf_counter() - started)
    rate = REAMP_SAMPLE_RATE
    original = pedal.read_input_source()
    source = original.get("source") or "Guitar"
    current = int(pedal.status()["snapshot"])
    switched = time.perf_counter()
    pedal.set_input_source("USB 3/4")
    time.sleep(0.3)
    _note_time(timings, "input_switch_s", time.perf_counter() - switched)
    session = ReampSession(int(incoming["index"]), int(outgoing["index"]), rate)
    try:
        session.open()
    except Exception:
        try:
            pedal.set_snapshot(current)
        finally:
            pedal.set_input_source(source)
        raise
    timings["stream_open_s"] = session.timings.get("stream_open_s")
    bundle = ReampBundle(pedal, session, source, current, timings)
    bundle.incoming = incoming
    bundle.outgoing = outgoing
    bundle.rate = rate
    return bundle


def open_isolated_reamp_session(pedal) -> ReampBundle:
    """Use the proven single-render stream path, preserving cache reuse.

    WDM-KS may open a persistent stream successfully but return silent renders.
    Leaving session unset makes measure_pair open/close a stream for each
    uncached side instead. No audio device is opened by this function.
    """
    source = pedal.read_input_source().get("source") or "Guitar"
    snapshot = int(pedal.status()["snapshot"])
    bundle = ReampBundle(pedal, None, source, snapshot, _blank_timings())
    bundle.rate = REAMP_SAMPLE_RATE
    return bundle


def close_reamp_session(bundle: ReampBundle) -> None:
    """Close the stream, then put the input and snapshot back."""
    try:
        if bundle.session is not None:
            bundle.session.close()
            bundle.timings["stream_close_s"] = bundle.session.timings.get("stream_close_s")
    finally:
        try:
            bundle.pedal.set_snapshot(bundle.snapshot)
        finally:
            bundle.pedal.set_input_source(bundle.source)


def audible_digest(preset: dict, external_token: str = "") -> str:
    """Hash the path that reaches the output.

    A bypassed block is out of that path, so its knobs do not change the key.
    Two measurements of the same take reuse a stored render when this matches.
    """
    blocks = []
    for block in preset.get("chain") or []:
        if not isinstance(block, dict) or block.get("empty"):
            continue
        if block.get("enabled") is False:
            continue
        blocks.append(
            {
                "slot": block.get("slot"),
                "model": block.get("model"),
                "model_id": block.get("model_id"),
                "params": block.get("params"),
            }
        )
    payload = {
        "input": preset.get("input"),
        "output": preset.get("output"),
        "chain": blocks,
    }
    token = str(external_token or "")
    if token:
        payload["external"] = token
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _cache_file(take_id: str, snapshot: int, digest: str) -> Path:
    folder = takes_dir() / "ab" / "cache"
    folder.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in take_id)
    return folder / f"{safe}-snap{int(snapshot)}-{digest}.wav"


@timed("cache.render_read")
def _load_cached_tone(path: Path, samplerate: int, input_identity=None) -> np.ndarray | None:
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get('invalidated'): return None
    if int(meta.get("samplerate") or 0) != int(samplerate):
        return None
    if input_identity is not None and meta.get('input_identity')!=input_identity:
        return None
    audio, _rate = read_wav(path)
    if int(_rate)!=int(samplerate) or not np.all(np.isfinite(audio)):
        return None
    return np.asarray(audio[:, 0], dtype=np.float32)


@timed("cache.render_write")
def _store_cached_tone(path: Path, tone: np.ndarray, samplerate: int, preset: dict, input_identity=None) -> None:
    column = np.asarray(tone, dtype=np.float32).reshape(-1, 1)
    write_wav(path, column, samplerate)
    path.with_suffix(".json").write_text(
        json.dumps({"samplerate": samplerate, "preset": preset, "input_identity": input_identity}, default=str),
        encoding="utf-8",
    )


def _tone_delta(compared: dict) -> dict:
    from podgoai.record.jacobian_history import analysis_signature
    delta = compared["tone_b_minus_a"]
    return {
        "measurement_version": MEASUREMENT_VERSION,
        "analysis_signature": analysis_signature(),
        "measurement_valid": delta.get("measurement_valid", True),
        "perceptual": delta.get("perceptual"),
        "band_delta_db": delta.get("band_delta_db"),
        "band_delta_level_matched_db": delta.get("band_delta_level_matched_db"),
        "spectral_basis": delta.get("spectral_basis"),
        "graphic_eq_10_centers_hz": delta.get("graphic_eq_10_centers_hz"),
        "graphic_eq_10_delta_db": delta.get("graphic_eq_10_delta_db"),
        "graphic_eq_10_level_matched_db": delta.get("graphic_eq_10_level_matched_db"),
        "shape_distance_unit": delta.get("shape_distance_unit"),
        "shape_distance_unweighted": delta.get("shape_distance_unweighted"),
        "frequency_weighting": delta.get("frequency_weighting"),
        "k_weighted_spectral_delta_db": delta.get("k_weighted_spectral_delta_db"),
        "attack_sustain_db": delta.get("attack_sustain_db"),
        "attack_sustain": compared.get("attack_sustain"),
        "sustain_transfer": delta.get("sustain_transfer"),
        "alignment": compared.get("alignment"),
        "rms_db": delta["rms_db"],
        "active_rms_db": delta["active_rms_db"],
        "a_mode_level": delta.get("a_mode_level"),
        "event_level": delta.get("event_level"),
        "attack_db": delta.get("attack_db"),
        "common_sustain_db": delta.get("common_sustain_db"),
        "attack_common_sustain_db": delta.get("attack_common_sustain_db"),
        "sustain_duration_delta_ms": delta.get("sustain_duration_delta_ms"),
        "default_level_metric": delta.get("default_level_metric"),
        "crest_db": delta["crest_db"],
        "centroid_hz": delta["centroid_hz"],
        "tilt_db_per_oct": delta["tilt_db_per_oct"],
        "bands": delta["bands"],
        "shape_delta": delta.get("shape_delta"),
        "shape_distance": delta["shape_distance"],
        "clip_samples_b": compared["tone_b"]["clip_samples"],
    }


def capture_pair(pedal, di: np.ndarray, take_rate: int, snapshot_a: int, snapshot_b: int):
    """Play one DI through two snapshots. Restore the input and snapshot afterward."""
    _check_snapshots(snapshot_a, snapshot_b)

    def body(dry, rate, incoming, outgoing):
        tone_a, preset_a = _render(pedal, dry, rate, incoming, outgoing, snapshot_a)
        tone_b, preset_b = _render(pedal, dry, rate, incoming, outgoing, snapshot_b)
        return tone_a, tone_b, rate, preset_a, preset_b

    return _with_reamp(pedal, di, take_rate, body)


def _snapshot_preset(pedal, snapshot: int) -> dict:
    pedal.set_snapshot(int(snapshot))
    return reamp_preset(pedal.status())


def _measured(
    take_id,
    snapshot_a,
    snapshot_b,
    delta,
    note,
    reused_a,
    reused_b,
    preset_a,
    preset_b,
    level,
    reused_trial,
    timings,
) -> dict:
    return {
        "ok": True,
        "source": {"same_di": True, "clip_id": take_id},
        "tone_b_minus_a": delta,
        "note": note,
        "snapshots": {"a": int(snapshot_a), "b": int(snapshot_b)},
        "reused_a": reused_a,
        "reused_b": reused_b,
        "reused_trial": reused_trial,
        "preset_a": preset_a,
        "preset_b": preset_b,
        "suggested_level": level.get("suggested_level"),
        "suggested_level_measured": level.get("suggested_level_measured"),
        "level_target_active_rms_db": level.get("target_active_rms_db"),
        "level_target_db": level.get("target_db"),
        "level_metric": level.get("level_metric"),
        "level_points": level.get("points"),
        "timings": timings,
    }


@timed("device.snapshot_apply")
def snapshot_readback(pedal, snapshot: int) -> dict:
    """Use the full verified status returned by the snapshot command."""
    state = pedal.set_snapshot(int(snapshot))
    if not isinstance(state, dict) or state.get("chain") is None:
        state = pedal.status()
    if state.get("snapshot") != int(snapshot):
        raise RuntimeError(f"snapshot readback differs from requested {snapshot}")
    return state


def _apply_snapshot(pedal, snapshot: int, timings: dict) -> dict:
    started = time.perf_counter()
    preset = reamp_preset(snapshot_readback(pedal, snapshot))
    _note_time(timings, "parameter_apply_s", time.perf_counter() - started)
    return preset


def _cached_render(
    pedal,
    dry,
    rate,
    incoming,
    outgoing,
    take_id,
    snapshot,
    refresh,
    timings,
    render_key,
    external_token="",
    session: ReampSession | None = None,
    verified_preset: dict | None = None,
):
    preset = verified_preset if verified_preset is not None else _apply_snapshot(pedal, snapshot, timings)
    digest = audible_digest(preset, external_token)
    cached = _cache_file(take_id, snapshot, digest)
    ident = json.loads(external_token) if external_token.startswith("{") else None
    tone = None if refresh else _load_cached_tone(cached, rate, ident)
    if tone is None and not refresh:
        for alt_snap in range(4):
            if alt_snap == int(snapshot):
                continue
            alt_tone = _load_cached_tone(_cache_file(take_id, alt_snap, digest), rate, ident)
            if alt_tone is not None:
                tone = alt_tone
                break
    if tone is None and not refresh and cached is not None:
        from podgoai.record.measurement_cache import load_render
        tone,legacy_source=load_render(cached,rate,json.loads(external_token) if external_token.startswith("{") else None,
                                       preset,take_id,snapshot)
        if legacy_source:
            # Promote validated immutable WAV content; never import the old comparison.
            _store_cached_tone(cached,tone,rate,preset,json.loads(external_token))
            count('legacy_grid_render_reuse')
            timings.setdefault('legacy_render_sources',{})[render_key]=legacy_source
    reused = tone is not None
    count("render_cache_hits" if reused else "render_cache_misses")
    if reused:
        timings[render_key] = "reused"
        return tone, preset, True
    from podgoai.record.render_budget import CURRENT
    budget=CURRENT.get()
    if budget is not None:
        budget.reserve('b' if render_key=='render_b_s' else 'a')
    count("render_attempts")
    if verified_preset is not None:
        pedal.set_snapshot(int(snapshot))
    started = time.perf_counter()
    try:
        if session is None:
            tone = reamp_di(
                dry,
                rate,
                int(incoming["index"]),
                int(outgoing["index"]),
                timings,
            )
        else:
            tone = session.play(dry)
            timings["stream_open_s"] = "reused"
            timings["stream_close_s"] = "reused"
        _note_time(timings, render_key, time.perf_counter() - started)
        audio=np.asarray(tone)
        if not np.all(np.isfinite(audio)) or audio.size < np.asarray(dry).size:
            raise RuntimeError('invalid or truncated reamp output')
        if np.max(np.abs(audio),initial=0) <= 1e-9:
            raise RuntimeError('silent reamp output')
    except Exception as render_error:
        count("render_failures")
        entry={'time':datetime.now().isoformat(),'take_id':take_id,'snapshot':snapshot,'samplerate':rate,
               'input_identity':external_token,'error':str(render_error),'timings':timings,
               'expected_di_frames':int(np.asarray(dry).size),
               'captured_frames':int(np.asarray(tone).size) if 'tone' in locals() and tone is not None else None}
        folder=takes_dir()/'ab'
        folder.mkdir(parents=True,exist_ok=True)
        try:
            with (folder/'render-errors.jsonl').open('a',encoding='utf-8') as log_file:
                log_file.write(json.dumps(entry,default=str)+'\n')
        except OSError:
            import logging
            logging.getLogger(__name__).exception('could not persist render error')
        raise
    _store_cached_tone(cached, tone, rate, preset, json.loads(external_token) if external_token.startswith("{") else None)
    return tone, preset, False


def measure_pair(
    pedal,
    di: np.ndarray,
    take_rate: int,
    take_id: str,
    snapshot_a: int,
    snapshot_b: int,
    reuse_a: bool = False,
    refresh: bool = False,
    external_token: str = "",
    session: ReampSession | None = None,
    rate: int | None = None,
    verified_sides: tuple[dict, dict] | None = None,
    analysis_pool=None,
    render_route=None,
) -> dict:
    """Reamp one DI through two snapshots and return the measurement. No window.

    Both snapshots are read from takes/ab/cache when the take and the audible
    chain match. reuse_a is accepted so older callers still parse; it does not
    turn the cache off. refresh records both sides again. external_token is
    mixed into the cache key because an external amp such as TONEX is not
    readable from the pedal. session is an already open reamp stream; without
    it this call opens and closes its own stream.
    """
    _check_snapshots(snapshot_a, snapshot_b)
    del reuse_a
    identity = input_identity(di,take_rate,take_id,external_token)
    external_token = json.dumps(identity,sort_keys=True)
    timings = _blank_timings()

    def body(dry, play_rate, incoming, outgoing):
        from podgoai.record.trials import find_trial, record_trial, suggest_level

        if verified_sides is None:
            preset_a = _apply_snapshot(pedal, snapshot_a, timings)
            preset_b = _apply_snapshot(pedal, snapshot_b, timings)
        else:
            preset_a, preset_b = verified_sides
        stored = None if refresh else find_trial(
            take_id, preset_a, preset_b, external_token
        )
        stored_delta = (stored or {}).get("tone_b_minus_a") or {}
        if stored is not None and stored_delta.get("shape_delta") and stored_delta.get("measurement_version") == MEASUREMENT_VERSION and _analysis_is_current(stored_delta):
            count("trial_cache_hits")
            timings["render_a_s"] = "reused"
            timings["render_b_s"] = "reused"
            timings["analyze_s"] = "reused"
            timings["stream_open_s"] = "reused"
            timings["stream_close_s"] = "reused"
            return _measured(
                take_id,
                snapshot_a,
                snapshot_b,
                stored.get("tone_b_minus_a") or {},
                stored.get("note"),
                True,
                True,
                preset_a,
                preset_b,
                suggest_level(take_id, preset_b),
                reused_trial=True,
                timings=timings,
            )
        from podgoai.record.comparison_spec import check_measurement_drift, state_fingerprint

        pre_fp = state_fingerprint(preset_a, preset_b, external_token)
        tone_a, preset_a, reused_a = _cached_render(
            pedal, dry, play_rate, incoming, outgoing, take_id, snapshot_a, refresh,
            timings, "render_a_s", external_token, session,
            preset_a,
        )
        tone_b, preset_b, reused_b = _cached_render(
            pedal, dry, play_rate, incoming, outgoing, take_id, snapshot_b, refresh,
            timings, "render_b_s", external_token, session,
            preset_b,
        )
        # A batch holds the single owner lock and performs fresh boundary checks.
        # Direct calls own their boundary: do not hash the same old dictionaries.
        state_validation={'checked':False,'mode':'cached_audio' if reused_a and reused_b else 'exclusive_batch_owner',
                          'instruction':'Do not operate POD Go buttons, knobs, or pedals during measurement.',
                          'external_knobs_verified':False}
        drift={'drift_detected':False,'details':[]}
        if not (reused_a and reused_b) and verified_sides is None:
            from podgoai.record.optimize import read_sides
            fresh_a,fresh_b=read_sides(pedal,snapshot_a,snapshot_b)
            post_fp=state_fingerprint(reamp_preset(fresh_a),reamp_preset(fresh_b),external_token)
            drift=check_measurement_drift(pre_fp,post_fp)
            state_validation.update(checked=True,mode='fresh_boundary_readback')
        if drift['drift_detected']:
            # Preserve invalid audio as evidence but exclude it from future cache hits.
            for snap,preset,reused in ((snapshot_a,preset_a,reused_a),(snapshot_b,preset_b,reused_b)):
                if not reused:
                    meta=_cache_file(take_id,snap,audible_digest(preset,external_token)).with_suffix('.json')
                    if meta.exists():
                        data=json.loads(meta.read_text(encoding='utf-8'))
                        data['invalidated']='state_drift';meta.write_text(json.dumps(data),encoding='utf-8')
        def compare():
            started = time.perf_counter()
            with span('analysis.compare', take_id=take_id):
                compared = compare_same_di(tone_a, tone_b, dry, play_rate)
            _note_time(timings, 'analyze_s', time.perf_counter()-started)
            return compared

        def finish(compared):
            delta = _tone_delta(compared)
            delta['state_validation']=state_validation
            if drift.get("drift_detected"):
                delta["measurement_valid"] = False
                delta["drift_detected"] = True
                delta["drift_details"] = drift["details"]
                delta["invalidated_reason"] = "state_or_external_drift_during_measurement"
            else:
                record_trial(
                    take_id,
                    snapshot_a,
                    snapshot_b,
                    preset_a,
                    preset_b,
                    delta,
                    compared["note"],
                    external_token,
                )
            return _measured(
                take_id,
                snapshot_a,
                snapshot_b,
                delta,
                compared["note"],
                reused_a,
                reused_b,
                preset_a,
                preset_b,
                suggest_level(take_id, preset_b),
                reused_trial=False,
                timings=timings,
            )

        if analysis_pool is not None:
            return analysis_pool.submit(compare, finish)
        return finish(compare())

    # Internal optimization-only context: caller owns the pedal lock and checks
    # chain drift before and after the batch. Never exposed as an MCP argument.
    if verified_sides is not None and not refresh:
        from podgoai.record.trials import find_trial
        stored = find_trial(take_id, *verified_sides, external_token)
        if ((stored or {}).get("tone_b_minus_a") or {}).get("shape_delta") and ((stored or {}).get("tone_b_minus_a") or {}).get("measurement_version") == MEASUREMENT_VERSION and _analysis_is_current((stored or {}).get("tone_b_minus_a") or {}):
            timings["route_s"] = "reused"
            timings["input_switch_s"] = "reused"
            return body(None, REAMP_SAMPLE_RATE, None, None)
        # Old analyses can be rebuilt from WAVs without switching the route or
        # opening an audio stream. The caller still owns the verified batch.
        from podgoai.record.measurement_cache import load_render
        cached = [load_render(_cache_file(take_id, snapshot, audible_digest(preset, external_token)),
                              REAMP_SAMPLE_RATE, identity, preset, take_id, snapshot)[0]
                  for snapshot, preset in zip((snapshot_a, snapshot_b), verified_sides)]
        if all(tone is not None for tone in cached):
            timings["route_s"] = "reused"
            timings["input_switch_s"] = "reused"
            return body(resample(di, take_rate, REAMP_SAMPLE_RATE), REAMP_SAMPLE_RATE, None, None)

    if render_route is not None:
        incoming, outgoing = render_route
        timings['route_s'] = 'reused'
        timings['input_switch_s'] = 'reused'
        return body(resample(di, take_rate, REAMP_SAMPLE_RATE), REAMP_SAMPLE_RATE, incoming, outgoing)
    if session is None:
        return _with_reamp(pedal, di, take_rate, body, timings)
    dry = resample(di, take_rate, int(rate or session.samplerate))
    timings["route_s"] = "reused"
    timings["input_switch_s"] = "reused"
    timings["stream_open_s"] = "reused"
    timings["stream_close_s"] = "reused"
    return body(dry, int(rate or session.samplerate), None, None)


def input_identity(di,take_rate,take_id,external_token):
    return {"version": 3, "external": external_token, "condition_id": take_id,
                "input_sha256": hashlib.sha256(np.asarray(di,dtype="float32").tobytes()).hexdigest(),
                "input_rate": int(take_rate), "frames": int(np.asarray(di).size),
                "render_rate": REAMP_SAMPLE_RATE, "outputs": [2,3], "tone_input": 0,
                "tail_seconds": 1.5, "latency_pad_seconds": 1.0}


def capture_montage(pedal,inputs,snapshot_a,snapshot_b,external_token):
    """Render one short composite input spanning every file; reuse it on repeat."""
    from podgoai.record.montage import input_montage
    from podgoai.analyze.event_level import aggregate
    mix=input_montage(inputs)
    result=measure_pair(pedal,mix['di'],mix['samplerate'],mix['take_id'],snapshot_a,snapshot_b,
                        external_token=external_token)
    if not result.get('ok'): raise RuntimeError(result.get('error','A/B measurement failed'))
    pair=(result['preset_a'],result['preset_b'])
    identity=input_identity(mix['di'],mix['samplerate'],mix['take_id'],external_token)
    token=json.dumps(identity,sort_keys=True)
    tones=[_load_cached_tone(_cache_file(mix['take_id'],snap,audible_digest(preset,token)),REAMP_SAMPLE_RATE,identity)
           for snap,preset in zip((snapshot_a,snapshot_b),pair)]
    if any(t is None for t in tones): raise RuntimeError('listening render cache unavailable')
    delta=result['tone_b_minus_a']
    shifts=(delta.get('alignment') or {}).get('shift_samples',{})
    if delta.get('measurement_valid') is False or not (delta.get('alignment') or {}).get('verified'):
        raise RuntimeError('listening output alignment is unverified')
    a,b=[tone[int(shifts.get(side,0)):int(shifts.get(side,0))+len(mix['di'])]
         for tone,side in zip(tones,('a','b'))]
    meta={'takes':[item.get('parent',item['take_id']) for item in inputs],
          'segments':mix['segments'],'snapshot_a':snapshot_a,'snapshot_b':snapshot_b,
          'samplerate':REAMP_SAMPLE_RATE,'level':aggregate([delta]),
          'output':'POD Go USB 1/2','windows_default_changed':False}
    path=write_pair(a,b,REAMP_SAMPLE_RATE,meta)
    return {'ok':True,'path':str(path),**meta,'preset_a':pair[0],'preset_b':pair[1],
            'reused_a':result['reused_a'],'reused_b':result['reused_b'],
            'perceptual':delta.get('perceptual'),'event_level':delta.get('event_level'),
            'default_level_metric':'attack_common_sustain','audition_gain_matching':False}


def _analysis_is_current(delta):
    from podgoai.record.jacobian_history import analysis_signature
    return delta.get("analysis_signature") == analysis_signature()

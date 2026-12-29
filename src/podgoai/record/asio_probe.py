"""Explicit single-shot ASIO probe. The normal measurement route is unchanged."""
from __future__ import annotations

import numpy as np

from podgoai.record import capture, output_levels, reamp
from podgoai.record.audio_sessions import require_idle

RATE = 48_000


def asio_pod_go(sd):
    hosts = sd.query_hostapis()
    matches = [
        (index, row["name"])
        for index, row in enumerate(sd.query_devices())
        if hosts[row["hostapi"]]["name"].casefold() == "asio"
        and "podgo" in row["name"].casefold().replace(" ", "")
        and min(row["max_input_channels"], row["max_output_channels"]) >= 4
    ]
    if len(matches) != 1:
        raise ValueError("the probe requires exactly one POD Go ASIO endpoint with four inputs and outputs")
    return matches[0]


def _signal(samples, label):
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"{label} capture was missing or invalid")
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-5 or peak >= .999:
        raise ValueError(f"{label} capture was silent or clipped")
    return output_levels.levels(samples, RATE)


def probe(pedal, take_id="", seconds=3, repeats=2):
    """Capture live Guitar DI or reamp one stored DI through the active chain."""
    from podgoai.record.asio_driver_guard import (
        AsioDriverLatchedError,
        failure_message,
        latch_asio_driver_load_error,
        require_asio_open_allowed,
    )

    require_asio_open_allowed("ASIO")
    import sounddevice as sd

    if type(seconds) is not int or not 1 <= seconds <= 5:
        raise ValueError("seconds must be an integer from 1 to 5")
    if type(repeats) is not int or not 2 <= repeats <= 3:
        raise ValueError("repeats must be 2 or 3")
    device, name = asio_pod_go(sd)
    route = {"host": "ASIO", "device": device, "name": name,
             "channels": 4, "rate": RATE}
    require_idle()
    original = pedal.read_input_source()["source"]
    if not take_id:
        if original != "Guitar":
            raise ValueError("select Guitar input before the live recording probe")
        recorder = capture.Recorder(device, di_channel=2, tone_channel=0, samplerate=RATE,
                                    input_channels=4)
        try:
            recorder.start()
        except Exception as exc:
            failure = latch_asio_driver_load_error(
                route, exc, phase="asio_probe_capture"
            )
            if failure is not None:
                raise AsioDriverLatchedError(failure_message(failure)) from exc
            raise
        try:
            if abs(recorder.actual_samplerate - RATE) > .01:
                raise ValueError("ASIO input stream did not report 48 kHz")
            sd.sleep(seconds * 1000)
        finally:
            stereo, _ = recorder.stop()
        if recorder.last_stop_error:
            raise ValueError(recorder.last_stop_error)
        if len(stereo) < RATE * seconds * .9:
            raise ValueError("incomplete ASIO input capture")
        return {"ok": True, "endpoint": name, "rate_hz": RATE, "stream_closed": True,
                "di_usb_input_3": _signal(stereo[:, 0], "USB 3 DI"),
                "processed_usb_input_1": _signal(stereo[:, 1], "USB 1 output")}

    from podgoai.record.ab_capture import load_di

    _, source, rate = load_di(take_id)
    dry = reamp.resample(source, rate, RATE)
    size = RATE * seconds
    if len(dry) > size:
        start = max(range(0, len(dry) - size + 1, RATE // 2),
                    key=lambda i: float(np.dot(dry[i:i + size], dry[i:i + size])))
        dry = dry[start:start + size]
    else:
        start = 0
    _signal(dry, "replay DI")
    if original != "Guitar":
        raise ValueError("select Guitar input before the reamp probe")
    runs = []
    try:
        pedal.set_input_source("USB 3/4")
        if pedal.read_input_source()["source"] != "USB 3/4":
            raise ValueError("USB 3/4 input selection did not verify")
        for _ in range(repeats):
            require_idle()
            timings = {}
            output = reamp.reamp_di(dry, RATE, device, device, timings,
                                    timeout_seconds=seconds + 5, route=route)
            report = _signal(output[:len(dry)], "USB 1 reamp output")
            alignment = output_levels.align(dry, output, RATE)
            runs.append({"stream": timings, "output": report,
                         "alignment": output_levels.alignment_brief(alignment)})
    finally:
        observed = pedal.read_input_source()["source"]
        if observed == "USB 3/4":
            pedal.set_input_source(original)
        if pedal.read_input_source()["source"] != original:
            raise ValueError("original Guitar input could not be verified")
    return {"ok": True, "endpoint": name, "take_id": take_id, "rate_hz": RATE,
            "start_seconds": start / RATE, "runs": runs, "original_input_verified": True}

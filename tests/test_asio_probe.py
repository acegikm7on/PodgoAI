import sys
from types import SimpleNamespace

import numpy as np
import pytest

from podgoai.record import ab_capture, asio_probe, reamp


def endpoint(host, inputs=4, outputs=4):
    return {"hostapi": host, "name": "ASIO POD Go",
            "max_input_channels": inputs, "max_output_channels": outputs}


def audio(rows):
    def query_devices(index=None):
        return rows if index is None else rows[index]

    return SimpleNamespace(
        query_hostapis=lambda: [{"name": "Windows WDM-KS"}, {"name": "ASIO"}],
        query_devices=query_devices,
    )


@pytest.mark.parametrize("rows", [[endpoint(0)], [endpoint(1), endpoint(1)],
                                  [endpoint(1, outputs=2)]])
def test_poc_never_guesses_or_falls_back_to_wdm_ks(rows):
    with pytest.raises(ValueError, match="exactly one"):
        asio_probe.asio_pod_go(audio(rows))


def test_failed_asio_stream_open_restores_guitar_and_does_not_retry(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", audio([endpoint(0), endpoint(1)]))
    monkeypatch.setattr(asio_probe, "require_idle", lambda: None)
    monkeypatch.setattr(ab_capture, "load_di",
                        lambda _: ({}, np.full(48000, .1, dtype=np.float32), 48000))
    emitted = []
    source = "Guitar"

    def switch(value):
        nonlocal source
        source = value
        emitted.append(value)

    def fail(_di, rate, incoming, outgoing, _timings, *, timeout_seconds, route=None):
        emitted.append((rate, incoming, outgoing, timeout_seconds))
        raise RuntimeError("stream open failed")

    monkeypatch.setattr(reamp, "reamp_di", fail)
    pedal = SimpleNamespace(read_input_source=lambda: {"source": source}, set_input_source=switch)
    with pytest.raises(RuntimeError, match="stream open failed"):
        asio_probe.probe(pedal, "test", seconds=1)
    assert emitted == ["USB 3/4", (48000, 1, 1, 6), "Guitar"]
    assert source == "Guitar"


def test_live_asio_probe_latches_driver_load_failure_and_stops_reopening(monkeypatch):
    from podgoai.record import asio_driver_guard

    monkeypatch.setattr(asio_driver_guard, "_failure", None)
    monkeypatch.setitem(sys.modules, "sounddevice", audio([endpoint(0), endpoint(1)]))
    monkeypatch.setattr(asio_probe, "require_idle", lambda: None)
    starts = []

    class FailedRecorder:
        actual_samplerate = 48_000

        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            starts.append(True)
            raise RuntimeError("Failed to load ASIO driver (-9999)")

    monkeypatch.setattr(asio_probe.capture, "Recorder", FailedRecorder)
    pedal = SimpleNamespace(read_input_source=lambda: {"source": "Guitar"})

    with pytest.raises(asio_driver_guard.AsioDriverLatchedError, match="Restart MCP"):
        asio_probe.probe(pedal, seconds=1)

    with pytest.raises(asio_driver_guard.AsioDriverLatchedError, match="blocked"):
        asio_probe.probe(pedal, seconds=1)
    assert starts == [True]

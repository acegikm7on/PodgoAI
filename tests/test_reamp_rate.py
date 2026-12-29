"""48 kHz is explicit, not inferred from Windows endpoint metadata."""
import numpy as np
import pytest
from podgoai.record import ab_capture


class Pedal:
    def __init__(self):
        self.input = "Guitar"
        self.snapshot = 1

    def read_input_source(self):
        return {"source": self.input}

    def status(self):
        return {"snapshot": self.snapshot}

    def set_input_source(self, value):
        self.input = value

    def set_snapshot(self, value):
        self.snapshot = value


def route(monkeypatch):
    monkeypatch.setattr(ab_capture, "_reamp_route", lambda: (
        {"index": 2, "default_samplerate": 44100}, {"index": 3, "default_samplerate": 44100}))
    monkeypatch.setattr(ab_capture.time, "sleep", lambda _: None)


def test_single_measure_resamples_to_48k_and_restores_input_on_failure(monkeypatch):
    route(monkeypatch)
    pedal = Pedal()
    def body(di, rate, *_):
        assert rate == 48000
        assert len(di) == 480  # 80 input samples at 8 kHz.
        assert pedal.input == "USB 3/4"
        raise RuntimeError("simulated stream failure")
    with pytest.raises(RuntimeError, match="simulated"):
        ab_capture._with_reamp(pedal, np.ones(80), 8000, body)
    assert pedal.input == "Guitar"
    assert pedal.snapshot == 1


def test_optimizer_session_opens_48k_once_and_restores_input(monkeypatch):
    route(monkeypatch)
    pedal = Pedal()
    calls = []
    class Session:
        def __init__(self, incoming, outgoing, rate):
            calls.append((incoming, outgoing, rate))
            self.timings = {}
        def open(self):
            calls.append("open")
        def close(self):
            calls.append("close")
    monkeypatch.setattr(ab_capture, "ReampSession", Session)
    bundle = ab_capture.open_reamp_session(pedal)
    assert bundle.rate == 48000
    assert calls == [(2, 3, 48000), "open"]
    ab_capture.close_reamp_session(bundle)
    assert calls[-1] == "close"
    assert pedal.input == "Guitar"


def test_failed_optimizer_stream_open_restores_input(monkeypatch):
    route(monkeypatch)
    pedal = Pedal()
    class Session:
        def __init__(self, *args):
            pass
        def open(self):
            raise RuntimeError("simulated open failure")
    monkeypatch.setattr(ab_capture, "ReampSession", Session)
    with pytest.raises(RuntimeError, match="simulated"):
        ab_capture.open_reamp_session(pedal)
    assert pedal.input == "Guitar"
    assert pedal.snapshot == 1

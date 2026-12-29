import sys
from types import SimpleNamespace

import numpy as np
import pytest

from podgoai.record import asio_driver_guard as guard
from podgoai.record.reamp import reamp_di


@pytest.fixture(autouse=True)
def clear_process_latch(monkeypatch):
    monkeypatch.setattr(guard, "_failure", None)


def _sounddevice(stream_factory):
    device = {
        "hostapi": 0,
        "name": "ASIO POD Go",
        "max_input_channels": 4,
        "max_output_channels": 4,
    }

    def query_devices(index=None):
        assert index in (None, 18)
        return [device] if index is None else device

    return SimpleNamespace(
        query_devices=query_devices,
        query_hostapis=lambda: [{"name": "ASIO"}],
        Stream=stream_factory,
    )


ASIO_ROUTE = {
    "host": "ASIO",
    "device": 18,
    "name": "ASIO POD Go",
    "channels": 4,
    "rate": 48_000,
}


def test_asio_9999_latches_process_and_blocks_repeated_stream_open(monkeypatch):
    opens = []

    class FailedStream:
        def __init__(self, **kwargs):
            opens.append(kwargs)
            raise RuntimeError("Failed to load ASIO driver (-9999)")

    monkeypatch.setitem(sys.modules, "sounddevice", _sounddevice(FailedStream))

    with pytest.raises(guard.AsioDriverLatchedError, match="Restart MCP"):
        reamp_di(np.ones(100, dtype=np.float32), 48_000, 18, 18, {}, route=ASIO_ROUTE)

    state = guard.failure_state()
    assert state is not None
    assert (state["host"], state["device"], state["name"], state["rate"]) == (
        "ASIO", 18, "ASIO POD Go", 48_000
    )
    assert state["error"] == "Failed to load ASIO driver (-9999)"

    with pytest.raises(guard.AsioDriverLatchedError, match="no further stream open"):
        reamp_di(np.ones(100, dtype=np.float32), 48_000, 18, 18, {}, route=ASIO_ROUTE)
    assert len(opens) == 1
    assert opens[0]["device"] == (18, 18)


def test_other_asio_open_errors_are_not_latched(monkeypatch):
    class FailedStream:
        def __init__(self, **kwargs):
            raise RuntimeError("invalid channel count")

    monkeypatch.setitem(sys.modules, "sounddevice", _sounddevice(FailedStream))

    with pytest.raises(RuntimeError, match="invalid channel count"):
        reamp_di(np.ones(100, dtype=np.float32), 48_000, 18, 18, {}, route=ASIO_ROUTE)
    assert guard.failure_state() is None


def test_wdm_route_is_not_blocked_by_asio_latch():
    guard.latch_asio_driver_load_error(
        ASIO_ROUTE, RuntimeError("PortAudio [PaErrorCode -9999]")
    )
    guard.require_asio_open_allowed(
        {"host": "WDM-KS", "device": 4, "name": "POD Go"}
    )

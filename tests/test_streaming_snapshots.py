"""Offline tests for multi-snapshot continuous ASIO streaming measurement."""

from __future__ import annotations

import numpy as np
import pytest

from podgoai.record.streaming_optimizer import measure_snapshots_streaming


class _FakePedal:
    def __init__(self, initial_snap: int = 0, initial_input: str = "Guitar"):
        self.snapshot = initial_snap
        self.input_source = initial_input
        self.input_switches: list[str] = []
        self.snapshot_switches: list[int] = []

    def status(self) -> dict:
        return {
            "ok": True,
            "snapshot": self.snapshot,
            "input": {"@input": {"source": self.input_source}},
        }

    def set_input_source(self, source: str) -> dict:
        self.input_source = source
        self.input_switches.append(source)
        return {"ok": True, "source": source}

    def set_snapshot(self, index: int) -> dict:
        self.snapshot = int(index)
        self.snapshot_switches.append(self.snapshot)
        return {"ok": True, "snapshot": self.snapshot}


class _FakeHarness:
    instances = []

    def __init__(self, di_samples, rate=48000, asio_device_idx=None, tail_silence_s=0.0, fail_on_capture: int | None = None):
        self.di = np.asarray(di_samples, dtype=np.float32)
        self.rate = rate
        self.started = False
        self.stopped = False
        self.captures = 0
        self.fail_on_capture = fail_on_capture
        _FakeHarness.instances.append(self)

    def start(self):
        self.started = True

    def capture_next_full_phrase(self, settling_ms=200.0, tail_samples=4096):
        self.captures += 1
        if self.fail_on_capture is not None and self.captures == self.fail_on_capture:
            raise RuntimeError("simulated ASIO stream drop")
        pad = np.zeros(tail_samples, dtype=np.float32)
        # Deterministic shifted + scaled signal per capture
        gain = 1.0 if self.captures == 1 else 1.05
        return np.concatenate([self.di * gain, pad])

    def stop(self):
        self.stopped = True


def test_measure_snapshots_streaming_single_stream_and_restores_state():
    _FakeHarness.instances.clear()
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    # Guitar-like amplitude envelope so envelope-based residual_delay can verify alignment
    env = np.where((t >= 0.05) & (t <= 0.45), np.exp(-3.0 * (t - 0.05)), 0.0)
    env += np.where((t >= 0.55) & (t <= 0.90), np.exp(-4.0 * (t - 0.55)), 0.0)
    di = (0.4 * env * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    pedal = _FakePedal(initial_snap=0, initial_input="Guitar")

    res = measure_snapshots_streaming(
        pedal,
        di,
        sr,
        snapshot_a=3,
        snapshots_b=[0, 1, 2],
        include_visqol=False,
        harness_cls=_FakeHarness,
    )

    assert res["ok"] is True
    assert res["stream_reused"] is True
    assert res["restoration_verified"] is True
    assert res["restoration_errors"] == []
    assert len(_FakeHarness.instances) == 1
    h = _FakeHarness.instances[0]
    assert h.started is True and h.stopped is True
    assert h.captures == 4  # 1 A + 3 B in a single open stream
    # Switched to USB 3/4 once and restored to Guitar once
    assert pedal.input_switches == ["USB 3/4", "Guitar"]
    assert pedal.snapshot == 0
    assert pedal.input_source == "Guitar"
    for snap in ("0", "1", "2"):
        row = res["results"][snap]
        assert row["alignment_verified"] is True
        assert row["tone_b_minus_a"]["perceptual"]["standard"]["tone_similarity"]["skipped"] is True


def test_measure_snapshots_streaming_restores_input_and_snapshot_on_failure():
    _FakeHarness.instances.clear()
    sr = 48000
    di = np.ones(sr // 2, dtype=np.float32) * 0.2
    pedal = _FakePedal(initial_snap=1, initial_input="Guitar")

    def _failing_harness(*args, **kwargs):
        return _FakeHarness(*args, fail_on_capture=2, **kwargs)

    with pytest.raises(RuntimeError, match="simulated ASIO stream drop"):
        measure_snapshots_streaming(
            pedal,
            di,
            sr,
            snapshot_a=3,
            snapshots_b=[0, 2],
            harness_cls=_failing_harness,
        )

    # Even after mid-stream failure, harness stopped and input + snapshot restored!
    assert _FakeHarness.instances[0].stopped is True
    assert pedal.input_source == "Guitar"
    assert pedal.snapshot == 1


def test_streaming_harness_callback_records_exact_wrap_sample_index():
    from podgoai.record.streaming_optimizer import StreamingAudioHarness

    h = StreamingAudioHarness.__new__(StreamingAudioHarness)
    h.rate = 48000
    h.loop_len = 1000  # Not a multiple of 256-sample blocksize!
    h.di = np.zeros(1000, dtype=np.float32)
    h.di[0] = 1.0  # Impulse at index 0
    h.played_4ch = np.zeros((1000, 4), dtype=np.float32)
    h.played_4ch[:, 2] = h.di
    h.played_4ch[:, 3] = h.di
    h.play_counter = 0
    h.rec_counter = 0
    h.wrap_count = 0
    h.last_wrap_rec_counter = 0
    h.buffer_len = 8000
    h.rec_buffer = np.zeros(h.buffer_len, dtype=np.float32)

    outdata = np.zeros((256, 4), dtype=np.float32)
    delay_samples = 20
    pipe = np.zeros(delay_samples, dtype=np.float32)

    # Simulate 6 blocks of 256 samples (crosses wrap at sample 1000 inside block 3!)
    for _ in range(6):
        # Compute output first, then feed delayed output back into indata
        indata = np.zeros((256, 4), dtype=np.float32)
        h._callback(indata, outdata, 256, None, None)
        # Re-record delayed outdata[:, 2] into rec_buffer at the same block range
        delayed = np.concatenate([pipe, outdata[:, 2]])
        pipe = delayed[-delay_samples:]
        r_start = h.rec_counter - 256
        for i in range(256):
            h.rec_buffer[(r_start + i) % h.buffer_len] = delayed[i]

    # Wrap #2 occurred at sample 1000 (inside block 3: 768..1024)
    assert h.wrap_count == 2
    assert h.last_wrap_rec_counter == 1000
    # At last_wrap_rec_counter + delay_samples, the impulse di[0] == 1.0 appears!
    assert h.rec_buffer[(h.last_wrap_rec_counter + delay_samples) % h.buffer_len] == pytest.approx(1.0)

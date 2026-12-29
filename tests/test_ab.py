"""A/B listens to two renders of one DI."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from podgoai.record.ab import (  # noqa: E402
    CompareWindow,
    PairPlayer,
    crossfade,
    fill_loop,
    press_side,
)
from podgoai.record.ab_capture import (  # noqa: E402
    capture_pair,
    listen_trial,
    measure_pair,
    reamp_preset,
    write_pair,
    write_trial,
)
from podgoai.record.devices import find_podgo_output  # noqa: E402
from podgoai.record.reamp import (  # noqa: E402
    ReampSession,
    aligned_tone,
    di_from_take,
    latency_samples,
    place_reamp,
    resample,
)
from podgoai.record.takes import read_wav  # noqa: E402


def test_reamp_playback_uses_usb_3_and_4_only():
    placed = place_reamp(np.array([0.2, -0.2], dtype=np.float32))
    assert placed.shape == (2, 4)
    assert placed[:, 2].tolist() == pytest.approx([0.2, -0.2])
    assert placed[:, 3].tolist() == pytest.approx([0.2, -0.2])
    assert placed[:, 0].tolist() == [0.0, 0.0]
    assert placed[:, 1].tolist() == [0.0, 0.0]


def test_aligned_tone_drops_the_same_delay_and_keeps_the_tail():
    recorded = np.arange(20, dtype=np.float32)
    tone = aligned_tone(recorded, di_samples=6, skip=4, tail=2)
    assert tone.tolist() == [4, 5, 6, 7, 8, 9, 10, 11]
    short = aligned_tone(np.ones(3, dtype=np.float32), di_samples=4, skip=2, tail=1)
    assert short.tolist() == [1, 0, 0, 0, 0]


def test_latency_and_resample_and_di_column():
    assert latency_samples((0.01, 0.02), 1000) == 30
    assert latency_samples(-1, 48000) == 0
    up = resample(np.array([0.0, 1.0], dtype=np.float32), 1, 2)
    assert up.shape == (4,)
    stereo = np.column_stack([
        np.array([0.4, 0.4], dtype=np.float32),
        np.zeros(2, dtype=np.float32),
    ])
    assert di_from_take({}, stereo).tolist() == pytest.approx([0.4, 0.4])


def test_output_device_is_the_four_channel_wdm_endpoint():
    devices = [
        {"name": "POD Go", "outputs": 2, "host": "Windows WASAPI"},
        {"name": "POD Go", "outputs": 4, "host": "Windows WDM-KS"},
    ]
    assert find_podgo_output(devices)["host"] == "Windows WDM-KS"
    assert find_podgo_output([]) is None


def test_press_stops_the_same_side_and_a_switch_keeps_the_playhead():
    assert press_side(None, "a") == "a"
    assert press_side("a", "b") == "b"
    assert press_side("b", "b") is None
    player_samples = np.arange(100, dtype=np.float32)
    player = PairPlayer()
    player.set_buffers(player_samples, player_samples, 8000)
    player._pos = 40
    player._side = "a"

    class _Stream:
        active = True

        def stop(self) -> None:
            self.active = False

        def close(self) -> None:
            return None

    player._stream = _Stream()
    assert player.press("b") == "b"
    assert player.position == 40
    assert player.press("b") is None
    assert player.position == 40
    assert player.active is False


def test_crossfade_ramps_then_leaves_the_new_tone():
    outgoing = np.ones(6, dtype=np.float32)
    incoming = np.zeros(6, dtype=np.float32)
    first, left = crossfade(outgoing[:3], incoming[:3], 4, 4)
    second, left_after = crossfade(outgoing[3:], incoming[3:], left, 4)
    assert first.tolist() == pytest.approx([1.0, 0.75, 0.5])
    assert second.tolist() == pytest.approx([0.25, 0.0, 0.0])
    assert left_after == 0
    same, _done = crossfade(outgoing[:4], outgoing[:4], 4, 4)
    assert same.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])


def test_a_switch_fades_the_listen_output_and_a_start_does_not():
    player = PairPlayer()
    player.set_buffers(np.ones(100, dtype=np.float32), np.zeros(100, dtype=np.float32), 1000)
    player._settled = "a"
    player._side = "a"
    started = np.zeros((20, 2), dtype=np.float32)
    player._on_frames(started, 20, None, None)
    assert started[:, 0].tolist() == pytest.approx([1.0] * 20)
    player._side = "b"
    changed = np.zeros((20, 2), dtype=np.float32)
    player._on_frames(changed, 20, None, None)
    ramp = [(10 - index) / 10 for index in range(10)]
    assert changed[:10, 0].tolist() == pytest.approx(ramp)
    assert changed[10:, 0].tolist() == pytest.approx([0.0] * 10)
    assert player.position == 40


def test_loop_wraps_without_returning_to_a_new_start():
    audio = np.arange(5, dtype=np.float32)
    piece, pos = fill_loop(audio, 3, 4)
    assert piece.tolist() == [3, 4, 0, 1]
    assert pos == 2


def test_pair_file_keeps_both_tones(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    path = write_pair(
        np.array([0.1, 0.2], dtype=np.float32),
        np.array([0.3], dtype=np.float32),
        8000,
        {"snapshot_a": 0, "snapshot_b": 2},
    )
    audio, rate = read_wav(path)
    assert rate == 8000
    assert audio.shape == (2, 2)
    assert audio[:, 0].tolist() == pytest.approx([0.1, 0.2], abs=1 / 32767)
    assert audio[0, 1] == pytest.approx(0.3, abs=1 / 32767)
    meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["snapshot_b"] == 2


def test_next_keeps_the_playing_side_and_a_stopped_window_keeps_neither(tmp_path, app):
    choice = tmp_path / "listen.choice.json"
    window = CompareWindow(
        np.ones(8, dtype=np.float32),
        np.full(8, 0.2, dtype=np.float32),
        8000,
        choice,
    )
    assert [button.text() for button in window._buttons.values()] == ["A", "B"]
    assert window._next_button.text() == "Next"
    window._playing = "a"

    class _Stream:
        active = True

        def stop(self) -> None:
            self.active = False

        def close(self) -> None:
            return None

    window._player._stream = _Stream()
    window._next()
    written = json.loads(choice.read_text(encoding="utf-8"))
    assert written["preference"] == "a"
    stopped = CompareWindow(
        np.ones(8, dtype=np.float32),
        np.ones(8, dtype=np.float32),
        8000,
        tmp_path / "none.choice.json",
    )
    stopped._next()
    none = json.loads((tmp_path / "none.choice.json").read_text(encoding="utf-8"))
    assert none["preference"] is None


def test_trial_keeps_the_user_choice_apart_from_the_level_delta(tmp_path):
    preset_a = reamp_preset({
        "name": "A",
        "setlist": 0,
        "slot": 1,
        "snapshot": 0,
        "chain": [{"model": "Amp"}],
        "device": "drop",
        "midi": "drop",
    })
    preset_b = {"name": "B", "snapshot": 1, "chain": [{"model": "Amp", "gain": 0.2}]}
    record = listen_trial(
        take_id="take-1",
        target="  ",
        snapshot_a=0,
        snapshot_b=1,
        preset_a=preset_a,
        preset_b=preset_b,
        tone_a=np.full(4800, 0.05, dtype=np.float32),
        tone_b=np.full(4800, 0.5, dtype=np.float32),
        di=np.full(4800, 0.2, dtype=np.float32),
        samplerate=48000,
        preference="a",
    )
    assert preset_a["name"] == "A"
    assert "device" not in preset_a
    assert record["preference"] == "a"
    assert record["liked_snapshot"] == 0
    assert record["target"] is None
    assert record["settings_captured"] == "reamp"
    assert record["delta"]["tone_b_minus_tone_a"]["rms_db"] > 0
    assert "score" not in record
    none = listen_trial(
        take_id="take-1",
        target="덜 탁하게",
        snapshot_a=0,
        snapshot_b=2,
        preset_a=preset_a,
        preset_b=preset_b,
        tone_a=np.zeros(16, dtype=np.float32),
        tone_b=np.zeros(16, dtype=np.float32),
        di=np.zeros(16, dtype=np.float32),
        samplerate=8000,
        preference=None,
    )
    assert none["preference"] is None
    assert none["liked_snapshot"] is None
    assert none["target"] == "덜 탁하게"
    dest = write_trial(tmp_path / "listen.wav", none)
    assert dest.name == "listen.trial.json"
    assert json.loads(dest.read_text(encoding="utf-8"))["snapshot_b"] == 2


def test_capture_reads_each_chain_before_that_pass(monkeypatch):
    calls = []

    class Pedal:
        def __init__(self) -> None:
            self.snap = 3

        def read_input_source(self) -> dict:
            return {"source": "Guitar"}

        def status(self) -> dict:
            calls.append(("status", self.snap))
            return {
                "snapshot": self.snap,
                "name": "Tone",
                "setlist": 0,
                "slot": 4,
                "slot_label": "01D",
                "chain": [{"model": "Amp", "snapshot": self.snap}],
                "input": {"source": "USB 3/4"},
                "device": "drop",
                "midi": "drop",
            }

        def set_input_source(self, source: str) -> None:
            calls.append(("input", source))

        def set_snapshot(self, index: int) -> None:
            self.snap = int(index)
            calls.append(("snap", index))

    pedal = Pedal()

    def fake_reamp(_di, _rate, _inp, _out):
        calls.append(("reamp", pedal.snap))
        return np.full(8, float(pedal.snap), dtype=np.float32)

    monkeypatch.setattr("podgoai.record.ab_capture.reamp_di", fake_reamp)
    monkeypatch.setattr("podgoai.record.ab_capture.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "podgoai.record.devices.find_podgo_input",
        lambda _devices: {"index": 7, "default_samplerate": 8000},
    )
    monkeypatch.setattr(
        "podgoai.record.devices.find_podgo_output",
        lambda _devices: {"index": 8},
    )
    monkeypatch.setattr("podgoai.record.devices.list_input_devices", lambda: [])
    monkeypatch.setattr("podgoai.record.devices.list_output_devices", lambda: [])

    tone_a, tone_b, rate, preset_a, preset_b = capture_pair(
        pedal,
        np.ones(4, dtype=np.float32),
        8000,
        0,
        1,
    )
    assert rate == 48000
    assert tone_a.tolist() == [0.0] * 8
    assert tone_b[0] == pytest.approx(1.0)
    assert preset_a["snapshot"] == 0
    assert preset_b["chain"] == [{"model": "Amp", "snapshot": 1}]
    assert "device" not in preset_a
    assert calls.index(("snap", 0)) < calls.index(("status", 0)) < calls.index(("reamp", 0))
    assert calls.index(("snap", 1)) < calls.index(("reamp", 1))
    assert calls[-3:] == [("snap", 3), ("input", "Guitar"), ("status", 3)]


def test_measure_reuses_snapshot_a_when_the_chain_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    calls = []

    class Pedal:
        def __init__(self) -> None:
            self.snap = 3

        def read_input_source(self) -> dict:
            return {"source": "Guitar"}

        def status(self) -> dict:
            return {
                "snapshot": self.snap,
                "name": "Tone",
                "setlist": 0,
                "slot": 1,
                "chain": [{"model": "Amp", "params": {"Gain": self.snap}}],
                "input": {"source": "USB 3/4"},
            }

        def set_input_source(self, source: str) -> None:
            calls.append(("input", source))

        def set_snapshot(self, index: int) -> None:
            self.snap = int(index)
            calls.append(("snap", index))

    pedal = Pedal()

    def fake_reamp(_di, _rate, _inp, _out, timings=None):
        calls.append(("reamp", pedal.snap))
        return np.full(len(_di), 0.1 if pedal.snap == 0 else 0.4, dtype=np.float32)

    monkeypatch.setattr("podgoai.record.ab_capture.reamp_di", fake_reamp)
    monkeypatch.setattr("podgoai.record.ab_capture.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "podgoai.record.devices.find_podgo_input",
        lambda _devices: {"index": 7, "default_samplerate": 8000},
    )
    monkeypatch.setattr(
        "podgoai.record.devices.find_podgo_output",
        lambda _devices: {"index": 8},
    )
    monkeypatch.setattr("podgoai.record.devices.list_input_devices", lambda: [])
    monkeypatch.setattr("podgoai.record.devices.list_output_devices", lambda: [])
    dry = np.full(32, 0.2, dtype=np.float32)
    first = measure_pair(pedal, dry, 8000, "clip-1", 0, 1, True)
    second = measure_pair(pedal, dry, 8000, "clip-1", 0, 1, True)
    assert first["source"]["same_di"] is True
    assert first["reused_a"] is False
    assert first["reused_b"] is False
    assert second["reused_a"] is True
    assert second["reused_b"] is True
    assert second["reused_trial"] is True
    assert first["tone_b_minus_a"]["rms_db"] is not None
    assert set(first["timings"]) == {
        "route_s", "input_switch_s", "stream_open_s", "stream_close_s",
        "parameter_apply_s", "render_a_s", "render_b_s", "analyze_s", "devices",
    }
    assert isinstance(first["timings"]["route_s"], float)
    assert isinstance(first["timings"]["input_switch_s"], float)
    assert isinstance(first["timings"]["parameter_apply_s"], float)
    assert isinstance(first["timings"]["render_a_s"], float)
    assert isinstance(first["timings"]["analyze_s"], float)
    assert second["timings"]["render_a_s"] == "reused"
    assert second["timings"]["render_b_s"] == "reused"
    assert second["timings"]["analyze_s"] == "reused"
    assert "score" not in first
    assert [item for item in calls if item[0] == "reamp"].count(("reamp", 0)) == 1
    assert [item for item in calls if item[0] == "reamp"].count(("reamp", 1)) == 1


def test_bypassed_knob_does_not_invalidate_the_cached_render(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    calls = []

    class Pedal:
        def __init__(self) -> None:
            self.snap = 0
            self.level = 0.67

        def read_input_source(self) -> dict:
            return {"source": "Guitar"}

        def status(self) -> dict:
            return {
                "snapshot": self.snap,
                "name": "Example Preset",
                "setlist": 1,
                "slot": 0,
                "input": {"source": "USB 3/4"},
                "chain": [
                    {
                        "slot": 1,
                        "empty": False,
                        "enabled": self.snap == 1,
                        "model": "HD2_DistScream808Mono",
                        "model_id": 93,
                        "params": {"Gain": 0.1, "Tone": 0.5, "Level": self.level},
                    }
                ],
            }

        def set_input_source(self, source: str) -> None:
            calls.append(("input", source))

        def set_snapshot(self, index: int) -> None:
            self.snap = int(index)
            calls.append(("snap", index))

    pedal = Pedal()

    def fake_reamp(_di, _rate, _inp, _out, timings=None):
        calls.append(("reamp", pedal.snap, pedal.level))
        return np.full(len(_di), 0.1 if pedal.snap == 0 else pedal.level, dtype=np.float32)

    monkeypatch.setattr("podgoai.record.ab_capture.reamp_di", fake_reamp)
    monkeypatch.setattr("podgoai.record.ab_capture.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "podgoai.record.devices.find_podgo_input",
        lambda _devices: {"index": 7, "default_samplerate": 8000},
    )
    monkeypatch.setattr(
        "podgoai.record.devices.find_podgo_output",
        lambda _devices: {"index": 8},
    )
    monkeypatch.setattr("podgoai.record.devices.list_input_devices", lambda: [])
    monkeypatch.setattr("podgoai.record.devices.list_output_devices", lambda: [])
    dry = np.full(32, 0.2, dtype=np.float32)
    measure_pair(pedal, dry, 8000, "clip-1", 0, 1)
    pedal.level = 0.12
    second = measure_pair(pedal, dry, 8000, "clip-1", 0, 1)
    assert second["reused_a"] is True
    assert second["reused_b"] is False
    assert [item for item in calls if item[0] == "reamp" and item[1] == 0] == [
        ("reamp", 0, 0.67)
    ]
    assert ("reamp", 1, 0.12) in calls
    third = measure_pair(pedal, dry, 8000, "clip-1", 0, 1, refresh=True)
    assert third["reused_a"] is False
    assert third["reused_b"] is False


def test_a_reamp_session_opens_one_stream_for_two_phrases(monkeypatch):
    import sounddevice as sd

    created = []

    class Stream:
        def __init__(self, **kwargs):
            self.callback = kwargs["callback"]
            self.latency = (0.0, 0.0)
            self.active = False
            self.closed = False
            created.append(self)

        def start(self):
            self.active = True
            try:
                while self.active:
                    self.callback(
                        np.zeros((32, 4), dtype=np.float32),
                        np.zeros((32, 4), dtype=np.float32),
                        32,
                        None,
                        None,
                    )
            except sd.CallbackStop:
                self.active = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(sd, "Stream", Stream)
    monkeypatch.setattr(sd, "sleep", lambda _ms: None)
    session = ReampSession(1, 2, 1000)
    with session:
        first = session.play(np.full(40, 0.2, dtype=np.float32))
        second = session.play(np.full(40, 0.3, dtype=np.float32))
    assert len(created) == 1
    assert created[0].closed is True
    assert first.shape[0] > 40
    assert second.shape[0] > 40
    assert isinstance(session.timings["stream_open_s"], float)
    assert isinstance(session.timings["stream_close_s"], float)

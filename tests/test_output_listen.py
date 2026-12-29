"""A/B listening on stored output measurements. Offline; no USB, no audio stream."""
import hashlib
import json

import numpy as np
import pytest

from podgoai.record import output_listen as ol
from podgoai.record.jobs import JobStore

RATE = 48000
SAMPLES = 8 * RATE


def rng_signal(seed=1, gain=1.0, burst_at=None, burst=0.0):
    x = np.random.default_rng(seed).normal(size=SAMPLES + round(1.5 * RATE)) * 0.02 * gain
    if burst_at is not None:
        x[burst_at] += burst
    return x.astype(np.float32)


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setattr(ol, "load_input", lambda take: (np.zeros(SAMPLES, dtype=np.float32), RATE, "id-" + take))
    store = JobStore(tmp_path / "jobs.sqlite")
    (tmp_path / "output" / "cache").mkdir(parents=True)
    yield store, tmp_path
    store.close()


def cache(tmp_path, name, output):
    path = tmp_path / "output" / "cache" / (name + ".npz")
    meta = {"key": name, "output_sha256": hashlib.sha256(output.tobytes()).hexdigest()}
    np.savez(path, output=output, metadata=json.dumps(meta))
    return str(path)


def make_job(store, tmp_path, job_id, slot, output, *, state="completed", take="t1", token="chain",
             verified=True, complete=True):
    definition = {"kind": "measure_output", "takes": [take], "external_token": token, "source_slot": slot}
    tasks = [{"id": "capture-" + take, "phase": "capture", "kind": "output_capture"},
             {"id": "aggregate", "phase": "aggregate", "kind": "output_aggregate"}]
    store.create(job_id, definition, tasks)
    capture = {"take": take, "input_id": "id-" + take, "cache": cache(tmp_path, job_id, output),
               "alignment": {"verified": verified, "lag_samples": 48 if verified else None}}
    with store.db:
        store.db.execute("UPDATE tasks SET state='completed', result=? WHERE job_id=? AND kind='output_capture'",
                         (json.dumps(capture), job_id))
        if complete:
            store.db.execute("UPDATE tasks SET state='completed', result='{}' WHERE job_id=? AND kind='output_aggregate'",
                             (job_id,))
        store.db.execute("UPDATE jobs SET state=? WHERE id=?", (state, job_id))


def test_slot_uses_its_newest_clean_measurement_and_skips_unusable_jobs(world):
    store, tmp = world
    make_job(store, tmp, "a-old", "01A", rng_signal(1))
    make_job(store, tmp, "a-new", "01A", rng_signal(2))
    make_job(store, tmp, "a-failed", "01A", rng_signal(3), state="recovery_required")
    make_job(store, tmp, "b-ok", "01B", rng_signal(4))
    make_job(store, tmp, "b-partial", "01B", rng_signal(5), complete=False)
    skipped = []
    assert ol.latest_usable(store, "01A", skipped)["id"] == "a-new"
    assert skipped == [{"job_id": "a-failed", "slot": "01A", "reason": "job_state_recovery_required"}]
    skipped = []
    assert ol.latest_usable(store, "01B", skipped)["id"] == "b-ok"
    assert [s["job_id"] for s in skipped] == ["b-partial"] and skipped[0]["reason"] == "aggregate_missing"
    skipped = []
    make_job(store, tmp, "c-failed", "02A", rng_signal(6), state="blocked_device")
    with pytest.raises(ol.ListenError):
        ol.latest_usable(store, "02A", skipped)
    assert skipped == [{"job_id": "c-failed", "slot": "02A", "reason": "job_state_blocked_device"}]


def test_a_changed_input_chain_or_stored_audio_is_refused_without_recording(world, monkeypatch):
    store, tmp = world
    make_job(store, tmp, "a", "01A", rng_signal(1))
    make_job(store, tmp, "b", "01B", rng_signal(2), token="other-chain")
    with pytest.raises(ol.ListenError, match="external chains"):
        ol.prepare(store, slot_a="01A", slot_b="01B")
    make_job(store, tmp, "c", "02A", rng_signal(3), take="t2")
    with pytest.raises(ol.ListenError, match="same DI inputs"):
        ol.prepare(store, slot_a="01A", slot_b="02A")
    make_job(store, tmp, "d", "02B", rng_signal(4))
    path = tmp / "output" / "cache" / "d.npz"
    with np.load(path) as stored:
        meta = str(stored["metadata"])
    np.savez(path, output=rng_signal(99), metadata=meta)
    with pytest.raises(ol.ListenError, match="changed since it was measured"):
        ol.prepare(store, slot_a="01A", slot_b="02B")
    monkeypatch.setattr(ol, "load_input", lambda take: (np.zeros(SAMPLES, dtype=np.float32), RATE, "different"))
    make_job(store, tmp, "e", "02C", rng_signal(5))
    with pytest.raises(ol.ListenError, match="changed since the measurement"):
        ol.prepare(store, slot_a="01A", slot_b="02C")
    assert not list(ol.folder().glob("*.json"))


def test_the_graph_is_computed_from_the_exact_audio_that_plays(world):
    store, tmp = world
    peak = 6 * RATE
    quiet = rng_signal(1, burst_at=peak + 48, burst=0.3)  # peak of B at 6.0 s, delay 48 samples
    loud = rng_signal(1, gain=2.0, burst_at=peak + 48, burst=0.6)
    make_job(store, tmp, "a", "01A", quiet)
    make_job(store, tmp, "b", "01B", loud)
    record = ol.prepare(store, slot_a="01A", slot_b="01B")
    item = record["inputs"][0]
    window = item["window"]
    assert window["samples"] == 5 * RATE and window["start_sample"] <= peak <= window["start_sample"] + window["samples"]
    assert window["start_sample"] + window["samples"] <= SAMPLES
    played = np.load(record["bundle"])
    a, b = played["a_0"], played["b_0"]
    assert len(a) == len(b) == window["samples"]
    # The window is cut from the delay-corrected body, so the peak lands at its start offset.
    assert int(np.argmax(np.abs(b))) == peak - window["start_sample"]
    for side, audio in (("a", a), ("b", b)):
        assert ol.band_levels(audio, RATE) == item[side]["bands_db"]
        assert ol.segment_stats(audio)["rms_dbfs"] == item[side]["rms_dbfs"]
    assert item["b_minus_a"]["window_rms_db"] == pytest.approx(6.02, abs=0.3)
    assert list(item["a"]["bands_db"]) and len(item["a"]["bands_db"]) == 10
    assert record["new_recordings"] == 0 and record["playback_level"] == "as_measured"
    assert record["labels"] == {"a": "A · 01A", "b": "B · 01B"}


def test_process_window_and_audio_readiness_are_reported_separately(world, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from podgoai.record import output_ab as gui
    store, tmp = world
    make_job(store, tmp, "a", "01A", rng_signal(1))
    make_job(store, tmp, "b", "01B", rng_signal(2))
    record = ol.prepare(store, slot_a="01A", slot_b="01B")
    session = record["session_id"]
    assert ol.stages(session)["state"] == "process_not_started"
    ready = gui.Ready(ol.ready_path(session))
    ready.stage("process_started")
    assert ol.stages(session)["state"] == "window_not_visible"  # started, nothing shown yet
    app = QApplication.instance() or QApplication([])
    loaded, arrays, rate = gui.load_session(ol.session_path(session))
    window = gui.OutputCompareWindow(loaded, arrays, rate, ol.session_path(session).with_suffix(".choice.json"), ready)
    assert ol.stages(session)["stages"]["window_visible"] is False
    assert window._chart._series["a"] == list(record["inputs"][0]["a"]["bands_db"].values())
    monkeypatch.setattr("podgoai.record.devices.list_output_devices", lambda: [])
    window.show()
    app.processEvents()
    window.report_ready()
    found = ol.stages(session)
    assert found["stages"] == {"process_started": True, "window_visible": True, "audio_ready": False}
    assert found["state"] == "audio_not_ready" and "not found" in found["audio_error"]
    window._reported = False
    monkeypatch.setattr("podgoai.record.devices.list_output_devices", lambda: [
        {"index": 7, "name": "POD Go", "outputs": 2, "host": "Windows WASAPI", "hostapi": 1}])
    window.report_ready()
    found = ol.stages(session)
    assert found["state"] == "ready" and found["stream_opened"] is False
    assert found["output_device"]["index"] == 7
    window.close()
    chosen = json.loads(ol.session_path(session).with_suffix(".choice.json").read_text(encoding="utf-8"))
    assert chosen["preference"] is None and chosen["preset_adopted"] is False


def tone(seconds=1.0, amplitude=0.1, rate=RATE):
    return (np.sin(np.arange(round(seconds * rate)) * 0.05) * amplitude).astype(np.float32)


def test_normalized_playback_matches_b_to_a_without_touching_the_measured_audio():
    a, b = tone(amplitude=0.2), tone(amplitude=0.1)
    before_a, before_b = a.copy(), b.copy()
    gains = ol.playback_gains(a, b)
    assert gains["available"] and gains["gain_a_db"] == 0.0
    assert gains["gain_b_db"] == pytest.approx(6.02, abs=0.01)
    play_a, play_b, applied = ol.playback_buffers(a, b, "normalized")
    assert ol.segment_stats(play_b)["rms_dbfs"] == pytest.approx(ol.segment_stats(play_a)["rms_dbfs"], abs=0.01)
    assert np.array_equal(a, before_a) and np.array_equal(b, before_b)
    raw_a, raw_b, raw = ol.playback_buffers(a, b, "raw")
    assert raw["gain_b_db"] == 0.0 and np.array_equal(raw_b, b) and raw_b is not b


def test_missing_headroom_attenuates_both_sides_equally():
    a, b = tone(amplitude=0.95), tone(amplitude=0.1)
    gains = ol.playback_gains(a, b)
    match = ol.segment_stats(a)["rms_dbfs"] - ol.segment_stats(b)["rms_dbfs"]
    assert gains["common_attenuation_db"] < 0
    assert gains["gain_b_db"] - gains["gain_a_db"] == pytest.approx(match)
    play_a, play_b, _ = ol.playback_buffers(a, b, "normalized", gains)
    peak = max(ol.segment_stats(play_a)["peak_dbfs"], ol.segment_stats(play_b)["peak_dbfs"])
    assert peak == pytest.approx(ol.PLAYBACK_CEILING_DBFS, abs=0.01)


def test_silent_side_has_no_normalized_gain():
    gains = ol.playback_gains(tone(), np.zeros(RATE, dtype=np.float32))
    assert gains == {"available": False, "reason": "silent_side", "gain_a_db": None, "gain_b_db": None}
    with pytest.raises(ol.ListenError):
        ol.playback_buffers(tone(), np.zeros(RATE, dtype=np.float32), "normalized")


def test_window_toggle_and_segment_change_only_the_playback_buffer(world, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from podgoai.record import output_ab as gui
    store, tmp = world
    make_job(store, tmp, "a", "01A", rng_signal(1, gain=2.0))
    make_job(store, tmp, "b", "01B", rng_signal(2))
    record = ol.prepare(store, slot_a="01A", slot_b="01B")
    app = QApplication.instance() or QApplication([])
    loaded, arrays, rate = gui.load_session(ol.session_path(record["session_id"]))
    measured = {k: v.copy() for k, v in arrays.items()}
    window = gui.OutputCompareWindow(loaded, arrays, rate, ol.session_path(record["session_id"]).with_suffix(".choice.json"))
    sent = []
    monkeypatch.setattr(window._player, "set_buffers", lambda a, b, r: sent.append((a, b)))
    window._mode_box.setCurrentIndex(1)
    app.processEvents()
    assert window._applied["mode"] == "normalized"
    assert window._applied["gain_b_db"] == pytest.approx(record["inputs"][0]["normalized_playback"]["gain_b_db"])
    assert "B +" in window._gain.text()
    window._start_box.setValue(1.0)
    app.processEvents()
    a, b = sent[-1]
    assert len(a) == len(b) == record["inputs"][0]["window"]["samples"]
    assert ol.segment_stats(b)["rms_dbfs"] == pytest.approx(ol.segment_stats(a)["rms_dbfs"], abs=0.01)
    assert all(np.array_equal(arrays[k], measured[k]) for k in arrays)
    window.close()
    chosen = json.loads(ol.session_path(record["session_id"]).with_suffix(".choice.json").read_text(encoding="utf-8"))
    assert chosen["playback"]["mode"] == "normalized" and chosen["playback"]["segment_start_seconds"] == 1.0

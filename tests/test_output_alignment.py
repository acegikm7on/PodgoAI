"""Per-take timing evidence, 63:37 values and offline reanalysis. Offline; no USB or audio."""
import json

import numpy as np
import pytest

from podgoai.record import output_job as out, output_levels as levels
from test_output_measurement import setup, create  # noqa: F401  (fixtures)
from test_waveform_alignment import RATE, high_gain, plucks




def test_event_report_is_output_minus_di_with_weights_and_event_count():
    dry = plucks(10, 4)
    wet = np.r_[np.zeros(1800), dry * .5][:len(dry) + RATE]  # exactly 6.02 dB down
    alignment = {'verified': True, 'lag_samples': 1800}
    report = levels.event_report(dry, wet, RATE, alignment)
    assert report['valid'] and report['direction'] == 'output_minus_di'
    assert report['attack_db'] == pytest.approx(-6.02, abs=.05)
    assert report['common_sustain_db'] == pytest.approx(-6.02, abs=.05)
    assert report['attack_common_sustain_db'] == pytest.approx(
        .63 * report['attack_db'] + .37 * report['common_sustain_db'])
    assert report['weights'] == {'attack': .63, 'common_sustain': .37}
    assert report['valid_events'] >= 10


def renders(setup, monkeypatch, lag=1700):
    """Three real-length DIs and a lagged, clipped, noisy render of each."""
    from podgoai.record import reamp
    for index, name in enumerate(("one", "two", "three")):
        setup.takes[name] = (plucks(8, 10 + index) * (.8 + .1 * index)).astype("float32")

    def render(di, rate, i, o, timings):
        timings.update(actual_stream_rate=48000, stream_opened=True, stream_closed=True)
        wet = high_gain(np.asarray(di, dtype=float), lag)
        want = len(di) + round(rate * 1.5)
        return np.r_[wet, np.zeros(want)][:want].astype("float32")
    monkeypatch.setattr(reamp, "reamp_di", render)


def test_capture_stores_alignment_beside_audio_and_reports_event_levels(setup, monkeypatch):
    renders(setup, monkeypatch)
    job, adapter = create(setup)
    result = out.run(setup.store, job, adapter)
    assert result["state"] == "completed", [(t["id"], t["error"]) for t in result["tasks"] if t["error"]]
    report = out.summary(result, setup.store)["measurement"]
    block = report["event_level"]
    assert block["valid"] and block["valid_events"] > 20 and len(block["takes"]) == 3
    assert block["alignment"]["all_verified"] and all(block["alignment"]["methods"])
    assert all(abs(row["alignment"]["lag_ms"] - 1700 / 48) < 1.5 for row in block["takes"])  # chain filter delay
    assert all(row["rms_dbfs"] is not None and row["peak_dbfs"] is not None for row in block["takes"])
    assert block["attack_common_sustain_db"] == pytest.approx(
        .63 * block["attack_db"] + .37 * block["common_sustain_db"])
    cached = next(t["result"]["cache"] for t in result["tasks"] if t["kind"] == "output_capture")
    with np.load(cached, allow_pickle=False) as archive:
        stored = json.loads(str(archive["metadata"]))["alignment"]
    assert stored["verified"] and stored["analysis_signature"] == levels.signature()


def test_unverified_take_empties_its_values_and_the_pooled_result(setup, monkeypatch):
    renders(setup, monkeypatch)
    from podgoai.record import reamp
    rng = np.random.default_rng(9)

    def unrelated(di, rate, i, o, timings):
        timings.update(actual_stream_rate=48000, stream_opened=True, stream_closed=True)
        return (rng.normal(size=len(di) + round(rate * 1.5)) * .05).astype("float32")
    monkeypatch.setattr(reamp, "reamp_di", unrelated)
    job, adapter = create(setup)
    result = out.run(setup.store, job, adapter)
    assert result["state"] == "completed"
    block = out.summary(result, setup.store)["measurement"]["event_level"]
    assert block["valid"] is False and block["attack_common_sustain_db"] is None
    assert block["attack_db"] is None and block["common_sustain_db"] is None
    assert len(block["failed_takes"]) == 3
    assert all(row["valid"] is False and row["reason"] == "signal_alignment_unverified"
               and row["alignment_reason"] for row in block["takes"])
    assert block["alignment"]["all_verified"] is False


def test_legacy_capture_is_reanalyzed_offline_from_stored_audio(setup, monkeypatch):
    renders(setup, monkeypatch)
    job, adapter = create(setup)
    done = out.run(setup.store, job, adapter)
    before = out.summary(done, setup.store)["measurement"]["event_level"]
    with setup.store.db:  # simulate a capture stored before timing evidence existed
        for t in done["tasks"]:
            if t["kind"] == "output_capture":
                legacy = {k: v for k, v in t["result"].items() if k not in ("alignment", "event_level")}
                setup.store.db.execute("UPDATE tasks SET result=? WHERE job_id=? AND id=?",
                                       (json.dumps(legacy), job, t["id"]))
    renders_before = len(setup.renders)
    again = out.reanalyze_job(setup.store, job)
    assert again["hardware_accessed"] is False and again["complete"] and len(setup.renders) == renders_before
    block = again["measurement"]["event_level"]
    assert block["valid"] and block["attack_common_sustain_db"] == pytest.approx(
        before["attack_common_sustain_db"])
    stored = out.summary(setup.store.snapshot(job), setup.store)["measurement"]["event_level"]
    assert stored["valid"] and stored["valid_events"] == before["valid_events"]
    assert any(r["id"].startswith(f"output:{job}:analysis-update:")
               for r in map(dict, setup.store.db.execute("SELECT * FROM receipts WHERE job_id=?", (job,))))


def test_reanalysis_refuses_changed_input_or_active_job(setup, monkeypatch):
    renders(setup, monkeypatch)
    job, adapter = create(setup)
    done = out.run(setup.store, job, adapter)
    capture = next(t["result"] for t in done["tasks"] if t["kind"] == "output_capture")
    setup.takes["one"] = setup.takes["one"] * .9
    with pytest.raises(RuntimeError, match="input changed"):
        out.reanalyze_capture(capture)
    with setup.store.db:
        setup.store.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job,))
    with pytest.raises(RuntimeError, match="active"):
        out.reanalyze_job(setup.store, job)

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import iirpeak, lfilter

from podgoai.analyze import compare_same_di
from podgoai.analyze.relations import FEATURES_VERSION, analyze_ab, analyze_io, analyze_single

RATE = 48000


def di_phrase(seed=1, count=12):
    rng = np.random.default_rng(seed)
    n = int(0.4 * RATE)
    t = np.arange(n) / RATE
    return np.concatenate([np.concatenate([rng.normal(0, 0.1, n) * np.exp(-t * 6), np.zeros(int(0.05 * RATE))])
                           for _ in range(count)])


def render(di, seed, peak_gain=0.0, delay=0):
    out = np.tanh(3 * di) * 0.5
    if peak_gain:
        b, a = iirpeak(2000, 4, RATE)
        out = out + peak_gain * lfilter(b, a, out)
    out = np.concatenate([np.zeros(delay), out, np.zeros(int(1.5 * RATE))])
    return out + np.random.default_rng(seed).normal(0, 1e-4, out.size)


def test_single_reports_every_feature_and_version():
    result = analyze_single(render(di_phrase(), 1), RATE)
    assert result["features_version"] == FEATURES_VERSION and result["relation"] == "single"
    for key in ("level_distribution", "segment_spectra", "resonance_peaks", "event_levels", "envelope", "noise"):
        assert result[key]["valid"], key
    json.dumps(result, allow_nan=False)


def test_io_removes_verified_delay_and_measures_gain():
    di = di_phrase()
    result = analyze_io(di, render(di, 1, delay=240), RATE)
    assert result["alignment"]["verified"] and result["alignment"]["shift_samples"] == 240
    change = result["level_change_output_minus_di"]
    assert change["valid"] and change["p50_dbfs"] > 0
    assert result["segment_output_minus_di"]["valid"]
    assert result["transfer"]["valid"]
    json.dumps(result, allow_nan=False)


def test_io_level_change_uses_di_windows():
    di = np.concatenate([di_phrase(), np.zeros(2 * RATE)])
    out = 2 * di + np.concatenate([np.zeros(di.size - 2 * RATE), np.random.default_rng(8).normal(0, 3e-3, 2 * RATE)])
    change = analyze_io(di, out, RATE)["level_change_output_minus_di"]
    assert change["valid"] and change["windows"] == "di_active"
    for key in ("p10_dbfs", "p50_dbfs", "p90_dbfs"):
        assert change[key] == pytest.approx(6.02, abs=0.02)
    assert change["dynamic_range_db"] == pytest.approx(0, abs=0.02)


def test_ab_pure_level_change_on_common_windows():
    di = di_phrase()
    a = render(di, 1)
    b = a * 10 ** (-1 / 20)
    levels = analyze_ab(a, b, RATE)["level_distribution"]
    assert levels["common_windows"] == "a_active"
    assert levels["b_minus_a"]["p50_dbfs"] == pytest.approx(-1, abs=0.01)
    assert levels["b_minus_a"]["dynamic_range_db"] == pytest.approx(0, abs=0.01)


def test_io_unaligned_output_invalidates_di_relative_sections():
    di = di_phrase()
    noise = np.random.default_rng(9).normal(0, 0.1, di.size + RATE)
    result = analyze_io(di, noise, RATE)
    assert not result["alignment"]["verified"]
    assert result["level_change_output_minus_di"]["reason"] == "signal_alignment_unverified"
    assert result["segment_output_minus_di"]["reason"] == "signal_alignment_unverified"
    assert result["transfer"]["valid"] is False
    assert result["output"]["level_distribution"]["valid"]


def test_ab_with_repeat_marks_significant_change():
    di = di_phrase()
    result = analyze_ab(render(di, 1), render(di, 3, peak_gain=0.12), RATE, di=di, repeat_a=render(di, 2))
    assert result["alignment"]["di_verified"] and result["high_res"]["frame_reference"] == "di"
    assert result["significance"]["exceeds_repeat_noise"] is True
    assert result["significance"]["octave_10_exceeds"]["2000_hz"] is True
    json.dumps(result, allow_nan=False)


def test_late_repeat_does_not_change_the_ab_analysis():
    di = di_phrase()
    a, b = render(di, 1), render(di, 3, peak_gain=0.12)
    plain = analyze_ab(a, b, RATE, di=di)
    result = analyze_ab(a, b, RATE, di=di, repeat_a=render(di, 2, delay=480))
    assert result["alignment"] == plain["alignment"] and result["alignment"]["di_verified"]
    assert "strength_response" in result and "separation" in result
    assert result["strength_response"] == plain["strength_response"]
    aa = result["repeatability"]
    assert aa["di_verified"] is False and aa["segment"] is None and not aa["null"]["valid"]
    sig = result["significance"]
    assert sig["null_exceeds"] is None and "segment_exceeds" not in sig
    assert sig["octave_10_exceeds"]["2000_hz"] is True


def test_repeat_missing_an_input_keeps_every_ab_input(tmp_path, monkeypatch):
    import podgoai.record.relation_analysis as ra
    di = di_phrase(count=8)
    renders = {("a", "metal"): render(di, 1), ("b", "metal"): render(di, 3, peak_gain=0.12),
               ("r", "metal"): render(di, 2), ("a", "latin"): render(di, 4), ("b", "latin"): render(di, 5)}
    takes = ["metal", "latin"]
    jobs = {j: {"id": j, "definition": {"external_token": "rig", "takes": takes}} for j in "abr"}

    def inputs(job, take, unavailable):
        return [{"take": name, "di": di, "output": renders[(job["id"], name)],
                 "capture": {"input_id": name, "identity": {"key": "setting-a" if job["id"] != "b" else "setting-b",
                                                           "output_sha256": job["id"] + name}}}
                for name in takes if (job["id"], name) in renders]

    monkeypatch.setattr(ra, "_measured_job", lambda store, job_id: jobs[job_id])
    monkeypatch.setattr(ra, "_job_inputs", inputs)
    monkeypatch.setattr(ra, "_body", lambda pair, full=False: (pair["output"], True))
    monkeypatch.setattr(ra, "_capture_identity", lambda capture: capture["identity"])
    out = ra.analyze_relation("ab", job_id="a", job_b="b", repeat_job="r", store_path=tmp_path / "jobs.db")
    rows = {row["take"]: row for row in out["inputs"]}
    assert set(rows) == {"metal", "latin"} and out["repeat_missing_inputs"] == ["latin"]
    assert rows["metal"]["repeat_check"]["valid"]
    assert rows["metal"]["result"]["significance"]["exceeds_repeat_noise"] is not None
    assert rows["latin"]["repeat_check"]["reason"] == "repeat_input_missing"
    assert rows["latin"]["result"]["significance"]["reason"] == "repeat_rejected: repeat_input_missing"
    assert "strength_response" in rows["latin"]["result"]


def test_ab_misaligned_outputs_are_invalid_not_estimated():
    di = di_phrase()
    result = analyze_ab(render(di, 1, delay=480), render(di, 3), RATE, di=di)
    assert not result["alignment"]["di_verified"]
    assert not result["null"]["valid"] and result["null"]["reason"] in ("low_correlation", "lag_at_search_limit")
    assert result["segment"]["reason"] == "signal_alignment_unverified"
    assert result["significance"]["exceeds_repeat_noise"] is None


def test_ab_null_test_needs_only_ab_alignment():
    di = di_phrase()
    a, b = render(di, 1, delay=480), render(di, 3, peak_gain=0.12, delay=480)
    result = analyze_ab(a, b, RATE, di=di, repeat_a=render(di, 2, delay=480))
    assert not result["alignment"]["di_verified"]
    assert result["null"]["valid"] and abs(result["null"]["lag_samples"]) < 0.1
    assert result["high_res"]["frame_reference"] == "a"
    assert result["segment"]["reason"] == "signal_alignment_unverified"
    assert result["repeatability"]["segment"] is None
    assert result["significance"]["null_exceeds"] is True


def test_stored_take_is_analyzed_offline(tmp_path, monkeypatch):
    from podgoai.record.relation_analysis import RelationError, analyze_relation
    from podgoai.record.takes import store_take
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path / "takes"))
    di = di_phrase(count=6)
    audio = np.stack([di, render(di, 1)[:di.size]], axis=1).astype(np.float32)
    take = store_take(audio, RATE, device="test", di_channel=1, tone_channel=2)["id"]
    single = analyze_relation("single", take_id=take, channel="di")
    assert single["source"] == {"take_id": take, "channel": "di"}
    assert single["result"]["level_distribution"]["valid"]
    io = analyze_relation("io", take_id=take)
    assert io["result"]["alignment"]["verified"]
    with pytest.raises(RelationError, match="relation must be"):
        analyze_relation("other", take_id=take)
    with pytest.raises(RelationError, match="channel"):
        analyze_relation("single", take_id=take, channel="left")
    with pytest.raises(RelationError, match="take_id"):
        analyze_relation("ab")


def _capture(tmp_path, name, key, audio):
    import hashlib
    path = tmp_path / (name + ".npz")
    audio = np.asarray(audio, dtype=np.float32)
    np.savez(path, output=audio, metadata=json.dumps({"key": key, "output_sha256": hashlib.sha256(audio.tobytes()).hexdigest()}))
    return {"cache": str(path), "reused_output": False}


def test_repeat_must_be_an_independent_recording_of_a_setting(tmp_path):
    from podgoai.record.relation_analysis import repeat_check
    a_job, b_job, r_job = {"id": "a"}, {"id": "b"}, {"id": "r"}
    one, two = np.ones(10), np.full(10, 0.5)
    cap_a = _capture(tmp_path, "a", "setting-a", one)
    assert repeat_check(a_job, b_job, a_job, cap_a, cap_a)["reason"] == "repeat_is_a_or_b"
    assert repeat_check(a_job, b_job, b_job, cap_a, cap_a)["reason"] == "repeat_is_a_or_b"
    other = _capture(tmp_path, "b", "setting-b", two)
    assert repeat_check(a_job, b_job, r_job, cap_a, other)["reason"] == "repeat_setting_differs"
    reused = _capture(tmp_path, "r1", "setting-a", one)
    assert repeat_check(a_job, b_job, r_job, cap_a, reused)["reason"] == "repeat_is_same_recording"
    missing = {"cache": str(tmp_path / "none.npz")}
    assert repeat_check(a_job, b_job, r_job, cap_a, missing)["reason"] == "capture_identity_unavailable"
    good = repeat_check(a_job, b_job, r_job, cap_a, _capture(tmp_path, "r2", "setting-a", two))
    assert good["valid"] and good["same_capture_key"] and good["distinct_output"]


COMPARE_KEYS = {"measurement_version", "alignment", "attack_sustain", "tone_a", "tone_b", "note", "tone_b_minus_a"}


def test_compare_same_di_output_is_unchanged_by_relations():
    di = di_phrase(count=6)
    a, b = render(di, 1), render(di, 3, peak_gain=0.12)
    before = compare_same_di(a, b, di, RATE, include_visqol=False)
    analyze_ab(a, b, RATE, di=di)
    after = compare_same_di(a, b, di, RATE, include_visqol=False)
    assert set(before) == COMPARE_KEYS
    assert "features_version" not in before["tone_b_minus_a"]
    assert json.dumps(before, sort_keys=True, default=str) == json.dumps(after, sort_keys=True, default=str)


def test_relations_package_does_not_change_analysis_signatures(monkeypatch):
    from podgoai.record.jacobian_history import analysis_signature
    from podgoai.record.output_levels import signature
    import podgoai.analyze.relations as relations
    before = (signature(), analysis_signature())
    folder = Path(relations.__file__).parent
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes",
                        lambda self: b"changed" if self.parent == folder else original(self))
    assert (signature(), analysis_signature()) == before

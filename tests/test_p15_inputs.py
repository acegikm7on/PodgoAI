import json

import numpy as np
import pytest
from scipy.signal import butter, fftconvolve, lfilter

from podgoai.analyze.relations import test_signals as ts
from podgoai.analyze.relations import timbre

RATE = 48000
A = 10 ** (-18 / 20)


def pad(y):
    return np.concatenate([y, np.zeros(int(1.5 * RATE))])


def cubic(x):
    return x + 0.1 * x ** 3 / A ** 2


def square_law(x):
    return x + 0.1 * x ** 2 / A


def test_sine_reports_gain_and_known_harmonics():
    x = ts.generate("sine")
    linear = ts.analyze("sine", pad(0.5 * x), RATE)
    assert linear["gain_db"] == pytest.approx(-6.02, abs=0.01) and linear["thd_percent"] == pytest.approx(0, abs=0.01)
    bent = ts.analyze("sine", pad(cubic(x)), RATE)
    assert bent["harmonic_db"][2] == pytest.approx(-32.67, abs=0.05)
    assert bent["thd_percent"] == pytest.approx(100 * 0.025 / 1.075, rel=0.01)


@pytest.mark.parametrize("params", [{}, {"seconds": 2.0}, {"f1": 7000.0}])
def test_sweep_separates_harmonics_per_input_octave(params):
    x = ts.generate("sweep", params)
    odd = ts.analyze("sweep", pad(cubic(x)), RATE, params)
    even = ts.analyze("sweep", pad(square_law(x)), RATE, params)
    assert odd["harmonic_median_db"]["h3"] == pytest.approx(-32.67, abs=0.1)
    assert odd["harmonic_median_db"]["h2"] < -90
    assert even["harmonic_median_db"]["h2"] == pytest.approx(-26.02, abs=0.1)
    assert even["harmonic_median_db"]["h3"] < -90


def test_sweep_linear_response_and_latency():
    x = ts.generate("sweep")
    b, a = butter(2, 1000 / (RATE / 2))
    result = ts.analyze("sweep", pad(np.concatenate([np.zeros(48), lfilter(b, a, x)])), RATE)
    gains = result["octave_gain_db"]
    assert gains["250_hz"] == pytest.approx(0, abs=0.05) and gains["4000_hz"] == pytest.approx(-23.7, abs=0.3)
    assert gains["16000_hz"] is None
    assert result["residual_latency_ms"] == pytest.approx(1.2, abs=0.2)


def test_twotone_reports_intermodulation_only_for_a_nonlinear_chain():
    x = ts.generate("twotone")
    assert ts.analyze("twotone", pad(x), RATE)["imd_percent"] == pytest.approx(0, abs=0.01)
    bent = ts.analyze("twotone", pad(cubic(x)), RATE)
    assert bent["imd_percent"] > 1
    products = {p["label"]: p["level_db"] for p in bent["products"]}
    assert products["f2-2f1"] is not None and products["f2-2f1"] > -60


def test_burst_finds_an_echo_and_lead_noise_measures_the_chain():
    x = ts.generate("burst")
    h = np.zeros(int(0.6 * RATE))
    h[0], h[int(0.3 * RATE)] = 1.0, 0.5
    t = np.arange(x.size) / RATE
    noise = np.random.default_rng(1).normal(0, 1e-3, x.size) + 3e-3 * np.sin(2 * np.pi * 60 * t)
    result = ts.analyze("burst", pad(fftconvolve(x, h)[:x.size] + noise), RATE)
    assert result["echoes_first_response"][0]["ms"] == pytest.approx(304, abs=3)
    assert result["echoes_first_response"][0]["level_db"] == pytest.approx(-6.0, abs=0.5)
    lead = result["lead_noise"]
    assert lead["hum"]["detected"] and lead["hum"]["mains_hz"] == 60.0
    assert lead["hiss_dbfs"] == pytest.approx(-60 + 10 * np.log10(1 / 3), abs=1.0)
    json.dumps(result, allow_nan=False)


def test_signal_parameters_are_bounded():
    with pytest.raises(ValueError, match="within"):
        ts.normalize("sine", {"freq": 30000})
    with pytest.raises(ValueError, match="does not take"):
        ts.normalize("sine", {"gain": 1})
    with pytest.raises(ValueError, match="twice"):
        ts.normalize("sweep", {"f0": 1000, "f1": 1500})
    x = ts.generate("sine", {"level_db": -6})
    assert np.max(np.abs(x)) == pytest.approx(10 ** (-6 / 20), rel=1e-4)
    assert not np.any(x[:int(ts.LEAD_S * RATE)])


def test_virtual_references_are_canonical():
    from podgoai.record.virtual_di import canonical, is_virtual, parse
    assert canonical("abc@gain=-6.0,start=1.2500") == "abc@start=1.25,gain=-6"
    assert canonical("abc@gain=0") == "abc"
    assert canonical("abc") == "abc" and not is_virtual("abc")
    assert canonical("signal:sine@freq=440") == "signal:sine@freq=440,level_db=-18,seconds=3"
    assert parse("abc@end=2")["end"] == 2.0
    for bad, message in (("abc@pan=1", "does not take"), ("abc@start=1,end=1.1", "at least"),
                         ("abc@gain=20", "gain"), ("@gain=1", "take_id"), ("abc@gain=1,gain=2", "twice")):
        with pytest.raises(ValueError, match=message):
            parse(bad)


@pytest.fixture
def stored_take(tmp_path, monkeypatch):
    from podgoai.record.takes import store_take
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path / "takes"))
    t = np.arange(3 * RATE) / RATE
    di = 0.3 * np.sin(2 * np.pi * 220 * t) * np.exp(-t)
    audio = np.stack([di, di], axis=1).astype(np.float32)
    meta = store_take(audio, RATE, device="test", di_channel=1, tone_channel=2, presets=[{"slot_label": "COMMON"}])
    return meta["id"]


def test_virtual_take_is_generated_in_memory(stored_take):
    from podgoai.record.ab_capture import load_di
    from podgoai.record.output_job import load_input
    from podgoai.record.takes import take_presets
    _, parent, _ = load_di(stored_take)
    take, cut, rate = load_di(f"{stored_take}@start=1,end=2,gain=-6")
    assert rate == RATE and cut.size == RATE and take["id"] == f"{stored_take}@start=1,end=2,gain=-6"
    middle = slice(RATE // 2 - 10, RATE // 2 + 10)
    assert np.allclose(cut[middle], parent[RATE:2 * RATE][middle] * 10 ** (-6 / 20), atol=1e-6)
    assert cut[0] == 0.0
    assert take_presets(take["id"]) == take_presets(stored_take)
    ids = {load_input(r)[2] for r in (stored_take, f"{stored_take}@gain=-6", f"{stored_take}@gain=-6.0")}
    assert len(ids) == 2
    with pytest.raises(ValueError, match="clips"):
        load_di(f"{stored_take}@gain=12")
    with pytest.raises(ValueError, match="outside"):
        load_di(f"{stored_take}@start=5,end=6")
    assert take_presets("signal:sine")[0]["slot_label"] == "COMMON"


def test_repeat_noise_records_each_pair_once(tmp_path, monkeypatch):
    from podgoai.record import repeat_noise
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path / "takes"))
    aa = {"high_res": {"valid": True, "octave_10_delta_db": {"125_hz": 0.1, "1000_hz": -0.05}},
          "null": {"valid": True, "residual_to_b_db": -40.0},
          "segment": {"valid": True, "attack_level_db": 0.02, "sustain_level_db": -0.03}, "di_verified": True}
    common = dict(capture_key="k", input_id="i", take="t", jobs=["a", "r"], repeatability=aa)
    assert repeat_noise.record(sha_a="x", sha_b="y", **common)
    assert not repeat_noise.record(sha_a="y", sha_b="x", **common)
    assert repeat_noise.record(sha_a="x", sha_b="z", **{**common, "repeatability": {
        **aa, "high_res": {"valid": True, "octave_10_delta_db": {"125_hz": -0.3, "1000_hz": 0.05}}}})
    summary = repeat_noise.summary()
    assert summary["pairs"] == 2
    assert summary["octave_10_abs_db"]["125_hz"] == {"pairs": 2, "median_abs_db": 0.2, "p90_abs_db": 0.28,
                                                     "max_abs_db": 0.3}
    assert summary["null_residual_to_b_db"]["median"] == -40.0
    assert repeat_noise.summary(take="other")["pairs"] == 0


def _fake_jobs(monkeypatch, renders, jobs, keys):
    import podgoai.record.relation_analysis as ra

    def inputs(job, take, unavailable):
        return [{"take": name, "di": di, "output": out,
                 "capture": {"input_id": name, "identity": {"key": keys[job["id"]], "output_sha256": job["id"] + name}}}
                for (jid, name), (di, out) in renders.items() if jid == job["id"]]
    monkeypatch.setattr(ra, "_measured_job", lambda store, job_id: jobs[job_id])
    monkeypatch.setattr(ra, "_job_inputs", inputs)
    monkeypatch.setattr(ra, "_body", lambda pair, full=False: (pair["output"], True))
    monkeypatch.setattr(ra, "_capture_identity", lambda capture: capture["identity"])
    return ra


def test_repeat_relation_records_only_independent_same_setting_pairs(tmp_path, monkeypatch):
    from podgoai.record import repeat_noise
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path / "takes"))
    rng = np.random.default_rng(2)
    di = np.concatenate([0.1 * rng.normal(0, 1, RATE) * np.exp(-np.arange(RATE) / 8000), np.zeros(RATE // 2)] * 6)
    render = lambda seed: np.concatenate([np.tanh(3 * di) * 0.5, np.zeros(int(1.5 * RATE))]) + \
        np.random.default_rng(seed).normal(0, 1e-4, di.size + int(1.5 * RATE))
    jobs = {j: {"id": j, "definition": {"external_token": "rig", "takes": ["latin"]}} for j in ("a", "r", "x")}
    ra = _fake_jobs(monkeypatch, {("a", "latin"): (di, render(1)), ("r", "latin"): (di, render(2)),
                                  ("x", "latin"): (di, render(3))}, jobs, {"a": "k1", "r": "k1", "x": "k2"})
    good = ra.analyze_relation("repeat", job_id="a", repeat_job="r", store_path=tmp_path / "jobs.db")
    row = good["inputs"][0]
    assert row["repeat_check"]["valid"] and row["repeat_noise_recorded"] is True
    assert row["repeatability"]["di_verified"] and row["repeatability"]["null"]["valid"]
    other = ra.analyze_relation("repeat", job_id="a", repeat_job="x", store_path=tmp_path / "jobs.db")
    assert other["inputs"][0]["repeat_check"]["reason"] == "repeat_setting_differs"
    assert "repeatability" not in other["inputs"][0]
    assert repeat_noise.summary()["pairs"] == 1


def test_signal_relation_analyses_test_signal_inputs(tmp_path, monkeypatch):
    ref = "signal:sine@freq=1000,level_db=-18,seconds=3"
    x = ts.generate("sine")
    jobs = {"s": {"id": "s", "definition": {"external_token": "rig", "takes": [ref, "plain"]}}}
    ra = _fake_jobs(monkeypatch, {("s", ref): (x, pad(cubic(x))), ("s", "plain"): (x, pad(x))}, jobs, {"s": "k"})
    out = ra.analyze_relation("signal", job_id="s", store_path=tmp_path / "jobs.db")
    rows = {r["take"]: r["result"] for r in out["inputs"]}
    assert rows[ref]["signal"] == "sine" and rows[ref]["harmonic_db"][2] == pytest.approx(-32.67, abs=0.05)
    assert rows["plain"]["reason"] == "not_a_test_signal"


needs_librosa = pytest.mark.skipif(timbre._librosa() is None, reason="analysis extra not installed")


@needs_librosa
def test_segment_selection_reports_support_and_reasons():
    from podgoai.analyze.relations.segments import select_segments
    rng = np.random.default_rng(4)
    t = np.arange(int(0.8 * RATE)) / RATE
    notes = [a * np.sin(2 * np.pi * f * t) * np.exp(-2 * t) for f, a in
             zip((110, 147, 196, 247, 330, 220, 165), (0.05, 0.08, 0.12, 0.2, 0.3, 0.1, 0.15))]
    gap = np.zeros(int(0.1 * RATE))
    di = np.concatenate([np.zeros(int(1.5 * RATE))] + [np.concatenate([n, gap]) for n in notes])
    di = di + rng.normal(0, 1e-4, di.size)
    result = select_segments(di, RATE)
    purposes = result["purposes"]
    assert result["single_notes_total"] == 7 and result["distinct_pitches"] == 7
    for key in ("harmonics", "fixed_resonance", "decay", "strength_fit", "separation", "hum"):
        assert purposes[key]["supported"], key
    flat = select_segments(np.concatenate([np.concatenate([0.1 * n / np.max(np.abs(n)), gap]) for n in notes]), RATE)
    assert flat["purposes"]["strength_fit"]["reason"] == "strength_range_below_6_db"
    assert flat["purposes"]["hum"]["reason"] == "no_quiet_run_long_enough"
    json.dumps(result, allow_nan=False)

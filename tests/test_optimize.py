"""Local Tone/Level search stays inside one job and puts the knobs back on failure."""

import numpy as np
import pytest

from podgoai.record.clips import ClipSplitError, select_short_pair
from podgoai.record.optimize import (
    check_chain,
    execute_optimize,
    mark_interrupted_jobs,
    read_job,
    search_tone_level,
    write_job,
)


def _block(slot, model, enabled, params, model_id=1):
    return {
        "slot": slot,
        "empty": False,
        "model": model,
        "model_id": model_id,
        "enabled": enabled,
        "params": params,
    }


def _side(name, scream_on, gain=0.1, tone=0.5, level=0.5, extra=None):
    chain = [
        _block(1, "HD2_DistScream808Mono", scream_on, {
            "Gain": gain, "Tone": tone, "Level": level,
        }, 93),
        _block(4, "HD2_FXLoopMono1", True, {"Send": 0.0, "Return": 0.0, "Mix": 1.0}, 119),
    ]
    if extra:
        chain.append(extra)
    return {"name": name, "snapshot": 1 if scream_on else 0, "chain": chain}


def test_short_windows_keep_an_ordinary_and_a_loud_phrase():
    rate = 1000
    quiet = np.full(rate * 4, 0.05, dtype=np.float32)
    gap = np.zeros(rate * 4, dtype=np.float32)
    loud = np.full(rate * 4, 0.25, dtype=np.float32)
    pair = select_short_pair([
        {"take_id": "take", "di": np.concatenate([quiet, gap, loud]), "samplerate": rate},
    ])
    assert pair["typical"]["rms"] < pair["strong"]["rms"]
    assert pair["strong"]["rms"] / pair["typical"]["rms"] >= 1.5
    assert pair["typical"]["end"] <= pair["strong"]["start"]


def test_similar_windows_stop_before_a_search():
    rate = 1000
    audio = np.full(rate * 10, 0.1, dtype=np.float32)
    with pytest.raises(ClipSplitError, match="similar"):
        select_short_pair([{"take_id": "take", "di": audio, "samplerate": rate}])


def test_chain_checks_refuse_the_target_and_a_second_screamer():
    good_a = _side("WIP 01A level-check", False)
    good_b = _side("WIP 01A level-check", True)
    assert check_chain(good_a, good_b, 0.1) is None
    assert "WIP" in check_chain(_side("Example Preset", False), _side("Example Preset", True), 0.1)
    loud = _side("WIP 01A level-check", True, gain=0.2)
    assert "Gain" in check_chain(good_a, loud, 0.1)
    extra = _block(2, "HD2_DistScream808Mono", False, {"Gain": 0.1, "Tone": 0.5, "Level": 0.5}, 93)
    assert "exactly one" in check_chain(
        _side("WIP 01A level-check", False, extra=extra),
        _side("WIP 01A level-check", True, extra=extra),
        0.1,
    )
    assert "explicitly" in check_chain(good_a, good_b, None)


class Pedal:
    def __init__(self, name="WIP 01A level-check"):
        self.name = name
        self.snap = 0
        self.tone = 0.5
        self.level = 0.5
        self.gain = 0.1
        self.input = "Guitar"
        self.writes = []

    def status(self):
        return _side(self.name, self.snap == 1, self.gain, self.tone, self.level) | {
            "snapshot": self.snap,
        }

    def set_snapshot(self, index):
        self.snap = int(index)

    def set_param(self, slot, name, value):
        self.writes.append((slot, name, float(value)))
        if name == "Tone":
            self.tone = float(value)
        elif name == "Level":
            self.level = float(value)
        elif name == "Gain":
            self.gain = float(value)

    def read_input_source(self):
        return {"source": self.input}

    def set_input_source(self, source):
        self.input = source

    def read_input_source(self):
        return {"source": self.input}


def _bundle():
    class Session:
        samplerate = 1000

    class Bundle:
        session = Session()
        rate = 1000
        snapshot = 0
        source = "Guitar"

        def __init__(self):
            self.closed = False

    return Bundle()


def _audio():
    rate = 1000
    quiet = np.full(rate * 4, 0.05, dtype=np.float32)
    gap = np.zeros(rate * 4, dtype=np.float32)
    loud = np.full(rate * 4, 0.30, dtype=np.float32)
    di = np.concatenate([quiet, gap, loud])
    return [{"take_id": "take-1", "di": di, "samplerate": rate}]


def test_a_failed_full_check_restores_the_starting_knobs():
    pedal = Pedal()
    bundle = _bundle()
    closed = []

    def measure(_pedal, _di, _rate, take_id, *_args, **_kwargs):
        if ":typical:" in take_id or ":strong:" in take_id:
            rms = 0.0 + (pedal.level - 0.4) * 5.0
        else:
            rms = 2.0
        return {
            "ok": True,
            "reused_b": False,
            "tone_b_minus_a": {
                "active_rms_db": rms,
                "shape_distance": 0.2,
                "clip_samples_b": 0,
                "bands": {},
            },
            "timings": {},
        }

    result = execute_optimize(
        pedal,
        _audio(),
        fixed_gain=0.1,
        opener=lambda _pedal: bundle,
        closer=lambda item: closed.append(item),
        measure=measure,
        budgets={"max_parameter_evaluations": 12, "max_new_b_renders": 24, "max_iterations": 12},
        strategy="tone_level",
    )
    assert result["passed"] is False
    assert result["state"] == "completed"
    assert pedal.tone == pytest.approx(0.5)
    assert pedal.level == pytest.approx(0.5)
    assert closed == [bundle]


def test_a_passed_full_check_keeps_the_winning_level():
    pedal = Pedal()

    def measure(_pedal, _di, _rate, take_id, *_args, **_kwargs):
        rms = 0.0 + (pedal.level - 0.4) * 5.0
        return {
            "ok": True,
            "reused_b": False,
            "tone_b_minus_a": {
                "active_rms_db": rms,
                "shape_distance": abs(pedal.tone - 0.5),
                "clip_samples_b": 0,
                "bands": {},
            },
            "timings": {},
        }

    result = execute_optimize(
        pedal,
        _audio(),
        fixed_gain=0.1,
        opener=lambda _pedal: _bundle(),
        closer=lambda _item: None,
        measure=measure,
        strategy="tone_level",
    )
    assert result["passed"] is True
    assert result["assessment"]["listening_required"] is True
    assert result["assessment"]["bands_unit"] == "energy_fraction_difference_not_db"
    assert len(result["assessment"]["diagnostics"]) >= 3
    assert pedal.level == pytest.approx(result["kept"]["level"])
    assert abs(pedal.level - 0.4) < 0.2
    trial = result["trials"][0]
    assert trial["context"]["external_token"] == ""
    assert trial["context"]["fixed_gain"] == pytest.approx(0.1)
    assert "active_rms_db" in trial["measurements"]["clips"][0]
    assert trial["target"]["active_rms_db"] == pytest.approx(0.0)


def test_the_line_strategy_probes_the_same_points():
    calls = []

    def probe(tone, level):
        calls.append((round(tone, 2), round(level, 2)))
        rms = 0.0 + (level - 0.4) * 5.0
        return {
            "new_b_renders": 1,
            "clips": [
                {"id": "strong", "role": "strong", "active_rms_db": rms, "shape_distance": 0.2, "clip_samples": 0},
                {"id": "typical", "role": "typical", "active_rms_db": rms, "shape_distance": 0.2, "clip_samples": 0},
            ],
        }

    found = search_tone_level(0.5, 0.5, probe, {})
    assert calls == [
        (0.5, 0.5), (0.5, 0.65), (0.5, 0.4),
        (0.6, 0.5), (0.6, 0.65), (0.6, 0.4),
        (0.4, 0.5), (0.4, 0.65), (0.4, 0.4),
    ]
    assert found["parameter_evaluations"] == 3
    assert found["iterations"] == 3
    trial = found["trials"][0]
    assert trial["parameters"] == {"tone": 0.5, "level": 0.4}
    assert trial["measurements"]["clips"][0]["active_rms_db"] == pytest.approx(0.0)
    assert trial["loss"] == pytest.approx(0.2)


def test_a_guess_that_was_already_measured_is_not_probed_again():
    calls = []

    def probe(tone, level):
        calls.append((round(tone, 2), round(level, 2)))
        rms = 0.0 + (level - 0.5) * 5.0
        return {
            "new_b_renders": 1,
            "clips": [
                {"id": "strong", "role": "strong", "active_rms_db": rms, "shape_distance": 0.1, "clip_samples": 0},
            ],
        }

    found = search_tone_level(0.5, 0.5, probe, {"max_iterations": 1})
    assert calls == [(0.5, 0.5), (0.5, 0.65)]
    assert found["best"]["level"] == pytest.approx(0.5)
    assert found["new_b_renders"] == 2
    assert found["parameter_evaluations"] == 1


def test_full_takes_use_the_same_objective():
    from podgoai.record.optimize import LevelShapeObjective, full_passes

    clips = [
        {"id": "take", "active_rms_db": 0.0, "shape_distance": 0.2, "clip_samples": 0},
    ]
    verdict = LevelShapeObjective().evaluate({"clips": clips})
    assert full_passes(clips) is True
    assert verdict["feasible"] is True
    assert verdict["loss"] == pytest.approx(0.2)
    clips[0]["active_rms_db"] = 2.0
    assert full_passes(clips) is False
    assert LevelShapeObjective().evaluate({"clips": clips})["feasible"] is False


def test_the_engine_runs_a_strategy_that_is_not_tone_and_level():
    from podgoai.record.engine import Budget, History, OptimizationEngine, Step
    from podgoai.record.optimize import LevelShapeObjective

    class OnePoint:
        def __init__(self):
            self.done = False

        def suggest(self, budget):
            if self.done or budget.stopped():
                return None
            self.done = True
            return Step(
                {"drive": 0.2},
                measure=True,
                ranked=True,
                starts_iteration=True,
            )

        def observe(self, step, metrics):
            return None

    class Measure:
        def evaluate(self, parameters):
            assert parameters == {"drive": 0.2}
            return {
                "new_b_renders": 1,
                "clips": [
                    {"id": "only", "active_rms_db": -0.4, "shape_distance": 0.3, "clip_samples": 0},
                ],
            }

    history = History()
    budget = Budget({"max_parameter_evaluations": 2, "max_new_b_renders": 2, "max_iterations": 2})
    OptimizationEngine().run(
        OnePoint(),
        Measure(),
        LevelShapeObjective(),
        history,
        budget,
        {"loss": "worst_shape_distance"},
        {"external_token": "tonex-v2"},
    )
    trial = history.trials[0]
    assert trial["parameters"] == {"drive": 0.2}
    assert trial["context"]["external_token"] == "tonex-v2"
    assert trial["measurements"]["clips"][0]["shape_distance"] == pytest.approx(0.3)
    assert trial["feasible"] is True
    assert budget.iterations == 1


def test_search_stops_at_the_render_budget():
    calls = []

    def probe(tone, level):
        calls.append((tone, level))
        return {
            "new_b_renders": 1,
            "clips": [
                {"id": "strong", "role": "strong", "active_rms_db": -0.2, "shape_distance": 0.4, "clip_samples": 0},
                {"id": "typical", "role": "typical", "active_rms_db": -0.2, "shape_distance": 0.3, "clip_samples": 0},
            ],
        }

    found = search_tone_level(0.5, 0.5, probe, {
        "max_parameter_evaluations": 12,
        "max_new_b_renders": 3,
        "max_iterations": 12,
    })
    assert len(calls) <= 3
    assert found["new_b_renders"] <= 3
    assert found["iterations"] <= 12


def test_silent_output_stops_at_first_measurement_and_restores_knobs():
    pedal = Pedal()
    calls = []
    closed = []
    bundle = _bundle()

    def silent(*args, **kwargs):
        calls.append(True)
        return {"ok": True, "tone_b_minus_a": {"active_rms_db": None, "shape_distance": None}}

    result = execute_optimize(pedal, _audio(), fixed_gain=0.1, opener=lambda p: bundle,
                              closer=closed.append, measure=silent)
    assert result["state"] == "failed"
    assert "no valid output" in result["error"]
    assert len(calls) == 1
    assert pedal.tone == pytest.approx(0.5)
    assert pedal.level == pytest.approx(0.5)
    assert closed == [bundle]


def test_missing_fixed_gain_stops_before_device_access():
    class ForbiddenPedal:
        def status(self):
            pytest.fail("missing fixed_gain must be rejected before device access")

    result = execute_optimize(ForbiddenPedal(), [])
    assert result["state"] == "failed"
    assert "explicitly" in result["error"]


def test_isolated_session_keeps_audio_unopened_and_restores_route(monkeypatch):
    from podgoai.record import ab_capture

    def forbidden(*args, **kwargs):
        pytest.fail("persistent stream must not open")

    monkeypatch.setattr(ab_capture, "ReampSession", forbidden)
    pedal = Pedal()
    bundle = ab_capture.open_isolated_reamp_session(pedal)
    assert bundle.session is None
    assert bundle.rate == 48000
    pedal.set_snapshot(1)
    pedal.set_input_source("USB 3/4")
    ab_capture.close_reamp_session(bundle)
    assert pedal.snap == 0
    assert pedal.input == "Guitar"


def test_a_running_job_file_is_marked_interrupted(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    write_job("job1", {"state": "running", "initial": {"tone": 0.5}, "last": {"tone": 0.6}})
    assert mark_interrupted_jobs() == ["job1"]
    assert read_job("job1")["state"] == "interrupted"
    assert not (tmp_path / "ab" / "jobs" / "job1.tmp").exists()

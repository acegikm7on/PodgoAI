import pytest
from podgoai.record.resume import ProbeCheckpoint
from podgoai.record import ab_capture as ab
from podgoai.record.optimize import execute_optimize
from test_optimize import Pedal, _audio, _bundle


def test_checkpoint_survives_reload_and_invalidates_context(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    c = ProbeCheckpoint({"audio": "hash1", "external_token": "v1"})
    c.put(.5, .3, {"clips": [{"id": "x"}], "new_b_renders": 1})
    got = ProbeCheckpoint(c.data["context"]).get(.5, .3)
    assert got["new_b_renders"] == 0
    assert got["clips"][0]["reused_b"]
    assert ProbeCheckpoint({"audio": "hash2", "external_token": "v1"}).get(.5, .3) is None
    assert ProbeCheckpoint({"audio": "hash1", "external_token": "v2"}).get(.5, .3) is None


def test_interrupted_search_replays_verified_points_without_knob_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    calls = []
    fail_once = [True]
    def measure(pedal, *args, **kwargs):
        calls.append((pedal.tone, pedal.level))
        if pedal.level > .51 and fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("interrupted")
        return {"ok": True, "reused_b": False, "tone_b_minus_a": {
            "active_rms_db": 2.0, "shape_distance": .2, "shape_delta": [.2]*10,
            "clip_samples_b": 0, "bands": {}}, "timings": {}}
    opens = []
    monkeypatch.setattr(ab, "measure_pair", measure)
    monkeypatch.setattr(ab, "_with_reamp", lambda pedal, di, rate, body: body(di, rate, {}, {}))
    monkeypatch.setattr(ab, "open_isolated_reamp_session", lambda p: opens.append(True) or _bundle())
    monkeypatch.setattr(ab, "close_reamp_session", lambda b: (p.set_snapshot(b.snapshot),p.set_input_source(b.source)))
    p = Pedal()
    first = execute_optimize(p, _audio(), fixed_gain=.1, use_short_clips=False, budgets={"max_model_updates":0})
    assert first["state"] == "failed"
    assert p.tone == pytest.approx(.5) and p.level == pytest.approx(.5)
    second = execute_optimize(p, _audio(), fixed_gain=.1, use_short_clips=False, budgets={"max_model_updates":0})
    assert second["replayed_probes"] == 2
    assert len(calls) == 4  # two persisted points, failed point, one retry
    assert second["error"] == "local_model_or_constraints_unresolved"
    open_count = len(opens)
    third = execute_optimize(p, _audio(), fixed_gain=.1, use_short_clips=False, budgets={"max_model_updates":0})
    assert third["resume_reason"] == "unchanged_completed_search"
    assert third["new_b_renders"] == 0
    assert len(calls) == 4 and len(opens) == open_count


def test_unbound_old_trials_cannot_skip_input_identity_verification(tmp_path, monkeypatch):
    from podgoai.record import trials
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setattr(trials,"find_trial",lambda *a:{"tone_b_minus_a":{"measurement_version":2}})
    calls=[]
    def measure(*a,**k):
        calls.append(True)
        return {"ok":True,"tone_b_minus_a":{"active_rms_db":2.,"shape_distance":.2,
                "shape_delta":[.2]*10,"clip_samples_b":0},"timings":{}}
    monkeypatch.setattr(ab,"measure_pair",measure)
    monkeypatch.setattr(ab,"_with_reamp",lambda pedal,di,rate,body:body(di,rate,{},{}))
    monkeypatch.setattr(ab,"open_isolated_reamp_session",lambda p:_bundle())
    monkeypatch.setattr(ab,"close_reamp_session",lambda b:(p.set_snapshot(b.snapshot),p.set_input_source(b.source)))
    p=Pedal()
    result=execute_optimize(p,_audio(),fixed_gain=.1,use_short_clips=False,budgets={"max_model_updates":0})
    assert len(calls)==3
    again=execute_optimize(p,_audio(),fixed_gain=.1,use_short_clips=False,budgets={"max_model_updates":0})
    assert again['resume_reason']=='unchanged_completed_search'
    assert len(calls)==3

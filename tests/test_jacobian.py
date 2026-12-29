"""The Jacobian step follows the signed B-minus-A slope."""

import pytest

from podgoai.record.jacobian import search_jacobian, shape_mae


def _plant(tone, level):
    shape = [0.2 + (tone - 0.5)] + [0.0]*9
    rms = 0.0 + 10.0 * (level - 0.5)
    return {
        "new_b_renders": 1,
        "clips": [{
            "id": "clip",
            "role": "typical",
            "active_rms_db": rms,
            "shape_delta": shape,
            "shape_distance": shape_mae(shape),
            "clip_samples": 0,
        }],
    }


def test_positive_slope_steps_tone_down_and_keeps_level_in_range(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    calls = []

    def probe(tone, level):
        calls.append((round(tone, 2), round(level, 2)))
        return _plant(tone, level)

    # A positive tone slope increases an already positive bin, so +0.05 makes it larger.
    louder = _plant(0.55, 0.5)["clips"][0]["shape_delta"][0]
    assert louder == pytest.approx(0.25)
    assert louder > _plant(0.5, 0.5)["clips"][0]["shape_delta"][0]

    found = search_jacobian(
        0.5,
        0.5,
        probe,
        {"max_model_updates":0},
        chain_digest="chain",
        external_token="",
        di_ids=["clip"],
    )
    assert calls == [(0.5, 0.5), (0.55, 0.5), (0.5, 0.55), (0.45, 0.5)]
    assert found["best"]["tone"] == pytest.approx(0.45)
    assert found["best"]["level"] == pytest.approx(0.5)
    assert found["reused_prior"] is False
    ranked = found["trials"][-1]
    clip = ranked["measurements"]["clips"][0]
    assert len(clip["shape_delta"]) == 10
    assert clip["active_rms_db"] == pytest.approx(0.0)
    assert found["shape_change"]["reduced"] is True
    assert found["prediction_error"]["clips"][0]["shape_mae_error"] == pytest.approx(0.0, abs=1e-6)
    assert abs(found["prediction"]["predicted"][0]["active_rms_db"] - 0.0) <= 0.5

    again = []

    def reuse_probe(tone, level):
        again.append((round(tone, 2), round(level, 2)))
        return _plant(tone, level)

    reused = search_jacobian(
        0.5,
        0.5,
        reuse_probe,
        {"max_model_updates":0},
        chain_digest="chain",
        external_token="",
        di_ids=["clip"],
    )
    assert again == [(0.5, 0.5), (0.45, 0.5)]
    assert reused["reused_prior"] is True

    other = []
    search_jacobian(
        0.5,
        0.5,
        lambda tone, level: other.append((tone, level)) or _plant(tone, level),
        {"max_model_updates":0},
        chain_digest="chain",
        external_token="",
        di_ids=["other-di"],
    )
    assert len(other) == 4

    def loud(_tone, _level):
        row = _plant(0.5, 0.5)
        row["clips"][0]["active_rms_db"] = 2.0
        row["clips"][0]["shape_delta"] = [0.0]*10
        return row

    blocked = search_jacobian(
        0.5,
        0.5,
        loud,
        {"max_model_updates":0},
        chain_digest="loud",
        external_token="",
        di_ids=["clip"],
    )
    assert blocked["best"] is None
    assert blocked["error"] == "local_model_or_constraints_unresolved"



def test_worse_confirmed_candidate_cannot_replace_feasible_incumbent(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    def probe(tone,level):
        row=_plant(tone,level)
        if tone<.5:
            row['clips'][0]['shape_delta']=[.4]+[0.]*9
            from podgoai.record.jacobian import shape_mae
            row['clips'][0]['shape_distance']=shape_mae(row['clips'][0]['shape_delta'])
        return row
    found=search_jacobian(.5,.5,probe,{'max_model_updates':0},
                          chain_digest='protect-incumbent',external_token='',di_ids=['clip'])
    assert found['best']['tone']==.5 and found['best']['level']==.5
    assert found['termination']=='retained_baseline_no_improvement'

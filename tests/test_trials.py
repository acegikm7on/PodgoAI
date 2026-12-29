"""Level's next value is one point on the stored line."""

from podgoai.record.trials import next_level, suggest_level


def test_two_level_points_extend_to_one_value():
    assert next_level([(0.67, 1.78), (0.52, 1.17)]) == 0.23
    assert next_level([(0.67, 1.78)]) is None
    assert next_level([(0.4, 1.0), (0.4, 2.0)]) is None
    assert next_level([(0.2, 0.9), (0.5, 1.5)]) == 0.0


def test_unmeasured_take_has_no_seeded_level_suggestion(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    preset = {
        "chain": [
            {
                "slot": 1,
                "enabled": True,
                "model": "HD2_DistScream808Mono",
                "params": {"Gain": 0.1, "Tone": 0.5, "Level": 0.67},
            }
        ]
    }
    suggestion = suggest_level("unmeasured-take", preset, metric="active_rms")
    assert suggestion["suggested_level"] is None
    assert suggestion["points"] == []

"""Block differences between two presets, without USB."""

from podgoai.record.ab_capture import compact_preset
from podgoai.tone.block_copy import diff_blocks


def _snap(index: int, valid: bool, enabled: bool) -> dict:
    return {"index": index, "valid": valid, "enabled": enabled}


def _block(slot: int, model_id: int, params: dict, snapshots: list[dict]) -> dict:
    return {
        "slot": slot,
        "empty": False,
        "model_id": model_id,
        "model": "HD2_DistScream808Mono",
        "params": params,
        "snapshots": snapshots,
    }


def test_diff_reports_knobs_and_a_valid_snapshot_bypass():
    source = [
        _block(
            1,
            93,
            {"Gain": 0.1, "Level": 0.12},
            [_snap(0, True, False), _snap(1, True, True)],
        )
    ]
    dest = [
        _block(
            1,
            93,
            {"Gain": 0.1, "Level": 0.67},
            [_snap(0, True, False), _snap(1, False, False)],
        )
    ]
    assert diff_blocks(source, dest) == [
        {
            "slot": 1,
            "params": {"Level": 0.12},
            "snapshots": [{"index": 1, "valid": True, "enabled": True}],
        }
    ]


def test_diff_reports_a_slot_that_is_empty_on_only_one_side():
    source = [{"slot": 0, "empty": True}]
    dest = [_block(0, 93, {}, [])]
    assert diff_blocks(source, dest) == [{"slot": 0, "presence": "empty"}]


def test_diff_is_empty_when_the_blocks_match():
    block = _block(1, 93, {"Gain": 0.1}, [_snap(0, True, True)])
    assert diff_blocks([block], [dict(block)]) == []


def test_compact_preset_omits_knobs_on_a_bypassed_block():
    compact = compact_preset(
        {
            "name": "WIP 01A",
            "snapshot": 0,
            "chain": [
                {"slot": 1, "model": "Scream", "model_id": 93, "enabled": False, "params": {"Gain": 0.1}},
                {"slot": 4, "model": "FX Loop", "model_id": 119, "enabled": True, "params": {"Mix": 1.0}},
                {"slot": 5, "empty": True},
            ],
        }
    )
    scream, loop, empty = compact["chain"]
    assert "params" not in scream
    assert scream["enabled"] is False
    assert loop["params"] == {"Mix": 1.0}
    assert empty == {"slot": 5, "empty": True}

"""Offline tests for unified comparison spec, diff-apply, verification, and gating."""

from __future__ import annotations

import copy

import pytest

from podgoai.record.comparison_spec import (
    check_measurement_drift,
    format_param_units,
    parse_comparison_spec,
    prepare_comparison,
    state_fingerprint,
    verify_comparison_state,
    verify_validation_chain,
)
from podgoai.record.experiments import DeviceAdapter


class _FakePedal:
    def __init__(self, initial_snap: int = 0):
        self.snapshot = initial_snap
        self.input_source = "Guitar"
        self.writes: list[tuple] = []
        self.switches: list[int] = []
        base_chain = [
            {"slot": 0, "empty": False, "model": "Distortion Scream 808", "model_id": 10, "enabled": False, "params": {"Gain": 0.2, "Tone": 0.5, "Level": 0.5}},
            {"slot": 1, "empty": False, "model": "Amp Tweed", "model_id": 20, "enabled": True, "params": {"Drive": 0.4}},
            {"slot": 2, "empty": False, "model": "Delay Simple", "model_id": 30, "enabled": True, "params": {"Mix": 0.3}},
            {"slot": 3, "empty": False, "model": "Reverb Plate", "model_id": 40, "enabled": True, "params": {"Mix": 0.2}},
        ]
        self.snapshots = {
            0: {
                "chain": copy.deepcopy(base_chain),
                "controllers": {
                    0: {"bypass_target": "FS1", "params": {}},
                    1: {"bypass_target": None, "params": {}},
                },
            },
            1: {
                "chain": copy.deepcopy(base_chain),
                "controllers": {
                    0: {"bypass_target": "FS1", "params": {}},
                    1: {"bypass_target": None, "params": {}},
                },
            },
        }

    def status(self) -> dict:
        snap = self.snapshots[self.snapshot]
        return {
            "ok": True,
            "setlist": 1,
            "slot": 2,
            "name": "WIP 01A test",
            "snapshot": self.snapshot,
            "input": {"@input": {"source": self.input_source, "value": 0}},
            "output": {"Level": {"value": 0.0}},
            "chain": copy.deepcopy(snap["chain"]),
            "controllers": copy.deepcopy(snap["controllers"]),
        }

    def set_snapshot(self, index: int) -> dict:
        self.snapshot = int(index)
        self.switches.append(self.snapshot)
        return {"ok": True, "snapshot": self.snapshot}

    def set_input_source(self, source: str) -> dict:
        self.input_source = source
        self.writes.append(("input_source", source))
        return {"ok": True, "source": source}

    def set_model(self, slot: int, model: str) -> dict:
        for s in self.snapshots.values():
            s["chain"][slot]["model"] = model
        self.writes.append(("set_model", slot, model))
        return {"ok": True}

    def set_bypass_many(self, slots: list[int], enabled: bool) -> dict:
        for slot in slots:
            self.snapshots[self.snapshot]["chain"][slot]["enabled"] = bool(enabled)
        self.writes.append(("set_bypass_many", self.snapshot, list(slots), bool(enabled)))
        return {"ok": True, "usb_writes": len(slots)}

    def set_param(self, slot: int, param: str, value) -> dict:
        self.snapshots[self.snapshot]["chain"][slot]["params"][param] = value
        self.writes.append(("set_param", self.snapshot, slot, param, value))
        return {"ok": True}


def _sample_spec() -> dict:
    return {
        "source_preset": {"setlist": 1, "slot": 0, "name": "01A Clean"},
        "work_slot": {"setlist": 1, "slot": 2, "name": "WIP 01A test"},
        "takes": ["take-01"],
        "snapshot_a": 0,
        "snapshot_b": 1,
        "input_source": "USB 3/4",
        "keep_blocks": [
            {"slot": 1, "model": "Amp Tweed", "enabled": False},
        ],
        "bypass_slots": [2, 3],
        "ab_diff": {
            "slot": 0,
            "model": "Distortion Scream 808",
            "a_enabled": False,
            "b_enabled": True,
            "b_params": {"Gain": 0.2, "Tone": 0.65, "Level": 0.33},
        },
        "target": {"level_match_db": 0.0},
        "external_context": {"rig_id": "laney", "revision": 1, "amp_settings": {"Master": "9 oclock"}},
    }


def test_parse_comparison_spec_digest_and_external_unverified():
    s1 = parse_comparison_spec(_sample_spec())
    s2 = parse_comparison_spec({**_sample_spec(), "notes": "ignored", "date": "2026-11-16"})
    assert s1["spec_digest"] == s2["spec_digest"]
    unverified = s1["external_context"]["unverified_external_fields"]
    assert "room_monitoring_level" in unverified
    assert "physical_amp_knobs" in unverified


def test_prepare_comparison_dry_run_and_apply_minimal_batch_and_idempotent():
    pedal = _FakePedal(initial_snap=0)
    spec = _sample_spec()

    dry = prepare_comparison(pedal, spec, dry_run=True)
    assert dry["ok"] is True
    assert dry["ready"] is False
    assert dry["usb_writes"] == 0
    assert pedal.writes == []

    applied = prepare_comparison(pedal, spec, apply=True, verify=True)
    assert applied["ok"] is True
    assert applied["ready"] is True
    assert applied["already_ready"] is False
    assert applied["verified"] is True
    assert applied["unexpected_ab_diffs"] == []
    # Verify batch bypass was used (slots [1, 2, 3] on A and B) and Gain (already 0.2) was NOT written
    batch_writes = [w for w in pedal.writes if w[0] == "set_bypass_many"]
    assert batch_writes == [
        ("set_bypass_many", 0, [1, 2, 3], False),
        ("set_bypass_many", 1, [1, 2, 3], False),
        ("set_bypass_many", 1, [0], True),
    ]
    param_writes = [w for w in pedal.writes if w[0] == "set_param"]
    assert ("set_param", 1, 0, "Gain", 0.2) not in param_writes
    assert ("set_param", 1, 0, "Tone", 0.65) in param_writes
    assert ("set_param", 1, 0, "Level", 0.33) in param_writes

    # Repeat call must be a zero-write idempotent no-op
    pedal.writes.clear()
    repeat = prepare_comparison(pedal, spec, apply=True, verify=True)
    assert repeat["ok"] is True
    assert repeat["ready"] is True
    assert repeat["already_ready"] is True
    assert repeat["usb_writes"] == 0
    assert pedal.writes == []


def test_verify_comparison_detects_unexpected_ab_diff_and_controller_mismatch():
    pedal = _FakePedal(initial_snap=0)
    spec = parse_comparison_spec(_sample_spec())
    prepare_comparison(pedal, spec, apply=True, verify=True)

    # Introduce an unapproved controller difference on snapshot B slot 1
    pedal.snapshots[1]["controllers"][1]["bypass_target"] = "FS2"
    state_a = {**pedal.status(), "snapshot": 0, "chain": pedal.snapshots[0]["chain"], "controllers": pedal.snapshots[0]["controllers"]}
    state_b = {**pedal.status(), "snapshot": 1, "chain": pedal.snapshots[1]["chain"], "controllers": pedal.snapshots[1]["controllers"]}
    ver = verify_comparison_state(state_a, state_b, spec)
    assert ver["verified"] is False
    assert any(d["scope"] == "controllers" and d["slot"] == 1 for d in ver["unexpected_ab_diffs"])


def test_experiment_runner_blocks_measurement_before_prepare_ready():
    runner = DeviceAdapter.__new__(DeviceAdapter)
    job = {"tasks": [{"id": "prepare", "kind": "prepare", "state": "pending", "result": {}}]}
    with pytest.raises(RuntimeError, match="preparation is not complete"):
        runner._require_prepared_ready(job)

    job_ready = {"tasks": [{"id": "prepare", "kind": "prepare", "state": "completed", "result": {"ready": True}}]}
    runner._require_prepared_ready(job_ready)


def test_verify_validation_chain_enables_delay_reverb_and_verifies():
    pedal = _FakePedal(initial_snap=0)
    spec = {
        **_sample_spec(),
        "validation_chain": {"enable_slots": [2, 3]},
    }
    prepare_comparison(pedal, spec, apply=True, verify=True)
    res = verify_validation_chain(pedal, spec, apply=True)
    assert res["ok"] is True
    assert res["ready"] is True
    assert res["verified"] is True
    assert pedal.snapshots[0]["chain"][2]["enabled"] is True
    assert pedal.snapshots[1]["chain"][3]["enabled"] is True


def test_measurement_drift_detection_catches_knob_change():
    pedal = _FakePedal(initial_snap=0)
    a0 = {**pedal.status(), "snapshot": 0, "chain": pedal.snapshots[0]["chain"]}
    b0 = {**pedal.status(), "snapshot": 1, "chain": pedal.snapshots[1]["chain"]}
    fp_before = state_fingerprint(a0, b0, "rig:v1")

    # Simulate user turning Gain knob mid-measurement
    pedal.snapshots[1]["chain"][0]["params"]["Gain"] = 0.45
    b1 = {**pedal.status(), "snapshot": 1, "chain": pedal.snapshots[1]["chain"]}
    fp_after = state_fingerprint(a0, b1, "rig:v1")

    drift = check_measurement_drift(fp_before, fp_after)
    assert drift["drift_detected"] is True
    assert any(d["scope"] == "chain" and d["slot"] == 0 for d in drift["details"])


def test_format_param_units_exposes_device_min_max():
    block = {
        "slot": 0,
        "empty": False,
        "model": "HD2_DistScream808Mono",
        "params": {"Gain": 0.2, "Tone": 0.5, "Level": 0.33},
    }
    units = format_param_units(block)
    assert units["Gain"]["raw"] == 0.2
    assert units["Gain"]["min"] == 0.0
    assert units["Gain"]["max"] == 1.0

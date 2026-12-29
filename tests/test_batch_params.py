"""Offline tests for PodGoControl.set_params_many and ViSQOL search separation."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from podgoai.analyze import compare_same_di
from podgoai.preset import editor, l6helix
from podgoai.tone.common import ControlError
from podgoai.tone.control import PodGoControl


def _fixture_preset():
    p = Path(__file__).parent / "fixtures/spec02_knob.bin"
    return l6helix.parse_blob(l6helix.extract_blob(p.read_bytes()))


class _FakeParamDevice:
    def __init__(self, *, fail_on_call: int | None = None):
        self.read_preset_calls = 0
        self.write_calls: list[tuple[int, int, object]] = []
        self.fail_on_call = fail_on_call
        self._preset = _fixture_preset()

    def active_preset(self):
        self.read_preset_calls += 1
        return copy.deepcopy(self._preset)

    def active_state(self):
        return SimpleNamespace(setlist=1, slot=0)

    def set_param(self, block_index: int, param_index: int, value):
        self.write_calls.append((block_index, param_index, value))
        if self.fail_on_call is not None and len(self.write_calls) == self.fail_on_call:
            return False
        ed = editor.PresetEditor(copy.deepcopy(self._preset))
        slot = ed.slot_from_block_index(block_index)
        ed.set_param(slot, param_index, value)
        self._preset = ed.preset
        return True


def _control(device) -> PodGoControl:
    ctrl = PodGoControl.__new__(PodGoControl)
    ctrl.device = device
    return ctrl


def _first_multi_param_slot(preset) -> tuple[int, list[str], list]:
    ed = editor.PresetEditor(copy.deepcopy(preset))
    for i, blk in enumerate(preset.chain):
        if blk is not None and len(blk.params) >= 2:
            names = ed._block_param_names(i)
            return i, names, list(blk.params)
    raise AssertionError("no multi-param block in fixture")


def test_set_params_many_batches_reads_and_skips_unchanged():
    dev = _FakeParamDevice()
    ctrl = _control(dev)
    slot, names, cur_vals = _first_multi_param_slot(dev._preset)
    v0 = cur_vals[0]
    v1 = 0.77 if abs(float(cur_vals[1]) - 0.77) > 0.05 else 0.33

    res = ctrl.set_params_many([
        {"slot": slot, "param": names[0], "value": v0},  # unchanged -> skipped
        {"slot": slot, "param": names[1], "value": v1},  # changed
    ])
    assert res["ok"] is True
    assert res["state"] == "verified"
    assert res["usb_writes"] == 1
    assert dev.read_preset_calls == 2
    assert len(res["unchanged"]) == 1
    assert len(res["changed"]) == 1

    # Repeat call is a zero-write no-op (only 1 initial read)
    dev.read_preset_calls = 0
    dev.write_calls.clear()
    rep = ctrl.set_params_many([
        {"slot": slot, "param": names[0], "value": v0},
        {"slot": slot, "param": names[1], "value": v1},
    ])
    assert rep["ok"] is True
    assert rep["state"] == "unchanged"
    assert rep["usb_writes"] == 0
    assert dev.read_preset_calls == 1


def test_set_params_many_validates_all_before_any_write():
    dev = _FakeParamDevice()
    ctrl = _control(dev)
    slot, names, _ = _first_multi_param_slot(dev._preset)

    with pytest.raises(ControlError):
        ctrl.set_params_many([
            {"slot": slot, "param": names[0], "value": 0.42},
            {"slot": slot, "param": "NoSuchParam", "value": 0.50},
        ])
    assert dev.write_calls == []


def test_set_params_many_stops_on_first_failure_and_reports_partial():
    dev = _FakeParamDevice(fail_on_call=1)
    ctrl = _control(dev)
    slot, names, cur_vals = _first_multi_param_slot(dev._preset)
    v0 = 0.77 if abs(float(cur_vals[0]) - 0.77) > 0.05 else 0.33
    v1 = 0.66 if abs(float(cur_vals[1]) - 0.66) > 0.05 else 0.22

    res = ctrl.set_params_many([
        {"slot": slot, "param": names[0], "value": v0},
        {"slot": slot, "param": names[1], "value": v1},
    ])
    assert res["ok"] is False
    assert res["state"] == "partial_or_uncertain"
    assert res["usb_writes"] == 1
    assert len(res["not_attempted"]) == 1


def test_compare_same_di_can_skip_visqol_during_search():
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    di = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    res = compare_same_di(di, di, di, sr, include_visqol=False)
    std = res["tone_b_minus_a"]["perceptual"]["standard"]
    assert std["loudness"]["valid"] is True
    assert std["tone_similarity"]["skipped"] is True
    assert std["complete"] is True

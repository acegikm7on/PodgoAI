"""Amp and cab removal, or replacement by another block, goes through a .pgp.

The normal model change cannot put an effect where the amp or cab sits.
The edit deletes that block in a .pgp, measures DSP without it, and loads
the replacement only when the result stays under the ceiling.
"""

from pathlib import Path

import pytest

from podgoai.preset import catalog, dsp, l6helix
from podgoai.tone.control import PodGoControl
from podgoai.preset.editor import CTL_DEF, CTLD_NUM, PresetEditor
from podgoai.preset.preset import ActiveState

CAPS = Path(__file__).parent / "fixtures"
EFFECTS_EQ = "HD2_EQSimple3BandStereo"
PRESET_EQ = "HD2_EQ_STATIC_Simple3BandStereo"
OTHER_AMP = "HD2_PreampDelSol300"



def _preset(bin_name="spec02_knob.bin"):
    blob = l6helix.extract_blob((CAPS / bin_name).read_bytes())
    return l6helix.parse_blob(blob)


def _slot(preset, category: str) -> int:
    for index, block in enumerate(preset.chain):
        if block is None:
            continue
        found = catalog.lookup(block.model_id)
        if found and catalog.display_category(found.name) == category:
            return index
    raise AssertionError(f"no {category} block")


def _preset_eq_slot(preset) -> int:
    for index, block in enumerate(preset.chain):
        if block is None:
            continue
        found = catalog.lookup(block.model_id)
        if found and catalog.eq_kind(found.name) == "preset":
            return index
    raise AssertionError("no preset EQ")


def _controller_numbers(preset) -> list[int]:
    editor = PresetEditor(preset)
    return [
        ctl[CTL_DEF][CTLD_NUM]
        for entries in editor.body.get(4) or []
        for ctl in entries or []
    ]


def _ids(preset) -> list[int | None]:
    return [None if block is None else block.model_id for block in preset.chain]


class _Pedal:
    def __init__(self, preset, setlist=1, slot=2, name="Synthetic Preset"):
        self.preset = preset
        self.state = ActiveState(setlist, slot, name)
        self.writes: list[bytes] = []
        self.saves: list[tuple] = []
        self.model_ops: list[tuple] = []

    def active_state(self):
        return self.state

    def active_preset(self):
        return self.preset

    def list_setlists(self):
        return ["Factory", "User"]

    def write_chain_blob(self, blob, block_index=None):
        self.writes.append(blob)
        self.preset = l6helix.parse_blob(blob)
        return True

    def save_preset(self, setlist, slot, name):
        self.saves.append((setlist, slot, name))
        self.state = ActiveState(setlist, slot, name)
        return True

    def set_model(self, block_index, wire_id):
        self.model_ops.append((block_index, wire_id))
        editor = PresetEditor(self.preset)
        slot = editor.slot_from_block_index(block_index)
        found = catalog.lookup(wire_id)
        editor.swap_model(slot, found.name)
        self.preset = editor.preset
        return True

    def change_preset(self, setlist, slot):
        self.state = ActiveState(setlist, slot, self.state.name)
        return True


def _control(preset) -> tuple[PodGoControl, _Pedal]:
    device = _Pedal(preset)
    pedal = PodGoControl()
    pedal.device = device
    pedal.midi = None
    return pedal, device


def test_prepare_replaces_cab_with_effects_eq_and_keeps_ten_slots():
    source = PresetEditor(_preset())
    cab = _slot(source.preset, "Cab")
    before = _ids(source.preset)
    document = source.prepare_fixed_block_pgp(cab, EFFECTS_EQ, "Synthetic Preset")
    assert _ids(source.preset) == before

    rebuilt, warnings = PresetEditor.from_pgp(document)
    assert warnings == []
    assert len(rebuilt.preset.chain) == 10
    blocks = document["data"]["tone"]["dsp0"]
    assert sum(1 for key in blocks if key.startswith("block")) == 10
    placed = catalog.lookup(rebuilt.preset.chain[cab].model_id)
    assert placed.name == EFFECTS_EQ
    for index, model_id in enumerate(before):
        if index == cab or model_id is None:
            continue
        found = catalog.lookup(model_id)
        if catalog.display_category(found.name) in {"Wah", "Vol", "Send/Return"}:
            assert rebuilt.preset.chain[index].model_id == model_id
        if catalog.eq_kind(found.name) == "preset":
            assert rebuilt.preset.chain[index].model_id == model_id


def test_prepare_refuses_preset_eq_volume_and_an_over_budget_effect(monkeypatch):
    source = PresetEditor(_preset())
    cab = _slot(source.preset, "Cab")
    before = _ids(source.preset)

    with pytest.raises(ValueError, match="preset EQ"):
        source.prepare_fixed_block_pgp(cab, PRESET_EQ, "Synthetic Preset")
    with pytest.raises(ValueError, match="cannot take the place"):
        source.prepare_fixed_block_pgp(cab, "HD2_VolPanVolStereo", "Synthetic Preset")
    assert _ids(source.preset) == before

    real = dsp.variable_load

    def heavy(name):
        if name == EFFECTS_EQ:
            return 1000.0
        return real(name)

    monkeypatch.setattr(dsp, "variable_load", heavy)
    with pytest.raises(ValueError, match="Not enough DSP"):
        source.prepare_fixed_block_pgp(cab, EFFECTS_EQ, "Synthetic Preset")
    assert _ids(source.preset) == before


def test_set_model_imports_an_eq_in_place_of_the_cab():
    preset = _preset()
    cab = _slot(preset, "Cab")
    pedal, device = _control(preset)
    result = pedal.set_model(cab, EFFECTS_EQ)
    assert result["saved"] is True
    assert result["model"] == EFFECTS_EQ
    assert device.model_ops == []
    assert len(device.writes) == 1
    assert device.saves == [(1, 2, "Synthetic Preset")]
    placed = catalog.lookup(device.preset.chain[cab].model_id)
    assert placed.name == EFFECTS_EQ
    assert len(device.preset.chain) == 10


def test_set_model_keeps_amp_to_amp_on_the_normal_path():
    preset = _preset()
    amp = _slot(preset, "Amp")
    pedal, device = _control(preset)
    result = pedal.set_model(amp, OTHER_AMP)
    assert "saved" not in result
    assert result["model"] == OTHER_AMP
    assert device.writes == []
    assert device.saves == []
    assert device.model_ops
    placed = catalog.lookup(device.preset.chain[amp].model_id)
    assert placed.name == OTHER_AMP


def test_clear_slot_removes_the_amp_through_pgp_and_saves():
    preset = _preset()
    amp = _slot(preset, "Amp")
    pedal, device = _control(preset)
    result = pedal.clear_slot(amp)
    assert result == {"ok": True, "slot": amp, "empty": True, "saved": True}
    assert device.saves == [(1, 2, "Synthetic Preset")]
    assert device.preset.chain[amp] is None
    assert len(device.preset.chain) == 10
    assert _slot(device.preset, "Vol") == _slot(preset, "Vol")


def test_clear_slot_removes_volume_and_exp2():
    preset = _preset()
    volume = _slot(preset, "Vol")
    assert 2 in _controller_numbers(preset)
    pedal, device = _control(preset)
    result = pedal.clear_slot(volume)
    assert result == {"ok": True, "slot": volume, "empty": True, "saved": True}
    assert device.preset.chain[volume] is None
    assert len(device.preset.chain) == 10
    numbers = _controller_numbers(device.preset)
    assert 2 not in numbers
    assert 1 in numbers


def test_set_model_replaces_wah_with_eq_and_drops_exp1():
    preset = _preset()
    wah = _slot(preset, "Wah")
    assert 1 in _controller_numbers(preset)
    pedal, device = _control(preset)
    result = pedal.set_model(wah, EFFECTS_EQ)
    assert result["saved"] is True
    assert device.model_ops == []
    placed = catalog.lookup(device.preset.chain[wah].model_id)
    assert placed.name == EFFECTS_EQ
    numbers = _controller_numbers(device.preset)
    assert 1 not in numbers
    assert 2 in numbers


def test_wah_to_wah_stays_on_the_normal_path():
    preset = _preset()
    wah = _slot(preset, "Wah")
    pedal, device = _control(preset)
    result = pedal.set_model(wah, "HD2_WahChromeStereo")
    assert "saved" not in result
    assert device.writes == []
    assert device.saves == []
    assert device.model_ops
    placed = catalog.lookup(device.preset.chain[wah].model_id)
    assert placed.name == "HD2_WahChromeStereo"


def test_clear_slot_removes_send_return():
    preset = _preset()
    loop = _slot(preset, "Send/Return")
    pedal, device = _control(preset)
    result = pedal.clear_slot(loop)
    assert result["saved"] is True
    assert device.preset.chain[loop] is None
    assert _slot(device.preset, "Vol") == _slot(preset, "Vol")
    assert _slot(device.preset, "Wah") == _slot(preset, "Wah")


def test_prepare_replaces_preset_eq_with_effects_eq():
    source = PresetEditor(_preset())
    slot = _preset_eq_slot(source.preset)
    before = _ids(source.preset)
    document = source.prepare_fixed_block_pgp(slot, EFFECTS_EQ, "Synthetic Preset")
    assert _ids(source.preset) == before
    rebuilt, warnings = PresetEditor.from_pgp(document)
    assert warnings == []
    assert len(rebuilt.preset.chain) == 10
    placed = catalog.lookup(rebuilt.preset.chain[slot].model_id)
    assert placed.name == EFFECTS_EQ


def test_preset_eq_to_preset_eq_stays_on_the_normal_path():
    preset = _preset()
    slot = _preset_eq_slot(preset)
    pedal, device = _control(preset)
    result = pedal.set_model(slot, "HD2_EQ_STATIC_CaliQStereo")
    assert "saved" not in result
    assert device.writes == []
    assert device.model_ops
    placed = catalog.lookup(device.preset.chain[slot].model_id)
    assert placed.name == "HD2_EQ_STATIC_CaliQStereo"


def test_wah_cannot_be_replaced_by_volume():
    source = PresetEditor(_preset())
    wah = _slot(source.preset, "Wah")
    before = _ids(source.preset)
    with pytest.raises(ValueError, match="cannot take the place"):
        source.prepare_fixed_block_pgp(wah, "HD2_VolPanVolStereo", "Synthetic Preset")
    assert _ids(source.preset) == before


def test_over_budget_replacement_sends_nothing(monkeypatch):
    preset = _preset()
    cab = _slot(preset, "Cab")
    pedal, device = _control(preset)
    real = dsp.variable_load

    def heavy(name):
        if name == EFFECTS_EQ:
            return 1000.0
        return real(name)

    monkeypatch.setattr(dsp, "variable_load", heavy)
    with pytest.raises(ValueError, match="Not enough DSP"):
        pedal.set_model(cab, EFFECTS_EQ)
    assert device.writes == []
    assert device.saves == []
    assert catalog.lookup(device.preset.chain[cab].model_id).name != EFFECTS_EQ

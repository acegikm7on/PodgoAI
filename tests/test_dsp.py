"""DSP ceiling and the amp/cab removal exception."""

import copy
from pathlib import Path

import pytest

from podgoai.preset import catalog, dsp, editor, l6helix

CAPS = Path(__file__).parent / "fixtures"


def _preset(bin_name="spec02_knob.bin"):
    blob = l6helix.extract_blob((CAPS / bin_name).read_bytes())
    return l6helix.parse_blob(blob)


def test_official_loads_match_the_editor_boundary():
    # Brit Plexi Nrm + stock Greenback + '63 Spring + Tape Echo + Script Phase.
    # Greenback is reserved, so it adds nothing. 57.75 * 1.7 = 98.175%.
    names = [
        "HD2_AmpBritPlexiNrm",
        "HD2_Cab4x12Greenback25",
        "HD2_Reverb63SpringStereo",
        "HD2_DL4TapeEchoStereo",
        "HD2_MM4ScriptPhase",
    ]
    raw = sum(dsp.variable_load(name) for name in names)
    assert dsp.variable_load("HD2_AmpBritPlexiNrm") == pytest.approx(20.5)
    assert dsp.variable_load("HD2_Cab4x12Greenback25") == 0
    assert dsp.variable_load("HD2_GateHardGateMono") == pytest.approx(1.5)
    assert raw == pytest.approx(57.75)
    assert raw * dsp.DISPLAY_SCALE == pytest.approx(98.175)
    assert not dsp.over_budget(raw + dsp.variable_load("HD2_GateHardGateMono"))
    assert dsp.over_budget(raw + dsp.variable_load("HD2_CompressorDeluxeCompMono"))


def test_ir_cab_costs_extra_and_a_stock_cab_does_not():
    assert dsp.variable_load("HD2_CabMicIr_4x12Greenback25") == pytest.approx(2.5)
    assert dsp.variable_load("HD2_ImpulseResponse1024Mono") > 0
    assert dsp.variable_load("HD2_WahFasselStereo") == 0
    assert dsp.variable_load("HD2_VolPanVolStereo") == 0


def test_clearing_amp_and_volume_is_allowed():
    current = _preset()
    editor_ = editor.PresetEditor(current)
    amp = next(
        index for index, block in enumerate(current.chain)
        if block is not None and block.model_id == 3
    )
    before = l6helix.parse_blob(editor_.to_blob())
    editor_.clear_slot(amp)
    dsp.assert_safe_edit(before, editor_.preset)

    editor_ = editor.PresetEditor(_preset())
    fresh = l6helix.parse_blob(editor_.to_blob())
    volume = next(
        index for index, block in enumerate(fresh.chain)
        if block is not None and block.model_id == 224
    )
    editor_.clear_slot(volume)
    dsp.assert_safe_edit(fresh, editor_.preset)


def test_a_second_amp_is_refused():
    current = _preset()
    proposed = copy.copy(current)
    proposed.chain = list(current.chain)
    amp = next(
        index for index, block in enumerate(current.chain)
        if block is not None and block.model_id == 3
    )
    empty = next(index for index, block in enumerate(current.chain) if block is None)
    proposed.chain[empty] = current.chain[amp]
    with pytest.raises(ValueError, match="one amp"):
        dsp.assert_safe_edit(current, proposed)


def test_slot_count_cannot_change():
    current = _preset()
    proposed = copy.copy(current)
    proposed.chain = list(current.chain[:-1])
    with pytest.raises(ValueError, match="10 slots"):
        dsp.assert_safe_edit(current, proposed)


def test_acoustic_sim_is_dimmed_when_the_preset_is_already_full():
    current = _preset("eq_acoustic_sim_obj22.bin")
    slot = next(
        index for index, block in enumerate(current.chain)
        if block is not None and block.model_id == 287
    )
    assert dsp.model_blocked(current, slot, "L6SPB_AcousGtrSimStereo")


def test_swap_refuses_a_model_past_the_ceiling(monkeypatch):
    blob = l6helix.extract_blob((CAPS / "spec02_knob.bin").read_bytes())
    ed = editor.PresetEditor(l6helix.parse_blob(blob))
    slot = next(
        index for index, block in enumerate(ed.preset.chain)
        if block is not None and block.model_id == 366
    )
    heavy = dict(dsp.loads())
    heavy["HD2_DL4DigDelay"] = 1000.0
    monkeypatch.setattr(dsp, "loads", lambda: heavy)
    with pytest.raises(ValueError, match="Not enough DSP"):
        ed.swap_model(slot, "HD2_DL4DigDelay")
    assert ed.preset.chain[slot].model_id == 366


def test_drive_stays_off_the_amp_slot_until_the_amp_is_removed():
    blob = l6helix.extract_blob((CAPS / "spec02_knob.bin").read_bytes())
    ed = editor.PresetEditor(l6helix.parse_blob(blob))
    amp = next(
        index for index, block in enumerate(ed.preset.chain)
        if block is not None and block.model_id == 3
    )
    with pytest.raises(ValueError, match="not compatible"):
        ed.swap_model(amp, "HD2_DistTriangleFuzzMono")
    ed.clear_slot(amp)
    ed.swap_model(amp, "HD2_DistTriangleFuzzMono")
    assert ed.preset.chain[amp].model_id == catalog.model_info(
        "HD2_DistTriangleFuzzMono"
    ).wire_id


@pytest.mark.parametrize("removed", [(5,), (6,), (5, 6)])
def test_fifth_light_effect_is_refused_even_below_dsp_ceiling(removed):
    ed = editor.PresetEditor(_preset())
    for slot in removed:
        ed.clear_slot(slot)
    for slot in (2, 3, 8, 9):
        ed.swap_model(slot, "HD2_DM4TubeDrive")
    before = l6helix.parse_blob(ed.to_blob())
    assert dsp.effect_count(before) == 4
    projected = dsp.preset_variable_load(before) + dsp.variable_load("HD2_DM4TubeDrive")
    assert not dsp.over_budget(projected)
    slot = removed[0]
    assert dsp.model_blocked(before, slot, "HD2_DM4TubeDrive")
    assert dsp.fixed_replacement_blocked(before, slot, "HD2_DM4TubeDrive")
    with pytest.raises(ValueError, match="at most 4 effects"):
        ed.swap_model(slot, "HD2_DM4TubeDrive")
    assert ed.preset.chain[slot] is None

    # Full preset import must enforce the same limit, even if caller bypassed
    # the interactive model selector.
    proposed = copy.deepcopy(before)
    proposed.chain[slot] = copy.deepcopy(before.chain[2])
    with pytest.raises(ValueError, match="at most 4 effects"):
        dsp.assert_safe_edit(before, proposed)


def test_four_effects_remain_editable_and_dedicated_eq_does_not_count():
    ed = editor.PresetEditor(_preset())
    assert dsp.effect_count(ed.preset) == 3
    ed.swap_model(9, "HD2_DM4TubeDrive")
    assert dsp.effect_count(ed.preset) == 4
    assert not dsp.model_blocked(ed.preset, 9, "HD2_DistScream808Mono")
    ed.swap_model(9, "HD2_DistScream808Mono")
    assert dsp.effect_count(ed.preset) == 4

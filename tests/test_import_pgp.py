"""Import writes the .pgp chain, then saves. Export writes the pedal preset."""

from pathlib import Path

import pytest

from podgoai.preset import l6helix
from podgoai.tone.control import PodGoControl, apply_imported_pgp, chain_model_ids
from podgoai.preset.editor import PresetEditor
from podgoai.preset.preset import ActiveState, load_pgp, save_pgp

CAPS = Path(__file__).parent / "fixtures"


def _preset(bin_name="spec02_knob.bin"):
    blob = l6helix.extract_blob((CAPS / bin_name).read_bytes())
    return l6helix.parse_blob(blob)


class _Pedal:
    def __init__(self, preset, setlist=1, slot=2, name="Synthetic Preset"):
        self.preset = preset
        self.state = ActiveState(setlist, slot, name)
        self.writes: list[bytes] = []
        self.saves: list[tuple] = []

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

    def change_preset(self, setlist, slot):
        self.state = ActiveState(setlist, slot, self.state.name)
        return True


def test_import_restores_amp_and_cab_then_saves(tmp_path):
    original = _preset()
    cleared = PresetEditor(_preset())
    amp = next(
        index for index, block in enumerate(original.chain)
        if block is not None and block.model_id == 3
    )
    cab = next(
        index for index, block in enumerate(original.chain)
        if block is not None and catalog_category(block) == "Cab"
    )
    cleared.clear_slot(amp)
    cleared.clear_slot(cab)
    path = tmp_path / "with-amp.pgp"
    save_pgp(PresetEditor(_preset()).to_pgp("Synthetic Preset"), path)

    device = _Pedal(cleared.preset)
    result = apply_imported_pgp(device, None, load_pgp(path), setlist=1, slot=2)

    assert result["saved"] is True
    assert result["name"] == "Synthetic Preset"
    assert device.saves == [(1, 2, "Synthetic Preset")]
    assert chain_model_ids(device.preset) == chain_model_ids(original)
    assert device.preset.chain[amp] is not None
    assert device.preset.chain[cab] is not None


def test_import_refuses_a_file_that_shortens_the_chain(tmp_path):
    editor = PresetEditor(_preset())
    document = editor.to_pgp("Synthetic Preset")
    del document["data"]["tone"]["dsp0"]["block0"]
    path = tmp_path / "short.pgp"
    save_pgp(document, path)
    device = _Pedal(_preset())

    with pytest.raises(ValueError, match="10 slots"):
        apply_imported_pgp(device, None, load_pgp(path), setlist=1, slot=2)
    assert device.writes == []
    assert device.saves == []


def test_cli_import_result_is_json_safe(tmp_path):
    path = tmp_path / "same.pgp"
    save_pgp(PresetEditor(_preset()).to_pgp("Synthetic Preset"), path)
    device = _Pedal(_preset())
    pedal = PodGoControl()
    pedal.device = device
    pedal.midi = None
    result = pedal.import_pgp(str(path), setlist="user", slot="01C")
    assert "preset" not in result
    assert result["ok"] is True
    assert result["slot_label"] == "01C"
    assert result["path"].endswith("same.pgp")
    assert device.saves == [(1, 2, "Synthetic Preset")]


def test_export_writes_the_active_preset(tmp_path):
    device = _Pedal(_preset(), name="Synthetic Preset")
    pedal = PodGoControl()
    pedal.device = device
    pedal.midi = None
    path = tmp_path / "out.pgp"
    result = pedal.export_pgp(str(path))
    assert result["format"] == "pgp"
    assert result["name"] == "Synthetic Preset"
    loaded = load_pgp(path)
    assert loaded["schema"] == "L6Preset"
    assert loaded["data"]["meta"]["name"] == "Synthetic Preset"


def catalog_category(block) -> str | None:
    from podgoai.preset import catalog

    found = catalog.lookup(block.model_id)
    return catalog.display_category(found.name) if found else None

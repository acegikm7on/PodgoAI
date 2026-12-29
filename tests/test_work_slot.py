"""A finished work slot is the only one replaced with New Preset."""

from podgoai.mcp import default_preset_path, format_device_list, reset_work_slot
from podgoai.record.catalog import visible_presets
from podgoai.tone.clone import parse_work_name, source_preset, validate_work_name, work_name
from podgoai.tone.common import ControlError
import pytest


def test_reset_fails_closed_without_the_reviewed_local_template(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_DEVICE_DATA", str(tmp_path / "device-data"))
    dest = tmp_path / "New Preset.pgp"
    dest.write_bytes(b"arbitrary preset data")
    calls = []

    class Pedal:
        def __init__(self, name: str, slot: int) -> None:
            self._name = name
            self._slot = slot

        def list_presets(self, setlist):
            return {"presets": [{"slot": self._slot, "name": self._name}]}

        def import_pgp(self, path, setlist, slot):
            calls.append((path, setlist, slot))
            return {"ok": True, "saved": True}

    with pytest.raises(ControlError, match="WIP"):
        reset_work_slot(Pedal("Example Preset", 0), "01A", path=dest)
    assert calls == []
    with pytest.raises(ControlError, match="does not match"):
        reset_work_slot(Pedal("WIP 01A level-check", 2), "01C", path=dest)
    assert calls == []
    assert not default_preset_path().exists()


def test_a_clone_name_keeps_the_source_and_the_test_text():
    name = work_name("01A", "level check")
    assert name == "WIP 01A level check"
    assert parse_work_name(name) == {
        "source_label": "01A",
        "subject": "level check",
    }
    assert parse_work_name("WIP 01A") == {"source_label": "01A", "subject": ""}
    with pytest.raises(ControlError, match="text"):
        work_name("01A", " ")
    with pytest.raises(ControlError, match="already"):
        work_name("01a", "level check", [name])


def test_a_new_clone_needs_test_text_and_the_open_one_can_be_saved():
    presets = [
        {"slot": 0, "name": "Example Preset"},
        {"slot": 2, "name": "WIP 01A"},
    ]
    assert validate_work_name("WIP 01A", presets, 2) == "WIP 01A"
    with pytest.raises(ControlError, match="text"):
        validate_work_name("WIP 01B", presets, 3)
    fresh = validate_work_name("WIP 01A tuning-check-decay", presets, 3)
    assert fresh == "WIP 01A tuning-check-decay"
    with pytest.raises(ControlError, match="another slot"):
        validate_work_name(fresh, presets + [{"slot": 4, "name": fresh}], 3)


def test_the_preset_list_hides_a_clone_and_a_take_inherits_the_source():
    listed = [
        {"setlist": "user", "slot": 0, "slot_label": "01A", "name": "Example Preset"},
        {"setlist": "user", "slot": 2, "slot_label": "01C", "name": "WIP 01A level-check"},
        {"setlist": "user", "slot": 3, "slot_label": "01D", "name": "New Preset"},
    ]
    shown = visible_presets(listed)
    assert [item["slot_label"] for item in shown] == ["01A"]
    assert source_preset(shown, "01A")["name"] == "Example Preset"
    assert source_preset(listed, "01C") is None


def test_an_empty_device_list_is_not_connected():
    class Device:
        product_name = "POD Go"
        product_id = 0x4247
        bus = 1
        address = 13

    empty = format_device_list([])
    assert empty["connected"] is False
    assert empty["devices"] == []
    listed = format_device_list([Device()])
    assert listed["connected"] is True
    assert listed["devices"][0]["bus"] == 1

"""Snapshot name, LED color, and settings copy live in the preset blob."""

from pathlib import Path

import pytest

from podgoai.preset import editor, l6helix
from podgoai.tone.control import parse_color

CAPS = Path(__file__).parent / "fixtures"


def _editor() -> editor.PresetEditor:
    blob = l6helix.extract_blob((CAPS / "spec02_knob.bin").read_bytes())
    return editor.PresetEditor(l6helix.parse_blob(blob))


def test_rename_snapshot_round_trips_through_the_blob():
    ed = _editor()
    ed.rename_snapshot(0, "Lead")
    assert ed.preset.snapshots[0].name == "Lead"
    again = editor.PresetEditor(l6helix.parse_blob(ed.to_blob()))
    assert again.preset.snapshots[0].name == "Lead"


def test_rename_rejects_empty_and_long_names():
    ed = _editor()
    with pytest.raises(ValueError):
        ed.rename_snapshot(0, "   ")
    with pytest.raises(ValueError):
        ed.rename_snapshot(0, "x" * (editor.MAX_SNAPSHOT_NAME + 1))


def test_snapshot_color_and_undo():
    ed = _editor()
    before = ed.snapshot_color(1)
    ed.set_snapshot_color(1, 3)
    assert ed.snapshot_color(1) == 3
    assert ed.undo()
    assert ed.snapshot_color(1) == before


def test_paste_keeps_destination_name_and_color():
    ed = _editor()
    original_name = ed.preset.snapshots[1].name
    ed.set_snapshot_color(1, 5)
    settings = ed.copy_snapshot_settings(0)
    settings[l6helix.SNAP_NAME] = "SHOULD NOT APPLY\x00"
    settings[editor.SNAP_LEDCOLOR] = 9
    enables = settings[l6helix.SNAP_ENABLES]
    enables[1] = [False, not enables[1][1]]
    ed.paste_snapshot_settings(1, settings)
    assert ed.preset.snapshots[1].name == original_name
    assert ed.snapshot_color(1) == 5
    assert ed.preset.snapshots[1].valid is True
    assert ed.preset.snapshots[1].enables[1] is enables[1][1]


def test_parse_color_accepts_index_and_name():
    assert parse_color(0) == 0
    assert parse_color("Red") == 2
    assert parse_color("dark orange") == 3
    with pytest.raises(Exception):
        parse_color("nope")

"""Offline tests for the headless POD Go control view."""

from pathlib import Path

import pytest

from podgoai.preset import l6helix
from podgoai.tone.control import (
    describe_preset,
    parse_chain_slot,
    parse_setlist,
    parse_slot,
    parse_value,
    resolve_model,
    search_models,
    slot_label,
)
from podgoai.pedal.midi import split_messages

CAPS = Path(__file__).parent / "fixtures"


def test_slot_labels_and_parser():
    assert slot_label(0) == "01A"
    assert slot_label(3) == "01D"
    assert slot_label(4) == "02A"
    assert parse_slot("04A") == 12
    assert parse_slot(12) == 12
    assert parse_setlist("user") == 1
    assert parse_setlist("Factory", ["Factory", "User"]) == 0
    assert parse_value("on") is True
    assert parse_value("3.5") == 3.5
    with pytest.raises(Exception):
        parse_chain_slot("04A")


def test_split_midi_recall_message():
    # CC32 + program change, the same byte string MidiOut.recall sends.
    messages = split_messages((0xB0, 32, 1, 0xC0, 7))
    assert messages == [(0xB0, 32, 1), (0xC0, 7)]


def test_describe_preset_from_capture():
    blob = l6helix.extract_blob((CAPS / "spec02_knob.bin").read_bytes())
    preset = l6helix.parse_blob(blob)
    view = describe_preset(preset, setlist=1, slot=3, name="Synthetic Preset")
    assert view["firmware"]
    assert view["slot_label"] == "01D"
    assert view["chain"]
    occupied = [block for block in view["chain"] if not block["empty"]]
    assert occupied
    assert occupied[0]["model"]
    assert occupied[0]["params"]


def test_block_view_names_cab_params_present_on_the_wire():
    from podgoai.tone.control import _block_view
    from podgoai.preset.l6helix import Block

    block = Block(
        model_id=549,
        category=0,
        enabled=True,
        params=[5, 0.16, 3.0, 0.0, 80.0, 8000.0, 0.0],
    )
    view = _block_view(6, block)
    assert list(view["params"])[:4] == ["Mic", "Position", "Distance", "Angle"]
    assert "IrData" not in view["params"]


def test_model_search_finds_250_amp():
    info = resolve_model("HD2_AmpLine6Clarity")
    assert info.display_name == "Line 6 Clarity"
    with pytest.raises(Exception, match="HD2_AmpLine6Clarity"):
        resolve_model("Line 6 Clarity")
    hits = search_models("Oblivion", limit=5)
    assert hits
    assert any("Oblivion" in (hit["display_name"] or "") for hit in hits)

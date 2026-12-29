"""Takes stay on disk where the recorder and the MCP server both read them."""

import os
from pathlib import Path

import numpy as np
import pytest

from podgoai.record.capture import Recorder
from podgoai.record.takes import (
    analyze_take,
    assign_presets,
    delete_take,
    last_take,
    preset_line,
    read_wav,
    rename_take,
    store_take,
    take_presets,
    trim_edge_silence,
)


def test_trim_keeps_silence_between_notes_and_a_quiet_take():
    rate = 1000
    samples = np.zeros((6000, 2), dtype=np.float32)
    samples[1200, 0] = 0.001
    samples[2000:2100, 0] = 0.8
    samples[4000:4100, 1] = 0.4
    trimmed = trim_edge_silence(samples, rate)
    assert trimmed[700, 0] == pytest.approx(0.001)
    assert trimmed[1500, 0] == pytest.approx(0.8)
    assert np.max(np.abs(trimmed[3500:3600, 1])) == pytest.approx(0.4)
    assert trimmed.shape[0] == 6600
    assert np.max(np.abs(trimmed[5500:])) == 0
    quiet = np.zeros((800, 2), dtype=np.float32)
    assert trim_edge_silence(quiet, rate).shape == quiet.shape
    close = np.zeros((2000, 2), dtype=np.float32)
    close[100:1900, 0] = 0.3
    padded = trim_edge_silence(close, rate)
    assert padded.shape[0] == 6900
    assert padded[100, 0] == pytest.approx(0.3)
    assert np.max(np.abs(padded[2000:])) == 0


def test_stop_keeps_the_di_and_tone_channels():
    recorder = Recorder(0, di_channel=0, tone_channel=2, samplerate=16000)
    recorder._chunks = [
        np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)
    ]
    audio, rate = recorder.stop()
    assert rate == 16000
    assert audio.shape == (2, 2)
    assert audio[0, 0] == pytest.approx(0.1)
    assert audio[1, 1] == pytest.approx(0.6)


def test_store_then_compare_with_the_previous_take(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    os.environ["PODGOAI_TAKES"] = str(tmp_path)
    rate = 8000
    first = np.zeros((rate, 2), dtype=np.float32)
    second = np.column_stack([
        0.25 * np.ones(rate, dtype=np.float32),
        np.zeros(rate, dtype=np.float32),
    ])
    older = store_take(first, rate, device="test", di_channel=1, tone_channel=2)
    newer = store_take(second, rate, device="test", di_channel=1, tone_channel=2)
    latest, previous = last_take()
    assert latest["id"] == newer["id"]
    assert previous["id"] == older["id"]
    again = analyze_take(newer["id"])
    assert again["analysis"]["channels"]["di"]["peak_dbfs"] is not None
    assert "good" not in str(again).lower()


def test_rename_take_keeps_the_wav_and_changes_the_label(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    stored = store_take(
        np.zeros((400, 2), dtype=np.float32),
        8000,
        device="test",
        di_channel=3,
        tone_channel=1,
    )
    rename_take(stored["id"], "  Bridge   riff ")
    latest, _previous = last_take()
    assert latest["name"] == "Bridge riff"
    assert Path(latest["path"]).exists()


def test_delete_take_removes_the_wav_and_the_index(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    stored = store_take(
        np.zeros((800, 2), dtype=np.float32),
        8000,
        device="test",
        di_channel=3,
        tone_channel=1,
    )
    path = Path(stored["path"])
    assert path.exists()
    delete_take(stored["id"])
    assert not path.exists()
    assert last_take() == (None, None)


def test_four_channel_wav_roundtrip_keeps_each_channel(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    rate = 1000
    samples = np.column_stack([
        np.full(rate, 0.1, dtype=np.float32),
        np.full(rate, 0.2, dtype=np.float32),
        np.full(rate, 0.3, dtype=np.float32),
        np.full(rate, 0.4, dtype=np.float32),
    ])
    stored = store_take(samples, rate, device="test", di_channel=3, tone_channel=1)
    assert stored["channels"] == 4
    audio, read_rate = read_wav(Path(stored["path"]))
    assert read_rate == rate
    assert audio.shape == (rate, 4)
    assert audio[0].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4], abs=1 / 32767)


def test_a_take_keeps_its_presets_and_an_old_take_has_none(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    rate = 1000
    audio = np.zeros((rate, 2), dtype=np.float32)
    first = {"setlist": "user", "slot": 0, "slot_label": "01A", "name": "Example Preset"}
    second = {"setlist": "user", "slot": 1, "slot_label": "01B", "name": "Second Preset"}
    stored = store_take(
        audio,
        rate,
        device="test",
        di_channel=1,
        tone_channel=2,
        presets=[first, second],
    )
    assert preset_line(stored["presets"]) == "[01A] Example Preset  [01B] Second Preset"
    assign_presets(stored["id"], [first])
    assert [item["name"] for item in take_presets(stored["id"])] == ["Example Preset"]
    with pytest.raises(ValueError, match="New Preset"):
        assign_presets(
            stored["id"],
            [{"setlist": "user", "slot": 3, "slot_label": "01D", "name": "New Preset"}],
        )
    with pytest.raises(ValueError, match="WIP"):
        assign_presets(
            stored["id"],
            [{"setlist": "user", "slot": 2, "slot_label": "01C", "name": "WIP 01A level-check"}],
        )
    assert assign_presets(stored["id"], [{"slot_label": "common"}, first]) == [
        {"setlist": "common", "slot": -1, "slot_label": "COMMON", "name": "common"}, first]
    index = tmp_path / "takes.json"
    data = __import__("json").loads(index.read_text(encoding="utf-8"))
    data["takes"][0].pop("presets")
    index.write_text(__import__("json").dumps(data), encoding="utf-8")
    assert take_presets(stored["id"]) == []

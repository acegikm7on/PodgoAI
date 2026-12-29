import numpy as np
import pytest

from podgoai.record.common_di import ensure_registered
from podgoai.record.takes import list_takes, require_dedicated_dis, write_wav


def test_bundled_dis_register_once_as_common(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path / "takes"))
    folder = tmp_path / "bundle"
    folder.mkdir()
    audio = np.zeros((4800, 2), dtype=np.float32)
    audio[:, 0] = np.sin(np.arange(4800) * 0.05) * 0.1
    write_wav(folder / "metal.wav", audio, 48000)
    write_wav(folder / "latin.wav", audio, 48000)

    added = ensure_registered(folder)
    assert len(added) == 2
    assert ensure_registered(folder) == []
    takes = list_takes()
    assert sorted(t["name"] for t in takes) == ["golden latin", "golden metal"]
    assert all(t["presets"][0]["slot_label"] == "COMMON" for t in takes)
    assert require_dedicated_dis(added, "01A") == "01A"


def test_bundled_di_must_be_stereo(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path / "takes"))
    folder = tmp_path / "bundle"
    folder.mkdir()
    write_wav(folder / "mono.wav", np.zeros((480, 1), dtype=np.float32), 48000)
    with pytest.raises(ValueError, match="stereo"):
        ensure_registered(folder)

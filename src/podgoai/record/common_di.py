"""Bundled COMMON DIs: each packaged take WAV is registered once as a take any preset may replay."""

from __future__ import annotations

from pathlib import Path

from podgoai.record.takes import COMMON, list_takes, read_wav, rename_take, store_take

FOLDER = Path(__file__).parent / "data" / "common_di"
DEVICE = "bundled common DI"


def take_name(path: Path) -> str:
    return f"golden {path.stem}"


def ensure_registered(folder: Path = FOLDER) -> list[str]:
    """Add missing bundled DIs as COMMON takes; existing takes are matched by name and left as they are."""
    names = {take.get("name") for take in list_takes()}
    added = []
    for path in sorted(Path(folder).glob("*.wav")):
        name = take_name(path)
        if name in names:
            continue
        samples, rate = read_wav(path)
        if samples.ndim != 2 or samples.shape[1] != 2:
            raise ValueError(f"{path.name} must be a stereo take: left DI, right tone")
        meta = store_take(samples, rate, device=DEVICE, di_channel=1, tone_channel=2,
                          presets=[{"slot_label": COMMON}])
        rename_take(meta["id"], name)
        added.append(meta["id"])
    return added

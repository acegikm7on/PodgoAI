"""Two short pieces of an existing DI. One is ordinary, one is loud."""

from __future__ import annotations

import numpy as np

from podgoai.record.takes import SILENCE_DBFS

SHORT_SECONDS = 4.0
HOP_SECONDS = 1.0
MIN_RMS_RATIO = 1.5


class ClipSplitError(ValueError):
    """The takes do not contain two different playing levels."""


def _rms(samples: np.ndarray) -> float:
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio * audio)))


def _onsets(samples: np.ndarray, samplerate: int) -> int:
    """Count rises in short-frame energy. This is not a playing-style model."""
    frame = max(1, int(round(samplerate * 0.01)))
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    threshold = 10 ** (SILENCE_DBFS / 20.0)
    count = 0
    previous = 0.0
    for start in range(0, max(0, audio.size - frame + 1), frame):
        energy = _rms(audio[start:start + frame])
        if energy > threshold and (previous <= threshold or energy > previous * 2.0):
            count += 1
        previous = energy
    return count


def _windows(takes) -> list[dict]:
    threshold = 10 ** (SILENCE_DBFS / 20.0)
    found = []
    for take in takes or []:
        di = np.asarray(take["di"], dtype=np.float32).reshape(-1)
        rate = int(take["samplerate"])
        if rate <= 0:
            continue
        length = int(round(rate * SHORT_SECONDS))
        hop = max(1, int(round(rate * HOP_SECONDS)))
        if di.size < length:
            continue
        for start in range(0, di.size - length + 1, hop):
            piece = di[start:start + length]
            rms = _rms(piece)
            if rms <= threshold:
                continue
            found.append(
                {
                    "take_id": str(take["take_id"]),
                    "start": int(start),
                    "end": int(start + length),
                    "samplerate": rate,
                    "di": piece.copy(),
                    "rms": rms,
                    "onsets": _onsets(piece, rate),
                }
            )
    return found


def _overlaps(left: dict, right: dict) -> bool:
    if left["take_id"] != right["take_id"]:
        return False
    return left["start"] < right["end"] and right["start"] < left["end"]


def select_short_pair(takes) -> dict:
    """Ordinary window near the median RMS, and the loudest window that does not overlap it."""
    windows = _windows(takes)
    if len(windows) < 2:
        raise ClipSplitError("not enough active 4-second windows")
    strong = max(windows, key=lambda item: (item["rms"], item["onsets"], -item["start"]))
    ordered = sorted(item["rms"] for item in windows)
    median = ordered[len(ordered) // 2]
    ordinary = [
        item for item in windows if not _overlaps(item, strong)
    ]
    if not ordinary:
        raise ClipSplitError("the loud window overlaps every other window")
    typical = min(ordinary, key=lambda item: (abs(item["rms"] - median), item["start"]))
    quiet = min(typical["rms"], strong["rms"])
    ratio = (max(typical["rms"], strong["rms"]) / quiet) if quiet > 0 else 0.0
    if ratio < MIN_RMS_RATIO:
        raise ClipSplitError("the ordinary and loud windows are too similar")
    typical = dict(typical)
    strong = dict(strong)
    typical["id"] = f"{typical['take_id']}:typical:{typical['start']}"
    strong["id"] = f"{strong['take_id']}:strong:{strong['start']}"
    typical["role"] = "typical"
    strong["role"] = "strong"
    return {"typical": typical, "strong": strong}

"""Stereo takes. Left is the DI and right is the processed tone."""

from __future__ import annotations

import json
import os
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from podgoai.analyze import analyze_channels
from podgoai.tone.clone import is_work_name


def takes_dir() -> Path:
    override = os.environ.get("PODGOAI_TAKES")
    if override:
        path = Path(override)
    else:
        root = os.environ.get("LOCALAPPDATA", str(Path.home()))
        path = Path(root) / "PodgoAI" / "takes"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _index_path() -> Path:
    return takes_dir() / "takes.json"


def _load_index() -> list[dict]:
    path = _index_path()
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("takes", []))


def _save_index(takes: list[dict]) -> None:
    _index_path().write_text(
        json.dumps({"takes": takes}, indent=2),
        encoding="utf-8",
    )


def write_wav(path: Path, samples: np.ndarray, samplerate: int) -> None:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[1] < 1:
        raise ValueError("expected one column per channel")
    pcm = np.clip(audio, -1.0, 1.0)
    frames = (pcm * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(audio.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(samplerate)
        handle.writeframes(frames)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        if handle.getsampwidth() != 2 or channels < 1:
            raise ValueError(f"{path} is not a 16-bit take")
        samplerate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    if pcm.size == 0:
        return np.zeros((0, channels), dtype=np.float32), samplerate
    return (pcm.reshape(-1, channels) / 32767.0), samplerate


LEAD_MARGIN_SECONDS = 1.5
TAIL_MARGIN_SECONDS = 5.0
SILENCE_DBFS = -46.0


def trim_edge_silence(
    samples: np.ndarray,
    samplerate: int,
    lead_seconds: float = LEAD_MARGIN_SECONDS,
    tail_seconds: float = TAIL_MARGIN_SECONDS,
) -> np.ndarray:
    """Keep 1.5 s before the first sound and 5 s after the last DI sound.

    The leading margin is the recorded samples, with no fade. A short
    recording is padded with silence so the tail is still 5 s after the DI.
    """
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[0] == 0 or samplerate <= 0:
        return audio
    threshold = 10 ** (SILENCE_DBFS / 20.0)
    heard = np.flatnonzero(np.max(np.abs(audio), axis=1) >= threshold)
    if heard.size == 0:
        return audio
    lead = int(round(lead_seconds * samplerate))
    tail = int(round(tail_seconds * samplerate))
    start = max(0, int(heard[0]) - lead)
    di_heard = np.flatnonzero(np.abs(audio[:, 0]) >= threshold)
    last = int(di_heard[-1]) if di_heard.size else int(heard[-1])
    end = last + 1 + tail
    if end > audio.shape[0]:
        pad = end - audio.shape[0]
        audio = np.pad(audio, ((0, pad), (0, 0)))
    return np.ascontiguousarray(audio[start:end])


def list_takes() -> list[dict]:
    """Newest take last. Analysis is included; the audio itself is not."""
    return _load_index()


def last_take() -> tuple[dict | None, dict | None]:
    takes = _load_index()
    if not takes:
        return None, None
    previous = takes[-2] if len(takes) > 1 else None
    return takes[-1], previous


def _take_before(take_id: str) -> dict | None:
    previous = None
    for take in _load_index():
        if take["id"] == take_id:
            return previous
        previous = take
    return None


def _tone_from_wav(take: dict) -> dict | None:
    path = Path(take["path"])
    if not path.exists():
        return None
    samples, samplerate = read_wav(path)
    if samples.ndim != 2 or samples.shape[1] != 2 or samplerate <= 0:
        return None
    return analyze_channels(samples, samplerate)["channels"]["tone"]


def _stored_tone(take: dict | None) -> dict | None:
    """Tone metrics saved with the take. Falls back to the wav for older takes."""
    if take is None:
        return None
    tone = take.get("analysis", {}).get("channels", {}).get("tone")
    if isinstance(tone, dict) and "centroid_hz" in tone and tone.get("spectral_basis") == "podgo_graphic_10_weighted_v2":
        return tone
    return _tone_from_wav(take)


COMMON = "COMMON"


def _common_record() -> dict:
    return {"setlist": "common", "slot": -1, "slot_label": COMMON, "name": "common"}


def normalize_presets(items) -> list[dict]:
    """Slot and name stored on a take. New Preset and a WIP clone are not tags.

    slot_label COMMON marks a DI that any preset may replay.
    """
    records = []
    seen = set()
    for item in items or []:
        label = str(item.get("slot_label") or "").strip()
        if label.upper() == COMMON:
            if ("common", -1) not in seen:
                seen.add(("common", -1))
                records.append(_common_record())
            continue
        name = " ".join(str(item.get("name") or "").split())
        if not label or not name:
            raise ValueError("preset needs a slot label and a name")
        if name == "New Preset" or is_work_name(name):
            raise ValueError("New Preset and a WIP clone are not assigned to a take")
        record = {
            "setlist": str(item.get("setlist") or "user"),
            "slot": int(item["slot"]),
            "slot_label": label,
            "name": name,
        }
        key = (record["setlist"], record["slot"])
        if key in seen:
            continue
        seen.add(key)
        records.append(record)
    return records


def preset_line(presets) -> str:
    """Tags beside a take, for example [01A] Example Preset."""
    return "  ".join(
        f"[{item['slot_label']}] {item['name']}" for item in (presets or [])
    )


def take_presets(take_id: str) -> list[dict]:
    """Presets on one take. A take recorded before this field is an empty list.

    A virtual input (crop/gain of a take, or a test signal) carries its parent's
    tags, or COMMON for a test signal.
    """
    from podgoai.record import virtual_di
    if virtual_di.is_virtual(take_id):
        return virtual_di.presets(take_id)
    take = find_take(take_id)
    return list(take.get("presets") or [])


def _take_sort_key(take: dict) -> tuple:
    return (str(take.get("created") or ""), str(take.get("id") or ""))


def takes_for_preset(slot_label: str, takes: list[dict] | None = None) -> list[dict]:
    """Takes tagged with slot_label, oldest first. Deleting a take renumbers ordinals."""
    label = str(slot_label).strip().upper()
    matched = [
        take for take in (list_takes() if takes is None else takes)
        if any(str(p.get("slot_label") or "").strip().upper() == label
               for p in (take.get("presets") or []))
    ]
    return sorted(matched, key=_take_sort_key)


def di_refs_for_take(take: dict, takes: list[dict] | None = None) -> list[dict]:
    """Per-tag ordinals for one take, e.g. [{"preset":"01A","di":3}, ...]."""
    catalog = list_takes() if takes is None else takes
    refs = []
    for preset in take.get("presets") or []:
        label = str(preset.get("slot_label") or "").strip().upper()
        if not label:
            continue
        ordered = takes_for_preset(label, catalog)
        ordinal = next((i for i, row in enumerate(ordered, 1) if row.get("id") == take.get("id")), None)
        if ordinal is not None:
            refs.append({"preset": label, "di": ordinal})
    return refs


def resolve_di_refs(refs) -> list[str]:
    """Map [{"preset":"01A","di":3}, ...] to take ids. Ordinals are per-preset."""
    if not isinstance(refs, list) or not refs:
        raise ValueError("di_refs must be a nonempty list of {preset, di} pairs")
    catalog = list_takes()
    take_ids = []
    seen = set()
    presets = []
    for item in refs:
        if not isinstance(item, dict):
            raise ValueError("each di_ref must be an object with preset and di")
        label = str(item.get("preset") or "").strip().upper()
        ordinal = item.get("di")
        if not label or type(ordinal) is not int or ordinal < 1:
            raise ValueError("di_ref needs preset label and positive integer di ordinal")
        ordered = takes_for_preset(label, catalog)
        if ordinal > len(ordered):
            raise ValueError(
                f"preset {label} has {len(ordered)} dedicated DI(s); di={ordinal} is out of range"
            )
        take_id = ordered[ordinal - 1]["id"]
        if take_id in seen:
            raise ValueError(f"di_refs resolve to duplicate take id {take_id}")
        seen.add(take_id)
        take_ids.append(take_id)
        if label != COMMON:
            presets.append(label)
    if len(set(presets)) > 1:
        raise ValueError(
            "a single output measurement cannot mix dedicated DI presets "
            + ",".join(sorted(set(presets)))
        )
    return take_ids


def require_dedicated_dis(take_ids, required_slot: str | None = None) -> str | None:
    """Refuse untagged or mixed dedicated DIs before cache or device mutation.

    required_slot is a User label such as 01A. When omitted, takes must share a
    nonempty tag intersection so prepare can bind the active slot later. A
    COMMON take matches every slot and is left out of the intersection.
    """
    rows = []
    for take_id in take_ids:
        try:
            presets = take_presets(take_id)
        except FileNotFoundError as exc:
            raise ValueError(f"unknown take id {take_id}") from exc
        labels = {
            str(p.get("slot_label") or "").strip().upper()
            for p in presets
            if str(p.get("slot_label") or "").strip()
        }
        if not labels:
            raise ValueError(
                f"take {take_id} has no preset tags; assign the dedicated DI preset before measuring"
            )
        if COMMON in labels:
            continue
        rows.append((take_id, labels))
    if not rows:
        return str(required_slot).strip().upper() if required_slot is not None else None
    if required_slot is not None:
        want = str(required_slot).strip().upper()
        for take_id, labels in rows:
            if want not in labels:
                raise ValueError(
                    f"measurement slot {want} does not match take {take_id} tags "
                    f"{sorted(labels)}"
                )
        return want
    common = set.intersection(*(labels for _, labels in rows))
    if not common:
        detail = "; ".join(f"{take_id} tags={sorted(labels)}" for take_id, labels in rows)
        raise ValueError(
            "takes mix incompatible dedicated DI presets with empty tag intersection: "
            + detail
        )
    return sorted(common)[0] if len(common) == 1 else None


def assign_presets(take_id: str, presets) -> list[dict]:
    """Replace the presets on one take. Other takes stay as they are."""
    records = normalize_presets(presets)
    takes = _load_index()
    found = False
    for take in takes:
        if take["id"] == take_id:
            take["presets"] = records
            found = True
            break
    if not found:
        raise FileNotFoundError(f"no take {take_id}")
    _save_index(takes)
    return records


def store_take(
    samples: np.ndarray,
    samplerate: int,
    *,
    device: str,
    di_channel: int,
    tone_channel: int,
    presets=None,
) -> dict:
    """Write one take and the analysis that belongs to it."""
    audio = np.asarray(samples, dtype=np.float32)
    previous_tone = _stored_tone(last_take()[0]) if audio.shape[1] == 2 else None
    analysis = analyze_channels(audio, samplerate, previous_tone=previous_tone)
    taken_at = datetime.now().astimezone().isoformat(timespec="seconds")
    take_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = takes_dir() / f"{take_id}.wav"
    write_wav(path, audio, samplerate)
    meta = {
        "id": take_id,
        "path": str(path),
        "created": taken_at,
        "samplerate": samplerate,
        "device": device,
        "di_channel": di_channel,
        "tone_channel": tone_channel,
        "channels": int(audio.shape[1]),
        "analysis": analysis,
        "presets": normalize_presets(presets),
    }
    takes = _load_index()
    takes.append(meta)
    _save_index(takes)
    return meta


def rename_take(take_id: str, name: str) -> None:
    """Remember a display name. The wav file keeps its id."""
    title = " ".join(name.split())
    if not title:
        raise ValueError("name is empty")
    takes = _load_index()
    found = False
    for take in takes:
        if take["id"] == take_id:
            take["name"] = title
            found = True
            break
    if not found:
        raise FileNotFoundError(f"no take {take_id}")
    _save_index(takes)


def delete_take(take_id: str) -> None:
    """Remove one take from the list and delete its wav."""
    takes = _load_index()
    kept = []
    removed = None
    for take in takes:
        if take["id"] == take_id and removed is None:
            removed = take
        else:
            kept.append(take)
    if removed is None:
        raise FileNotFoundError(f"no take {take_id}")
    path = Path(removed["path"])
    if path.exists():
        path.unlink()
    _save_index(kept)


def find_take(take_id: str) -> dict:
    for take in _load_index():
        if take["id"] == take_id:
            return take
    raise FileNotFoundError(f"no take {take_id}")


def analyze_take(take_id: str | None = None) -> dict:
    """Recompute analysis from the wav. An empty id uses the newest take."""
    if take_id:
        take = find_take(take_id)
    else:
        take, _previous = last_take()
        if take is None:
            raise FileNotFoundError("no takes yet")
    samples, samplerate = read_wav(Path(take["path"]))
    previous_tone = None
    if samples.ndim == 2 and samples.shape[1] == 2:
        prior = _take_before(take["id"])
        if prior is not None:
            previous_tone = _tone_from_wav(prior)
    analysis = analyze_channels(samples, samplerate, previous_tone=previous_tone)
    return {"id": take["id"], "path": take["path"], "analysis": analysis}


def current_take_analysis(take: dict | None, *, catalog: list[dict] | None = None) -> dict | None:
    """Return current derived statistics without changing the immutable recording/index."""
    if take is None:
        return None
    result = dict(take)
    result["di_refs"] = di_refs_for_take(take, catalog if catalog is not None else list_takes())
    channels = result.get('analysis', {}).get('channels', {})
    if channels and all(c.get('spectral_basis') == 'podgo_graphic_10_weighted_v2'
                        for c in channels.values()):
        result['analysis_current'] = True
        return result
    try:
        audio, rate = read_wav(Path(take['path']))
        result['analysis'] = analyze_channels(audio, rate)
        result['analysis_recomputed'] = True
        result['analysis_current'] = True
    except (OSError, ValueError, KeyError, wave.Error) as exc:
        result['analysis_current'] = False
        result['analysis_error'] = str(exc)
    return result

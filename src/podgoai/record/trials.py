"""Samples from one DI measured through two snapshots.

Each sample is the take, the enabled knobs, active RMS, and shape distance.
The same take and the same knobs are not recorded again. Level is the only
knob with a next value: a straight line through the stored pairs toward
0.0 dB. The function returns that one value. It does not turn the knob.
"""

from __future__ import annotations

import json

from podgoai.record.ab_capture import audible_digest
from podgoai.record.takes import takes_dir
from podgoai.record.performance import timed

TARGET_ACTIVE_RMS_DB = 0.0


def trials_path():
    folder = takes_dir() / "ab"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "trials.json"


def load_trials() -> list[dict]:
    path = trials_path()
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("samples", []))


def _plain(value):
    """JSON values. NumPy scalars become Python numbers."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return value
    native = getattr(value, "item", None)
    if callable(native):
        try:
            return _plain(native())
        except Exception:
            return str(value)
    return str(value)


def _save_trials(samples: list[dict]) -> None:
    trials_path().write_text(
        json.dumps({"samples": _plain(samples)}, indent=2),
        encoding="utf-8",
    )


def enabled_knobs(preset: dict) -> list[dict]:
    """Knobs of blocks that are on. Empty and bypassed blocks are omitted."""
    knobs = []
    for block in preset.get("chain") or []:
        if not isinstance(block, dict) or block.get("empty"):
            continue
        if block.get("enabled") is False:
            continue
        knobs.append(
            {
                "slot": block.get("slot"),
                "model": block.get("model"),
                "model_id": block.get("model_id"),
                "params": block.get("params") or {},
            }
        )
    return knobs


def _scream_params(preset: dict) -> dict | None:
    for block in enabled_knobs(preset):
        model = str(block.get("model") or "")
        params = block.get("params") or {}
        if "Level" in params and ("808" in model or "Scream" in model):
            return params
    return None


def level_context(preset: dict) -> str | None:
    """Gain and Tone of the enabled 808. Level is the value that changes."""
    params = _scream_params(preset)
    if params is None:
        return None
    gain = float(params.get("Gain", 0))
    tone = float(params.get("Tone", 0))
    return f"808:gain={gain:.4f}:tone={tone:.4f}"


def level_value(preset: dict) -> float | None:
    params = _scream_params(preset)
    if params is None or "Level" not in params:
        return None
    return float(params["Level"])


def trial_key(
    take_id: str,
    preset_a: dict,
    preset_b: dict,
    external_token: str = "",
) -> tuple[str, str, str]:
    return (
        take_id,
        audible_digest(preset_a, external_token),
        audible_digest(preset_b, external_token),
    )


@timed("cache.trial_lookup")
def find_trial(
    take_id: str,
    preset_a: dict,
    preset_b: dict,
    external_token: str = "",
) -> dict | None:
    key = trial_key(take_id, preset_a, preset_b, external_token)
    for sample in load_trials():
        if (sample.get("take_id"), sample.get("digest_a"), sample.get("digest_b")) == key:
            return sample
    return None


@timed("cache.trial_write")
def record_trial(
    take_id: str,
    snapshot_a: int,
    snapshot_b: int,
    preset_a: dict,
    preset_b: dict,
    tone_b_minus_a: dict,
    note,
    external_token: str = "",
) -> dict:
    """Keep one sample for this take and these enabled knobs."""
    delta = tone_b_minus_a or {}
    sample = {
        "take_id": take_id,
        "snapshot_a": int(snapshot_a),
        "snapshot_b": int(snapshot_b),
        "digest_a": audible_digest(preset_a, external_token),
        "digest_b": audible_digest(preset_b, external_token),
        "knobs_a": enabled_knobs(preset_a),
        "knobs_b": enabled_knobs(preset_b),
        "context": level_context(preset_b),
        "level": level_value(preset_b),
        "active_rms_db": delta.get("active_rms_db"),
        "shape_distance": delta.get("shape_distance"),
        "tone_b_minus_a": delta,
        "note": note,
    }
    key = (sample["take_id"], sample["digest_a"], sample["digest_b"])
    kept = [
        item
        for item in load_trials()
        if (item.get("take_id"), item.get("digest_a"), item.get("digest_b")) != key
    ]
    kept.append(sample)
    _save_trials(kept)
    return sample


def next_level(points: list[tuple[float, float]], target_db: float = TARGET_ACTIVE_RMS_DB) -> float | None:
    """Extend a line through (Level, active RMS dB) to one Level at the target."""
    unique: dict[float, float] = {}
    for level, db in points:
        if db is None:
            continue
        unique[round(float(level), 4)] = float(db)
    pairs = sorted(unique.items())
    if len(pairs) < 2:
        return None
    xs = [item[0] for item in pairs]
    ys = [item[1] for item in pairs]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    variance = sum((value - mean_x) ** 2 for value in xs)
    if variance < 1e-12:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / variance
    if abs(slope) < 1e-6:
        return None
    intercept = mean_y - slope * mean_x
    guess = (float(target_db) - intercept) / slope
    return round(min(1.0, max(0.0, guess)), 2)


def level_points(take_id: str, context: str | None, metric: str = 'attack_common_sustain') -> list[tuple[float, float]]:
    """Stored Level pairs for this take; no measurements are seeded."""
    if context is None:
        return []
    points: dict[float, float] = {}
    for sample in load_trials():
        if sample.get("take_id") != take_id or sample.get("context") != context:
            continue
        from podgoai.analyze.event_level import clip_value
        delta=sample.get('tone_b_minus_a') or {}
        db=clip_value(delta,metric) if metric!='active_rms' else sample.get('active_rms_db')
        if sample.get('level') is None or db is None:continue
        points[round(float(sample['level']),4)]=float(db)
    return sorted(points.items())


@timed("candidate.level_fit")
def suggest_level(take_id: str, preset_b: dict, metric: str = 'attack_common_sustain') -> dict:
    """One next Level for this take. Tone is not part of the line."""
    context = level_context(preset_b)
    points = level_points(take_id, context,metric)
    guess = next_level(points)
    measured = False
    if guess is not None:
        measured = any(abs(level - guess) <= 0.01 for level, _db in points)
    return {
        'level_metric':metric,'target_db':TARGET_ACTIVE_RMS_DB,
        'target_active_rms_db':TARGET_ACTIVE_RMS_DB if metric=='active_rms' else None,
        "points": [{"level": level, 'delta_db':db, 'level_metric':metric,
                    **({'active_rms_db':db} if metric=='active_rms' else {'attack_common_sustain_db':db})} for level, db in points],
        "suggested_level": guess,
        "suggested_level_measured": measured,
    }

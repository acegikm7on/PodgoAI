"""Explicit per-feature intervals. No implicit taste thresholds or weighted reward."""
import math

from podgoai.analyze import GUITAR_BANDS, TONE_BANDS

FEATURES = {"crest_db", "attack_sustain_db", "harmonic_ratio_delta"} | {
    "band_db_" + name for name, _, _ in (*GUITAR_BANDS, *TONE_BANDS)}


def validate_target(target):
    if not isinstance(target, dict) or not isinstance(target.get("feature_ranges", {}), dict):
        raise ValueError("target and feature_ranges must be objects")
    for name, bounds in target.get("feature_ranges", {}).items():
        if name not in FEATURES:
            raise ValueError(f"unsupported feature: {name}")
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in bounds)
                or bounds[0] >= bounds[1]):
            raise ValueError(f"feature range must be finite [low, high] with low < high: {name}")
    if target.get('level_metric','active_rms') not in ('active_rms','a_mode','bs1770','attack_common_sustain'):
        raise ValueError('level_metric must be attack_common_sustain, a_mode, active_rms or bs1770')
    if target.get('tone_metric','ten_band') not in ('ten_band','visqol_nsim'): raise ValueError('unknown tone_metric')
    for name in ("active_rms_db", "tolerance_db"):
        if name in target and not math.isfinite(float(target[name])):
            raise ValueError(f"non-finite {name}")
    if float(target.get("tolerance_db", 0.5)) <= 0:
        raise ValueError("tolerance_db must be positive")
    return target


def features(clip):
    values = {name: clip.get(name) for name in ("crest_db", "attack_sustain_db")}
    values["harmonic_ratio_delta"] = ((clip.get("note") or {}).get("harmonic_ratio") or {}).get("b_minus_a")
    values.update({"band_db_" + name: value for name, value in
                   (clip.get("band_delta_level_matched_db") or {}).items()})
    return values


def with_features(clip, values):
    result = dict(clip)
    result.update({k: v for k, v in values.items() if k in ("crest_db", "attack_sustain_db")})
    result["note"] = {"harmonic_ratio": {"b_minus_a": values.get("harmonic_ratio_delta")}}
    result["band_delta_level_matched_db"] = {k[len("band_db_"):]: v for k, v in values.items() if k.startswith("band_db_")}
    return result


def interval_result(clip, target):
    values = features(clip)
    reports = []
    for name, (low, high) in target.get("feature_ranges", {}).items():
        value = values.get(name)
        valid = isinstance(value, (int, float)) and math.isfinite(value)
        gap = max(low - value, 0, value - high) if valid else None
        residual = (0.0 if gap <= 1e-9 else gap / (high-low)) if valid else None
        reports.append({"feature": name, "value": value, "range": [low, high],
                        "normalized_violation": residual, "valid": valid,
                        "passed": valid and residual == 0})
    return reports

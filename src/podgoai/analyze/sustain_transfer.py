"""Estimate level-dependent gain from aligned renders of the same DI."""

import numpy as np


def sustain_transfer(di, off, on, samplerate):
    """Group active windows by off output and compare the same windows on."""
    hop = max(1, round(.010 * samplerate))
    length = len(di) // hop * hop
    result = {"valid": False, "window_ms": 1000 * hop / samplerate}
    if not length:
        return {**result, "reason": "insufficient_windows"}

    def powers(signal):
        windows = np.asarray(signal[:length], dtype=np.float64).reshape(-1, hop)
        return np.mean(windows ** 2, axis=1)

    dry_power, off_power, on_power = map(powers, (di, off, on))
    peak = dry_power.max()
    active = (dry_power > max(1e-12, peak * .001))
    active &= (off_power > 1e-12) & (on_power > 1e-12)
    indices = np.flatnonzero(active)
    result["window_count"] = len(indices)
    if len(indices) < 30:
        return {**result, "reason": "insufficient_windows"}

    ordered = indices[np.argsort(off_power[indices], kind="stable")]
    groups = np.array_split(ordered, 3)
    levels = {
        name: {
            "count": len(group),
            "off_dbfs": float(10 * np.log10(off_power[group].mean())),
            "on_dbfs": float(10 * np.log10(on_power[group].mean())),
        }
        for name, group in zip(("low", "mid", "high"), groups)
    }
    result["groups"] = levels
    comparisons = {}
    for name in ("low", "mid"):
        off_gap = levels["high"]["off_dbfs"] - levels[name]["off_dbfs"]
        on_gap = levels["high"]["on_dbfs"] - levels[name]["on_dbfs"]
        reduction = off_gap - on_gap
        comparisons["high_" + name] = {
            "off_gap_db": off_gap,
            "on_gap_db": on_gap,
            "reduction_db": reduction,
            "reduction_pct": 100 * reduction / off_gap if off_gap >= 1.0 else None,
        }
    result["comparisons"] = comparisons
    if comparisons["high_low"]["off_gap_db"] < 3:
        return {**result, "reason": "insufficient_off_dynamic_range"}
    return {**result, "valid": True}

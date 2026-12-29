"""Accumulated A/A repeat differences: the measured noise of re-recording one setting.

Only pairs proven to be the same setting recorded twice (equal capture key,
different output hash; see relation_analysis.repeat_check) are recorded, once
per pair of output hashes. The summary reports observed differences; turning
them into tuning tolerances is a separate decision.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone

import numpy as np

from podgoai.record.takes import takes_dir

FILE = "repeat_noise.jsonl"


def _path():
    folder = takes_dir() / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / FILE


def _rows() -> list[dict]:
    path = _path()
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def pair_id(sha_a: str, sha_b: str) -> str:
    return hashlib.sha256("|".join(sorted((sha_a, sha_b))).encode()).hexdigest()[:24]


def record(*, sha_a: str, sha_b: str, capture_key: str, input_id: str, take: str, jobs: list[str],
           repeatability: dict) -> bool:
    """Append one verified A/A pair; False when that pair is already recorded."""
    pid = pair_id(sha_a, sha_b)
    if any(row.get("pair_id") == pid for row in _rows()):
        return False
    high, null, seg = repeatability.get("high_res") or {}, repeatability.get("null") or {}, repeatability.get("segment") or {}
    row = {"pair_id": pid, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "capture_key": capture_key, "input_id": input_id, "take": take, "jobs": jobs,
           "octave_10_delta_db": high.get("octave_10_delta_db") if high.get("valid") else None,
           "null_residual_to_b_db": null.get("residual_to_b_db") if null.get("valid") else None,
           "segment": ({k: seg.get(k) for k in ("attack_level_db", "sustain_level_db")} if seg.get("valid") else None),
           "di_verified": repeatability.get("di_verified")}
    with _path().open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    return True


def _stats(values: list[float]) -> dict:
    values = [abs(v) for v in values if v is not None and math.isfinite(v)]
    if not values:
        return {"pairs": 0, "median_abs_db": None, "p90_abs_db": None, "max_abs_db": None}
    return {"pairs": len(values), "median_abs_db": round(float(np.median(values)), 3),
            "p90_abs_db": round(float(np.percentile(values, 90)), 3), "max_abs_db": round(max(values), 3)}


def summary(take: str = "", input_id: str = "") -> dict:
    """Per octave band and segment: median, P90 and max of |A/A| over recorded pairs.

    Filter by take or replay input id. P90 over few pairs is not a stable
    estimate; pairs counts are reported with every value.
    """
    rows = [r for r in _rows() if (not take or r.get("take") == take) and (not input_id or r.get("input_id") == input_id)]
    bands = sorted({k for r in rows for k in (r.get("octave_10_delta_db") or {})},
                   key=lambda k: float(k.split("_")[0].replace("p", ".")))
    nulls = [r["null_residual_to_b_db"] for r in rows if r.get("null_residual_to_b_db") is not None]
    return {"pairs": len(rows), "takes": sorted({r.get("take") for r in rows if r.get("take")}),
            "octave_10_abs_db": {b: _stats([(r.get("octave_10_delta_db") or {}).get(b) for r in rows]) for b in bands},
            "segment_abs_db": {k: _stats([(r.get("segment") or {}).get(k) for r in rows])
                               for k in ("attack_level_db", "sustain_level_db")},
            "null_residual_to_b_db": ({"pairs": len(nulls), "median": round(float(np.median(nulls)), 2),
                                       "max": round(max(nulls), 2)} if nulls else {"pairs": 0, "median": None, "max": None}),
            "note": "observed A/A differences; tolerances are chosen separately"}

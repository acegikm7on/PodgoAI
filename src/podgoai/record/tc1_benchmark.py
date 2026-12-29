"""Reproducible, hardware-free comparison of TC-01 search strategies.

Run with ``python -m podgoai.record.tc1_benchmark``. The plants are synthetic:
their results compare algorithm behavior under known surfaces, not POD Go
performance or acoustic quality.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from podgoai.analyze.weighting import weighted_mae
from podgoai.record.grid_search import search_grid_01
from podgoai.record.jacobian import search_jacobian
from podgoai.record.optimize import LevelShapeObjective, search_tone_level


TARGET = {"active_rms_db": -0.45, "tolerance_db": 0.5}
START = (0.50, 0.50)
DEFAULT_BUDGET = {
    "max_parameter_evaluations": 12,
    "max_new_b_renders": 36,
    "max_iterations": 12,
}
INPUT_OFFSETS = (-1.0, 0.0, 1.0)
STRATEGIES = ("jacobian", "grid_01", "tone_level", "coordinate", "powell")


@dataclass(frozen=True)
class Surface:
    """Known synthetic response surface for a pair of TC-01 knobs."""

    name: str
    tone_optimum: float
    level_optimum: float
    coupling: float = 0.0
    curvature: float = 0.0
    noise: float = 0.0
    clip_above_level: float | None = None


def scenario_catalog() -> tuple[Surface, ...]:
    """Linear, coupled/nonlinear, boundary, and repeatable-noise cases."""
    return (
        Surface("linear", 0.58, 0.47),
        Surface("coupled_nonlinear", 0.62, 0.43, coupling=0.35, curvature=0.20),
        Surface("boundary", 0.99, 0.03, coupling=0.15, clip_above_level=0.98),
        Surface("measurement_noise", 0.57, 0.46, coupling=0.10, noise=0.003),
    )


def _noise(surface: Surface, tone: float, level: float, band: int, input_offset: float) -> float:
    """Coordinate-keyed pseudo-noise: deterministic and shared across strategies."""
    if not surface.noise:
        return 0.0
    key = round(tone * 1000) * 73856093 + round(level * 1000) * 19349663 + band * 83492791
    key += int(input_offset * 100)
    return surface.noise * math.sin(key * 0.000123)


def _plant(surface: Surface, tone: float, level: float) -> dict:
    """Return three synthetic DI measurements with a common, known optimum."""
    clips = []
    for index, input_offset in enumerate(INPUT_OFFSETS):
        tone_error = tone - surface.tone_optimum
        level_error = level - surface.level_optimum + input_offset * 0.008
        nonlinear = surface.curvature * tone_error * tone_error
        band_shape = [
            0.22 * tone_error * (1.0 + band * 0.035)
            + 0.06 * (band - 4.5) * level_error
            + surface.coupling * level_error
            + nonlinear
            + _noise(surface, tone, level, band, input_offset)
            for band in range(10)
        ]
        level_db = (
            TARGET["active_rms_db"]
            + 4.0 * level_error
            + surface.coupling * tone_error
            + 0.12 * math.sin(5.0 * tone_error)
        )
        shape_distance = weighted_mae(band_shape)
        clipped = surface.clip_above_level is not None and level >= surface.clip_above_level
        clips.append(
            {
                "id": f"input-{index}",
                "role": ("weak", "typical", "strong")[index],
                "active_rms_db": level_db,
                "shape_delta": band_shape,
                "shape_distance": shape_distance,
                "clip_samples": int(clipped),
                "measurement_valid": True,
            }
        )
    return {"clips": clips, "new_b_renders": len(clips)}


def _penalty(metrics: dict, objective: LevelShapeObjective) -> float:
    assessment = objective.evaluate(metrics)
    if assessment["feasible"] and assessment.get("loss") is not None:
        return float(assessment["loss"])
    clips = metrics.get("clips") or []
    if not clips:
        return 1e6
    level_error = max(
        abs(float(clip.get("active_rms_db", 1e3)) - TARGET["active_rms_db"])
        for clip in clips
    )
    shape = max(float(clip.get("shape_distance") or 0.0) for clip in clips)
    clipped = any(int(clip.get("clip_samples") or 0) > 0 for clip in clips)
    return shape + max(0.0, level_error - TARGET["tolerance_db"]) * 100.0 + (1000.0 if clipped else 0.0)


def _coordinate_search(probe, objective, budget: dict) -> dict:
    """Small deterministic pattern-search baseline, used only in this benchmark."""
    max_evaluations = int(budget["max_parameter_evaluations"])
    best_point = START
    best_loss = math.inf
    evaluations = 0
    step = 0.10
    seen: set[tuple[float, float]] = set()
    while evaluations < max_evaluations and step >= 0.01:
        candidates = [best_point] if not seen else []
        candidates.extend(
            (
                (min(1.0, max(0.0, best_point[0] + direction * step)), best_point[1])
                for direction in (1.0, -1.0)
            )
        )
        candidates.extend(
            (
                (best_point[0], min(1.0, max(0.0, best_point[1] + direction * step)))
                for direction in (1.0, -1.0)
            )
        )
        improved = False
        for point in candidates:
            point = (round(point[0], 4), round(point[1], 4))
            if point in seen or evaluations >= max_evaluations:
                continue
            metrics = probe(*point)
            seen.add(point)
            evaluations += 1
            loss = _penalty(metrics, objective)
            if loss < best_loss - 1e-12:
                best_point, best_loss, improved = point, loss, True
        if not improved:
            step = round(step / 2.0, 4)
    return {"best_parameters": {"tone": best_point[0], "level": best_point[1]},
            "evaluations": evaluations, "termination": "step_floor_or_budget"}


def _powell_search(probe, objective, budget: dict) -> dict:
    """Bounded Powell candidate; never used by the product optimizer."""
    from scipy.optimize import minimize

    result = minimize(
        lambda point: _penalty(probe(float(point[0]), float(point[1])), objective),
        START,
        method="Powell",
        bounds=((0.0, 1.0), (0.0, 1.0)),
        options={
            "maxfev": int(budget["max_parameter_evaluations"]),
            "maxiter": int(budget["max_iterations"]),
            "xtol": 0.01,
            "ftol": 1e-5,
        },
    )
    return {
        "best_parameters": {"tone": float(result.x[0]), "level": float(result.x[1])},
        "evaluations": int(result.nfev),
        "termination": str(result.message),
    }


def run_case(
    surface: Surface,
    strategy: str,
    *,
    budgets: dict | None = None,
) -> dict:
    """Run one strategy on one synthetic surface and report its measured budget."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")
    limits = {**DEFAULT_BUDGET, **(budgets or {})}
    objective = LevelShapeObjective(TARGET)
    cache: dict[tuple[float, float], dict] = {}
    unique_renders = 0

    # Each first measurement accounts for one B render per input. Track this
    # independently of cache hits so solver re-evaluations cost no renders.
    def measured_probe(tone: float, level: float) -> dict:
        nonlocal unique_renders
        point = (round(float(tone), 4), round(float(level), 4))
        if point in cache:
            return {**cache[point], "new_b_renders": 0}
        if (len(cache) >= int(limits["max_parameter_evaluations"])
                or unique_renders + len(INPUT_OFFSETS) > int(limits["max_new_b_renders"])):
            return {"clips": [], "new_b_renders": 0}
        metrics = _plant(surface, *point)
        cache[point] = metrics
        unique_renders += len(INPUT_OFFSETS)
        return {**metrics, "new_b_renders": len(INPUT_OFFSETS)}

    result: dict
    if strategy == "jacobian":
        from podgoai.record import jacobian

        with tempfile.TemporaryDirectory(prefix="podgoai-tc1-benchmark-") as directory:
            with patch.object(jacobian, "_priors_path", lambda: Path(directory) / "priors.json"):
                result = search_jacobian(
                    *START,
                    measured_probe,
                    {**limits, "max_model_updates": 2},
                    chain_digest=f"synthetic:{surface.name}",
                    external_token="benchmark-only",
                    di_ids=[f"input-{index}" for index in range(len(INPUT_OFFSETS))],
                    target=TARGET,
                )
    elif strategy == "grid_01":
        result = search_grid_01(
            *START,
            measured_probe,
            {**limits, "grid_renders_per_point": len(INPUT_OFFSETS)},
            target=TARGET,
        )
    elif strategy == "tone_level":
        result = search_tone_level(
            *START,
            measured_probe,
            limits,
            target=TARGET,
        )
    elif strategy == "coordinate":
        result = _coordinate_search(measured_probe, objective, limits)
    else:
        result = _powell_search(measured_probe, objective, limits)

    best = result.get("best") or {}
    parameters = best.get("parameters") or result.get("best_parameters")
    if parameters is None and "tone" in best and "level" in best:
        parameters = {"tone": best["tone"], "level": best["level"]}
    if strategy in ("coordinate", "powell"):
        feasible = [
            (assessment["loss"], point)
            for point, metrics in cache.items()
            if (assessment := objective.evaluate(metrics)).get("feasible")
            and assessment.get("loss") is not None
        ]
        parameters = (
            {"tone": min(feasible)[1][0], "level": min(feasible)[1][1]}
            if feasible else None
        )
    measured = cache.get(
        (round(float(parameters["tone"]), 4), round(float(parameters["level"]), 4))
    ) if parameters else None
    assessment = objective.evaluate(measured or {})
    return {
        "scenario": surface.name,
        "strategy": strategy,
        "feasible": bool(assessment.get("feasible")),
        "loss": assessment.get("loss"),
        "parameters": parameters,
        "unique_parameter_evaluations": len(cache),
        "new_b_renders": unique_renders,
        "evaluation_budget": int(limits["max_parameter_evaluations"]),
        "render_budget": int(limits["max_new_b_renders"]),
        "termination": result.get("termination"),
        "candidate_count": len(result.get("candidates") or result.get("trials") or cache),
        "hardware_measured": False,
    }


def benchmark(
    scenarios: tuple[Surface, ...] | None = None,
    strategies: tuple[str, ...] = STRATEGIES,
    *,
    budgets: dict | None = None,
) -> list[dict]:
    """Run the deterministic benchmark matrix in a stable order."""
    selected = scenario_catalog() if scenarios is None else scenarios
    return [
        run_case(surface, strategy, budgets=budgets)
        for surface in selected
        for strategy in strategies
    ]


def main() -> None:
    print(json.dumps(benchmark(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

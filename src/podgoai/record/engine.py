"""Shared optimization loop.

The engine counts iterations, renders, and evaluations. It does not know which
knobs a project turns or what the measurements mean. A strategy proposes the
next point, a measurement applies it, and an objective says whether it passed.
"""

from __future__ import annotations


class Step:
    """One point the strategy wants measured or ranked."""

    def __init__(
        self,
        parameters: dict,
        *,
        measure: bool,
        ranked: bool,
        starts_iteration: bool = False,
        reuse: dict | None = None,
    ):
        self.parameters = dict(parameters)
        self.measure = measure
        self.ranked = ranked
        self.starts_iteration = starts_iteration
        self.reuse = reuse


class Budget:
    """Stop when any of the three limits is reached."""

    def __init__(self, limits: dict | None = None):
        limits = limits or {}
        self.max_evaluations = int(limits.get("max_parameter_evaluations", 12))
        self.max_renders = int(limits.get("max_new_b_renders", 24))
        self.max_iterations = int(limits.get("max_iterations", 12))
        self.evaluations = 0
        self.renders = 0
        self.iterations = 0

    def stopped(self) -> bool:
        return (
            self.renders >= self.max_renders
            or self.evaluations >= self.max_evaluations
            or self.iterations >= self.max_iterations
        )


class History:
    """Ranked trials. Each one keeps the target apart from the context."""

    def __init__(self):
        self.trials: list[dict] = []

    def record(self, target: dict, context: dict, parameters: dict, measurements: dict, result: dict) -> dict:
        trial = {
            "target": dict(target),
            "context": dict(context),
            "parameters": dict(parameters),
            "measurements": measurements,
            "feasible": bool(result.get("feasible")),
            "loss": result.get("loss"),
            "loss_model":result.get('loss_model'),"loss_unit":result.get('loss_unit'),
            "feature_assessment": list(result.get("feature_assessment") or []),
            "constraint_violations": list(result.get("constraint_violations") or []),
        }
        self.trials.append(trial)
        return trial

    def best_feasible(self) -> dict | None:
        best = None
        for trial in self.trials:
            if not trial["feasible"] or trial["loss"] is None:
                continue
            if best is None or trial["loss"] < best["loss"]:
                best = trial
        return best


class OptimizationEngine:
    """Pull steps until the strategy or the budget stops, then keep the history."""

    def run(self, strategy, measurement, objective, history: History, budget: Budget, target: dict, context: dict) -> History:
        while True:
            step = strategy.suggest(budget)
            if step is None:
                break
            if step.starts_iteration:
                if budget.stopped():
                    break
                budget.iterations += 1
            metrics = step.reuse
            if step.measure:
                if budget.renders >= budget.max_renders:
                    strategy.observe(step, None)
                    continue
                metrics = measurement.evaluate(step.parameters)
                budget.renders += int((metrics or {}).get("new_b_renders") or 0)
            strategy.observe(step, metrics)
            if not step.ranked or metrics is None:
                continue
            if budget.evaluations >= budget.max_evaluations:
                break
            result = objective.evaluate(metrics)
            history.record(target, context, step.parameters, metrics, result)
            budget.evaluations += 1
        return history

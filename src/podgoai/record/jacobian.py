"""Local Tone and Level step for TC-01.

The slope is the change in the B-minus-A measurement. A candidate is
predicted as current + J * dx and chosen in memory. The pedal is not moved
for each grid point. Another DI does not reuse this slope.
"""

from __future__ import annotations

import json
import math
from podgoai.record.performance import timed
from podgoai.record.feature_target import features, with_features, interval_result, validate_target

from podgoai.record.ab_capture import audible_digest
from podgoai.record.engine import Budget, History, OptimizationEngine, Step
from podgoai.record.optimize import (
    TARGET_DB,
    TOLERANCE_DB,
    LevelShapeObjective,
    TC01_TARGET,
    _clamp,
)
from podgoai.record.takes import takes_dir

STEP = 0.05
TONE_SPAN = 0.10
LEVEL_SPAN = 0.20
GRID = 41
from podgoai.analyze import MEASUREMENT_VERSION, SHAPE_SIZE
from podgoai.analyze.weighting import weighted_mae


def shape_mae(values) -> float | None:
    if not isinstance(values, list) or len(values) != SHAPE_SIZE:
        return None
    try:
        numbers = [float(item) for item in values]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in numbers):
        return None
    return weighted_mae(numbers)


def fixed_chain_digest(preset: dict, external_token: str = "") -> str:
    """Chain identity with the 808 Tone and Level removed.

    Those two knobs are the open columns. Keeping them in the key would
    make every probe look like a different chain.
    """
    cloned = json.loads(json.dumps(preset, default=str))
    for block in cloned.get("chain") or []:
        model = str(block.get("model") or "")
        if "808" not in model and "Scream" not in model:
            continue
        params = dict(block.get("params") or {})
        params.pop("Tone", None)
        params.pop("Level", None)
        block["params"] = params
    return audible_digest(cloned, external_token)


def _priors_path():
    folder = takes_dir() / "ab"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "jacobian_priors.json"


def load_prior(chain_digest: str, external_token: str, di_ids: list[str]) -> dict | None:
    path = _priors_path()
    if not path.exists():
        return None
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    from podgoai.record.jacobian_history import analysis_signature
    signature = analysis_signature()
    wanted = sorted(str(item) for item in di_ids)
    for row in rows if isinstance(rows, list) else []:
        if row.get("invalidated") or row.get("measurement_version") != MEASUREMENT_VERSION:
            continue
        if row.get("analysis_signature") != signature:
            continue
        if row.get("chain_digest") != chain_digest:
            continue
        if str(row.get("external_token") or "") != str(external_token or ""):
            continue
        if sorted(str(item) for item in row.get("di_ids") or []) != wanted:
            continue
        return row
    return None


def save_prior(record: dict) -> None:
    from podgoai.record.jacobian_history import analysis_signature
    record = {**record, "analysis_signature": analysis_signature()}
    path = _priors_path()
    rows = []
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                rows = loaded
        except (OSError, json.JSONDecodeError):
            rows = []
    key = (
        record.get("chain_digest"),
        str(record.get("external_token") or ""),
        tuple(sorted(str(item) for item in record.get("di_ids") or [])),
    )
    kept = []
    for row in rows:
        row_key = (
            row.get("chain_digest"),
            str(row.get("external_token") or ""),
            tuple(sorted(str(item) for item in row.get("di_ids") or [])),
        )
        if row_key != key:
            kept.append(row)
    kept.append(record)
    path.write_text(json.dumps(kept, indent=2), encoding="utf-8")


def _clip_map(metrics: dict | None) -> dict[str, dict]:
    if not metrics:
        return {}
    from podgoai.analyze.modal_level import model_clips
    return {str(clip.get("id")): clip for clip in model_clips(metrics)}


def _ready(clip: dict) -> bool:
    rms = clip.get("active_rms_db")
    return shape_mae(clip.get("shape_delta")) is not None and rms is not None and math.isfinite(float(rms))


def columns_from_steps(baseline: dict, tone_step: dict, level_step: dict, tone_h: float, level_h: float) -> dict | None:
    """Finite difference of B-minus-A. h is the actual knob change."""
    if abs(tone_h) < 1e-6 or abs(level_h) < 1e-6:
        return None
    base = _clip_map(baseline)
    tone = _clip_map(tone_step)
    level = _clip_map(level_step)
    columns = {}
    for clip_id, origin in base.items():
        if clip_id not in tone or clip_id not in level:
            return None
        if not (_ready(origin) and _ready(tone[clip_id]) and _ready(level[clip_id])):
            return None
        dshape_tone = []
        dshape_level = []
        for index in range(SHAPE_SIZE):
            dshape_tone.append((tone[clip_id]["shape_delta"][index] - origin["shape_delta"][index]) / tone_h)
            dshape_level.append((level[clip_id]["shape_delta"][index] - origin["shape_delta"][index]) / level_h)
        columns[clip_id] = {
            "dshape_dtone": dshape_tone,
            "dshape_dlevel": dshape_level,
            "drms_dtone": (float(tone[clip_id]["active_rms_db"]) - float(origin["active_rms_db"])) / tone_h,
            "drms_dlevel": (float(level[clip_id]["active_rms_db"]) - float(origin["active_rms_db"])) / level_h,
        }
        base_features = features(origin)
        tone_features = features(tone[clip_id])
        level_features = features(level[clip_id])
        columns[clip_id]["features"] = {
            name: {"tone": (tone_features[name] - value) / tone_h,
                   "level": (level_features[name] - value) / level_h}
            for name, value in base_features.items()
            if all(isinstance(v, (int, float)) and math.isfinite(v)
                   for v in (value, tone_features.get(name), level_features.get(name)))}
    return columns or None


@timed("candidate.local_prediction")
def choose_grid(start_tone: float, start_level: float, baseline: dict, columns: dict, target=None, radius=None, progress_only=False) -> dict | None:
    """Pick one in-range step. The 41 by 41 points are predictions, not renders."""
    target = validate_target(dict(TC01_TARGET if target is None else target))
    origin = _clip_map(baseline)
    if not origin or any(clip_id not in columns or not _ready(clip) for clip_id, clip in origin.items()):
        return None

    target_rms = target.get("active_rms_db", TARGET_DB)
    target_tol = target.get("tolerance_db", TOLERANCE_DB)

    clip_data = []
    for clip_id, clip in origin.items():
        col = columns[clip_id]
        feat_items = []
        for name, value in features(clip).items():
            slope = col.get("features", {}).get(name)
            if slope and value is not None:
                feat_items.append((name, value, slope["tone"], slope["level"]))
        clip_data.append({
            "id": clip_id,
            "shape_base": [float(x) for x in clip["shape_delta"]],
            "dshape_tone": col["dshape_dtone"],
            "dshape_level": col["dshape_dlevel"],
            "rms_base": float(clip["active_rms_db"]),
            "drms_tone": col["drms_dtone"],
            "drms_level": col["drms_dlevel"],
            "feat_items": feat_items,
        })

    best = None
    tone_span = TONE_SPAN if radius is None else radius
    level_span = LEVEL_SPAN if radius is None else radius
    tone_axis = [tone_span * (2.0 * index / (GRID - 1) - 1.0) for index in range(GRID)]
    level_axis = [level_span * (2.0 * index / (GRID - 1) - 1.0) for index in range(GRID)]

    for tone_move in tone_axis:
        for level_move in level_axis:
            tone = _clamp(start_tone + tone_move)
            level = _clamp(start_level + level_move)
            dtone = tone - start_tone
            dlevel = level - start_level
            worst = None
            allowed = True
            eval_data = []

            for item in clip_data:
                rms = item["rms_base"] + item["drms_tone"] * dtone + item["drms_level"] * dlevel
                if not math.isfinite(rms) or (not progress_only and abs(rms - target_rms) > target_tol):
                    allowed = False
                    break

                shape = [
                    item["shape_base"][i] + item["dshape_tone"][i] * dtone + item["dshape_level"][i] * dlevel
                    for i in range(SHAPE_SIZE)
                ]
                mae = shape_mae(shape)
                if mae is None:
                    allowed = False
                    break

                predicted_features = {
                    name: base_val + s_tone * dtone + s_level * dlevel
                    for name, base_val, s_tone, s_level in item["feat_items"]
                }
                feature_clip = with_features({}, predicted_features)
                reports = interval_result(feature_clip, target)
                if reports and any(not r["passed"] for r in reports):
                    allowed = False
                    break

                rank_loss = (
                    max(0.0, abs(rms - target_rms) - target_tol)
                    if progress_only
                    else 0.0 if reports else mae
                )
                if worst is None or rank_loss > worst:
                    worst = rank_loss

                eval_data.append((item["id"], shape, rms, mae, predicted_features, reports))

            if not allowed or worst is None:
                continue

            move = abs(dtone) + abs(dlevel)
            if best is None or worst < best["worst_mae"] - 1e-12 or (
                abs(worst - best["worst_mae"]) <= 1e-12 and move < best["move"]
            ):
                predicted = [
                    {
                        "id": cid,
                        "shape_delta": [round(x, 4) for x in sh],
                        "active_rms_db": round(r, 4),
                        "shape_mae": m,
                        "features": pf,
                        "feature_assessment": rep,
                    }
                    for cid, sh, r, m, pf, rep in eval_data
                ]
                best = {
                    "tone": tone,
                    "level": level,
                    "dtone": dtone,
                    "dlevel": dlevel,
                    "worst_mae": worst,
                    "move": move,
                    "predicted": predicted,
                }
    return best


def shape_change(baseline: dict | None, measured: dict | None) -> dict:
    """Whether the confirmed B-minus-A shape is smaller than the baseline."""
    origin = _clip_map(baseline)
    got = _clip_map(measured)
    rows = []
    for clip_id, clip in origin.items():
        before = shape_mae(clip.get("shape_delta"))
        after = shape_mae((got.get(clip_id) or {}).get("shape_delta"))
        if before is None or after is None:
            continue
        rows.append({
            "id": clip_id,
            "baseline_shape_mae": before,
            "confirmed_shape_mae": after,
            "reduced": after < before - 1e-12,
        })
    return {
        "clips": rows,
        "reduced": bool(rows) and all(row["reduced"] for row in rows),
    }


def prediction_error(predicted: list[dict], measured: dict | None) -> dict:
    got = _clip_map(measured)
    rows = []
    for row in predicted or []:
        clip = got.get(str(row.get("id")))
        if clip is None or not _ready(clip):
            continue
        shape_gap = []
        for left, right in zip(clip["shape_delta"], row["shape_delta"]):
            shape_gap.append(abs(float(left) - float(right)))
        rows.append({
            "id": row["id"],
            "feature_errors": {name: features(clip)[name] - value
                               for name, value in row.get("features", {}).items()
                               if features(clip).get(name) is not None},
            "shape_mae_error": weighted_mae(shape_gap),
            "rms_error": float(clip["active_rms_db"]) - float(row["active_rms_db"]),
            "measured_shape_mae": shape_mae(clip["shape_delta"]),
            "predicted_shape_mae": row.get("shape_mae"),
            "measured_active_rms_db": clip["active_rms_db"],
            "predicted_active_rms_db": row.get("active_rms_db"),
        })
    return {"clips": rows}


class JacobianStrategy:
    """One local model; search_jacobian controls bounded re-identification."""

    def __init__(
        self,
        start_tone: float,
        start_level: float,
        *,
        prior: dict | None,
        chain_digest: str,
        external_token: str,
        di_ids: list[str],
        target=None,
        radius=None,
    ):
        self.radius = radius
        self.start_tone = _clamp(start_tone)
        self.target = target
        self.start_level = _clamp(start_level)
        self.prior = prior
        self.chain_digest = chain_digest
        self.external_token = external_token
        self.di_ids = [str(item) for item in di_ids]
        self.reused_prior = prior is not None
        self.error = None
        self.prediction = None
        self.confirmation = None
        self._phase = "baseline"
        self._baseline = None
        self._tone_metrics = None
        self._level_metrics = None
        self._unranked = 0
        self.tone_probe = self._step_toward(self.start_tone)
        self.level_probe = self._step_toward(self.start_level)

    def _step_toward(self, value: float) -> float:
        up = _clamp(value + (self.radius or STEP))
        if abs(up - value) >= 0.01:
            return up
        return _clamp(value - (self.radius or STEP))

    def suggest(self, budget: Budget) -> Step | None:
        if self.error:
            return None
        if self._phase == "baseline":
            if budget.stopped():
                return None
            self._phase = "after_baseline"
            return Step(
                {"tone": self.start_tone, "level": self.start_level},
                measure=True,
                ranked=False,
                starts_iteration=True,
            )
        if self._phase == "after_baseline":
            if self._baseline is None:
                self.error = "baseline measurement missing"
                return None
            if (self.target or {}).get("feature_ranges") and LevelShapeObjective(self.target).evaluate(self._baseline)["feasible"]:
                self._phase = "done"
                return Step({"tone": self.start_tone, "level": self.start_level},
                            measure=False, ranked=True, reuse=self._baseline)
            if self.reused_prior:
                return self._candidate(budget)
            if budget.stopped():
                return None
            self._phase = "after_tone"
            return Step(
                {"tone": self.tone_probe, "level": self.start_level},
                measure=True,
                ranked=False,
                starts_iteration=True,
            )
        if self._phase == "after_tone":
            if self._tone_metrics is None:
                self.error = "tone step measurement missing"
                return None
            if budget.stopped():
                return None
            self._phase = "after_level"
            return Step(
                {"tone": self.start_tone, "level": self.level_probe},
                measure=True,
                ranked=False,
                starts_iteration=True,
            )
        if self._phase == "after_level":
            if self._level_metrics is None:
                self.error = "level step measurement missing"
                return None
            return self._candidate(budget)
        return None

    def _candidate(self, budget: Budget) -> Step | None:
        self._phase = "done"
        if budget.renders >= budget.max_renders or budget.evaluations >= budget.max_evaluations:
            self.error = "budget exhausted before the correction"
            return None
        columns = self._columns()
        if columns is None:
            self.error = self.error or "shape_delta missing"
            return None
        choice = choose_grid(self.start_tone, self.start_level, self._baseline, columns, self.target, self.radius)
        if choice is None and not (self.target or {}).get('feature_ranges'):
            progress=choose_grid(self.start_tone,self.start_level,self._baseline,columns,self.target,self.radius,progress_only=True)
            if progress is not None and progress['worst_mae'] < level_violation(self._baseline,self.target)-1e-6:
                choice=progress
                choice['progress_only']=True  # Must be actually measured; never a passing candidate by itself.
        if choice is None:
            self.error = "no feasible grid candidate"
            return None
        self.prediction = choice
        return Step(
            {"tone": choice["tone"], "level": choice["level"]},
            measure=True,
            ranked=True,
            starts_iteration=True,
        )

    def _columns(self) -> dict | None:
        if self.reused_prior:
            stored = (self.prior or {}).get("J") or {}
            if not stored:
                self.error = "stored jacobian is empty"
                return None
            return stored
        columns = columns_from_steps(
            self._baseline,
            self._tone_metrics,
            self._level_metrics,
            self.tone_probe - self.start_tone,
            self.level_probe - self.start_level,
        )
        if columns is None:
            self.error = "shape_delta missing"
            return None
        save_prior({
            "measurement_version": MEASUREMENT_VERSION,
            "chain_digest": self.chain_digest,
            "external_token": self.external_token,
            "di_ids": self.di_ids,
            "center": {"tone": self.start_tone, "level": self.start_level},
            "step": {
                "tone": self.tone_probe - self.start_tone,
                "level": self.level_probe - self.start_level,
            },
            "J": columns,
        })
        return columns

    def observe(self, step: Step, metrics: dict | None) -> None:
        if step.ranked:
            self.confirmation = metrics
            return
        self._unranked += 1
        if self._unranked == 1:
            self._baseline = metrics
        elif self._unranked == 2:
            self._tone_metrics = metrics
        else:
            self._level_metrics = metrics


def level_violation(metrics,target=None):
    target=target or TC01_TARGET
    from podgoai.analyze.modal_level import model_clips
    clips=model_clips(metrics)
    from podgoai.analyze.event_level import clip_value
    metric=target.get('level_metric','active_rms')
    values=[clip_value(c,metric) for c in clips]
    if not values or any(v is None or not math.isfinite(v) for v in values):return float('inf')
    return max(max(0.,abs(float(v)-target.get('active_rms_db',TARGET_DB))-target.get('tolerance_db',TOLERANCE_DB)) for v in values)


def search_jacobian(
    start_tone: float,
    start_level: float,
    probe,
    budgets: dict,
    *,
    chain_digest: str,
    external_token: str,
    di_ids: list[str],
    target: dict | None = None,
    context: dict | None = None,
    historical_samples: list[dict] | None = None,
) -> dict:
    """Bounded local corrections using a shared budget and verified observations."""
    from podgoai.record.optimize import _ProbeMeasurement, _candidate

    prior = load_prior(chain_digest, external_token, di_ids)
    if prior and any(abs(float(prior.get("center", {}).get(name, -99)) - value) > STEP + 1e-6
                     for name, value in (("tone", start_tone), ("level", start_level))):
        prior = None
    history_fit = {"accepted": False, "reason": "no_compatible_history", "sample_count": 0}
    if historical_samples and prior is None:
        from podgoai.record.jacobian_history import fit_history_prior
        fitted, history_fit = fit_history_prior(
            historical_samples, (start_tone, start_level), chain_digest=chain_digest,
            external_token=external_token, di_ids=di_ids, target=target, radius=STEP)
        if fitted is not None:
            prior = fitted
            save_prior(prior)
    prior_source = (prior or {}).get("source", "stored_finite_difference" if prior else None)
    budget = Budget(budgets)
    history = History()
    updates=[]
    max_updates=int(budgets.get('max_model_updates',2))
    # Radius never exceeds the perturbation used to identify this local model.
    radius=STEP
    center=(start_tone,start_level)
    initial_prior=prior is not None
    initial_baseline=None
    retained_baseline=False
    converged_within_error=False
    repeat_error_margin=float((budgets or {}).get('repeat_error_margin', (target or {}).get('repeat_error_margin', 0.0)))
    for cycle in range(max_updates+1):
        if budget.stopped(): break
        strategy=JacobianStrategy(*center,prior=prior,chain_digest=chain_digest,
            external_token=external_token,di_ids=di_ids,target=target,radius=radius)
        OptimizationEngine().run(strategy,_ProbeMeasurement(probe),LevelShapeObjective(target),
            history,budget,target or TC01_TARGET,context or {})
        if initial_baseline is None:
            initial_baseline=strategy._baseline
        errors=prediction_error((strategy.prediction or {}).get('predicted') or [],strategy.confirmation)
        change=shape_change(strategy._baseline,strategy.confirmation)
        feasible=bool(strategy.confirmation and LevelShapeObjective(target).evaluate(strategy.confirmation)['feasible'])
        large=any(abs(row['rms_error'])>(target or {}).get('tolerance_db',.5) for row in errors['clips'])
        for row in errors['clips']:
            for name,error in row.get('feature_errors',{}).items():
                bounds=(target or {}).get('feature_ranges',{}).get(name)
                if bounds and abs(error)>(bounds[1]-bounds[0])/2: large=True
        updates.append({'center':list(center),'radius':radius,'prior_reused':strategy.reused_prior,
            'error':strategy.error,'prediction_error':errors,'condition_passed':feasible,
            'large_prediction_error':large,'shape_change':change,
            'diagnosis':'prediction_mismatch' if large else 'stale_prior_possible' if strategy.reused_prior and strategy.error else
                'no_candidate_in_measured_neighborhood' if strategy.error else 'verified_model_step',
            'global_constraint_conflict_proven':False,
            'baseline_constraints':LevelShapeObjective(target).evaluate(strategy._baseline or {})})
        if feasible and (target or {}).get('feature_ranges'):
            break  # The requested actual intervals passed, not merely the model.
        if feasible and repeat_error_margin > 0 and strategy._baseline and strategy.confirmation:
            base_loss = LevelShapeObjective(target).evaluate(strategy._baseline).get('loss')
            conf_loss = LevelShapeObjective(target).evaluate(strategy.confirmation).get('loss')
            if base_loss is not None and conf_loss is not None and (base_loss - conf_loss) <= repeat_error_margin:
                converged_within_error = True
                break
        if feasible and change.get('reduced') and not large and strategy.prediction:
            center=(strategy.prediction['tone'],strategy.prediction['level'])
        elif (not feasible and not large and strategy.prediction and strategy.confirmation
              and level_violation(strategy.confirmation,target)<level_violation(strategy._baseline,target)-1e-6):
            center=(strategy.prediction['tone'],strategy.prediction['level'])
        elif strategy.error or large or not feasible:
            radius=round(radius/2,2)
        else:
            break
        if radius<.01: break
        prior=None  # Remeasure at the new center/radius; do not recycle the failed J.
    best=history.best_feasible()
    # Incumbent preservation: a feasible candidate is not necessarily an improvement.
    # Include the measured starting point before choosing what the pedal keeps.
    baseline_result=LevelShapeObjective(target).evaluate(initial_baseline or {})
    if (baseline_result['feasible'] and baseline_result['loss'] is not None
            and (best is None or baseline_result['loss'] <= best['loss'] + max(1e-9, repeat_error_margin))):
        best=history.record(target or TC01_TARGET,context or {},
            {'tone':start_tone,'level':start_level},initial_baseline,baseline_result)
        retained_baseline=True
    return {
        'best':None if best is None else _candidate(best),
        'candidates':[_candidate(t) for t in history.trials], 'trials':history.trials,
        'parameter_evaluations':budget.evaluations,'new_b_renders':budget.renders,
        'iterations':budget.iterations,'reused_prior':initial_prior,
        'prior_source':prior_source, 'history_fit':history_fit,
        'prediction':strategy.prediction if updates else None,
        'prediction_error':updates[-1]['prediction_error'] if updates else {'clips':[]},
        'shape_change':updates[-1]['shape_change'] if updates else {'clips':[],'reduced':False},
        'model_updates':updates,
        'termination':'converged_within_measurement_error' if converged_within_error else
            'retained_baseline_no_improvement' if retained_baseline else 'budget_exhausted' if budget.stopped() else
            'verified_candidate' if best is not None else 'local_model_or_constraints_unresolved',
        'error':None if best is not None else 'budget_exhausted' if budget.stopped() else 'local_model_or_constraints_unresolved',
    }

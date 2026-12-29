"""TC-01 Tone and Level search on the shared optimization loop.

The engine counts the budget. This module owns the 808 chain check, the
Tone/Level line strategy, and the level-and-shape objective.
"""

from __future__ import annotations

import json
import hashlib
import numpy as np
import os
import uuid
import math
import time
from podgoai.record.analysis_pipeline import measure_batch
from podgoai.record.performance import timed, count
from pathlib import Path

from podgoai.preset.catalog import display_category
from podgoai.record.clips import select_short_pair
from podgoai.record.engine import Budget, History, OptimizationEngine, Step
from podgoai.record.takes import takes_dir
from podgoai.record.trials import next_level
from podgoai.record.feature_target import validate_target, interval_result
from podgoai.analyze import MEASUREMENT_VERSION
from podgoai.tone.clone import is_work_name

TARGET_DB = 0.0
TOLERANCE_DB = 0.5
TONE_STEP = 0.1
LEVEL_NUDGE = 0.15
GAIN_TOLERANCE = 0.011


class OptimizeError(RuntimeError):
    """The chain changed or a measurement could not be finished."""


def _params(block: dict) -> tuple:
    params = block.get("params") or {}
    rows = []
    for key, value in params.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            rows.append((str(key), round(float(value), 4)))
        else:
            rows.append((str(key), value))
    return tuple(sorted(rows))


def _blocks(chain) -> list[dict]:
    return [block for block in chain or [] if not block.get("empty")]


def _screams(chain) -> list[dict]:
    return [
        block for block in _blocks(chain)
        if "808" in str(block.get("model") or "") or "Scream" in str(block.get("model") or "")
    ]


def _loops(chain) -> list[dict]:
    return [block for block in _blocks(chain) if "FXLoop" in str(block.get("model") or "")]


def _loop_mix(block: dict) -> tuple:
    params = block.get("params") or {}
    return tuple(round(float(params.get(name, 0.0)), 4) for name in ("Send", "Return", "Mix"))


def _enabled_amp_cab(chain) -> list[dict]:
    found = []
    for block in _blocks(chain):
        if block.get("enabled") is False:
            continue
        if display_category(str(block.get("model") or "")) in ("Amp", "Cab"):
            found.append(block)
    return found


def _rest(chain, slot: int) -> tuple:
    rows = []
    for block in chain or []:
        if block.get("slot") == slot:
            continue
        rows.append(
            (
                block.get("slot"),
                block.get("empty", False),
                block.get("model_id"),
                block.get("model"),
                block.get("enabled"),
                _params(block),
            )
        )
    return tuple(rows)


def _model_ids(chain) -> tuple:
    return tuple(block.get("model_id") for block in chain or [])


def check_chain(side_a: dict, side_b: dict, fixed_gain: float) -> str | None:
    """Return why this preset cannot be searched, or None when it can."""
    if (isinstance(fixed_gain, bool) or not isinstance(fixed_gain, (int, float))
            or not math.isfinite(float(fixed_gain)) or not 0 <= float(fixed_gain) <= 1):
        return "the current 808 Gain must be supplied explicitly as fixed_gain (0..1)"
    name = " ".join(str(side_b.get("name") or side_a.get("name") or "").split())
    if name!='New Preset' and not is_work_name(name) and not name.startswith("WIP "):
        return "optimization runs only on a preset whose name starts with 'WIP '"
    chain_a = side_a.get("chain") or []
    chain_b = side_b.get("chain") or []
    screams_a = _screams(chain_a)
    screams_b = _screams(chain_b)
    if len(screams_a) != 1 or len(screams_b) != 1:
        return "the chain needs exactly one Scream 808 block"
    scream_a, scream_b = screams_a[0], screams_b[0]
    if scream_a.get("slot") != scream_b.get("slot"):
        return "the Scream 808 block is not in the same slot on both snapshots"
    if scream_a.get("enabled") is not False or scream_b.get("enabled") is not True:
        return "snapshot A must bypass the 808 and snapshot B must enable it"
    gain = float((scream_b.get("params") or {}).get("Gain", 0.0))
    if abs(gain - float(fixed_gain)) > GAIN_TOLERANCE:
        return f"808 Gain is {gain}, not the fixed value {fixed_gain}"
    loops_a, loops_b = _loops(chain_a), _loops(chain_b)
    if len(loops_a) != 1 or len(loops_b) != 1:
        return "each snapshot needs exactly one FX Loop block"
    if loops_a[0].get("enabled") is not True or loops_b[0].get("enabled") is not True:
        return "FX Loop must be on in both snapshots"
    if _loop_mix(loops_a[0]) != _loop_mix(loops_b[0]):
        return "FX Loop Send, Return, and Mix differ between snapshots"
    if _enabled_amp_cab(chain_a) or _enabled_amp_cab(chain_b):
        return "an amp or cab block is enabled"
    if _rest(chain_a, int(scream_a["slot"])) != _rest(chain_b, int(scream_b["slot"])):
        return "blocks other than the 808 differ between snapshots"
    return None


def chain_drift(start_a: dict, start_b: dict, now_a: dict, now_b: dict) -> str | None:
    """Tone and Level on the enabled 808 may change. Everything else may not."""
    from podgoai.record.comparison_spec import _canonical
    for label,start,now in (('A',start_a,now_a),('B',start_b,now_b)):
        for field in ('input','output'):
            if _canonical(start.get(field))!=_canonical(now.get(field)):
                return f'snapshot {label} {field} changed'
    if _model_ids(start_a.get("chain")) != _model_ids(now_a.get("chain")):
        return "snapshot A model list changed"
    if _model_ids(start_b.get("chain")) != _model_ids(now_b.get("chain")):
        return "snapshot B model list changed"
    slot = _screams(start_b.get("chain") or [])[0]["slot"]
    if _rest(start_a.get("chain"), slot) != _rest(now_a.get("chain"), slot):
        return "snapshot A changed"
    if _rest(start_b.get("chain"), slot) != _rest(now_b.get("chain"), slot):
        return "a block other than the 808 changed"
    start_scream = _screams(start_b.get("chain") or [])[0]
    now_scream = _screams(now_b.get("chain") or [])[0]
    if now_scream.get("enabled") is not True:
        return "snapshot B bypassed the 808"
    start_gain = float((start_scream.get("params") or {}).get("Gain", 0.0))
    now_gain = float((now_scream.get("params") or {}).get("Gain", 0.0))
    if abs(start_gain - now_gain) > GAIN_TOLERANCE:
        return "808 Gain changed"
    kept = {"Tone", "Level", "Gain"}
    start_params = dict(_params(start_scream))
    now_params = dict(_params(now_scream))
    for key, value in start_params.items():
        if key in kept:
            continue
        if now_params.get(key) != value:
            return f"808 {key} changed"
    return None


def _within(rms) -> bool:
    if rms is None:
        return False
    return abs(float(rms) - TARGET_DB) <= TOLERANCE_DB


def clip_passes(clip: dict) -> bool:
    return _within(clip.get("active_rms_db")) and int(clip.get("clip_samples") or 0) == 0


def worst_distance(clips) -> float:
    return max(float(clip["shape_distance"]) for clip in clips)


class LevelShapeObjective:
    """Level and clipping first. Loss is the worst shape distance."""

    def __init__(self, target=None):
        self.target = validate_target(dict(TC01_TARGET if target is None else target))

    def evaluate(self, metrics: dict) -> dict:
        clips = list((metrics or {}).get("clips") or [])
        violations = []
        assessments = []
        from podgoai.analyze.modal_level import aggregate
        mode = self.target.get('level_metric') == 'a_mode'
        standard_mode=self.target.get('level_metric')=='bs1770'
        event_mode=self.target.get('level_metric')=='attack_common_sustain'
        visqol_mode=self.target.get('tone_metric')=='visqol_nsim'
        level = aggregate(clips) if mode else None
        if mode and (not level.get('valid') or abs(level['b_minus_a_db']-self.target.get('active_rms_db',TARGET_DB)) > self.target.get('tolerance_db',TOLERANCE_DB)):
            violations.append({'constraint':'a_mode_level','report':level})
        if not clips:
            violations.append({"constraint": "missing_measurement"})
        for clip in clips:
            if clip.get("measurement_valid") is False:
                violations.append({"clip": clip.get("id"), "constraint": "invalid_measurement"})
            rms = clip.get("active_rms_db")
            if not mode and not standard_mode and not event_mode and (rms is None or not math.isfinite(float(rms)) or
                    abs(float(rms) - self.target.get("active_rms_db", TARGET_DB)) > self.target.get("tolerance_db", TOLERANCE_DB)):
                violations.append({"clip": clip.get("id"), "constraint": "active_rms_db"})
            if clip.get("clip_samples") is None or int(clip["clip_samples"]) != 0:
                violations.append({"clip": clip.get("id"), "constraint": "clip_samples"})
            standard=((clip.get('perceptual') or {}).get('standard') or {})
            if standard_mode:
                loud=standard.get('loudness') or {};lu=loud.get('integrated_delta_lu')
                if not loud.get('valid') or lu is None or not math.isfinite(lu) or abs(lu-self.target.get('active_rms_db',0.))>self.target.get('tolerance_db',.5):
                    violations.append({'clip':clip.get('id'),'constraint':'bs1770_integrated_lu','value':lu})
            if event_mode:
                from podgoai.analyze.event_level import clip_value
                value=clip_value(clip)
                if value is None or not math.isfinite(value) or abs(value-self.target.get('active_rms_db',0.))>self.target.get('tolerance_db',.5):
                    violations.append({'clip':clip.get('id'),'constraint':'attack_common_sustain_db','value':value})
            if visqol_mode:
                tone=standard.get('tone_similarity') or {};nsim=tone.get('nsim')
                if not tone.get('valid') or nsim is None or not math.isfinite(nsim):
                    violations.append({'clip':clip.get('id'),'constraint':'valid_visqol_nsim'})
            distance = clip.get("shape_distance")
            if distance is None or not math.isfinite(float(distance)):
                violations.append({"clip": clip.get("id"), "constraint": "missing_shape"})
            for report in interval_result(clip, self.target):
                assessments.append({"clip": clip.get("id"), **report})
                if not report["passed"]:
                    violations.append({"clip": clip.get("id"), "constraint": report["feature"],
                                       "reason": "outside_range" if report["valid"] else "missing_feature"})
        loss = max((float(c["shape_distance"]) for c in clips), default=None) if all(
            c.get("shape_distance") is not None and math.isfinite(float(c["shape_distance"])) for c in clips) else None
        if standard_mode:
            values=[(((c.get('perceptual') or {}).get('standard') or {}).get('loudness') or {}).get('integrated_delta_lu') for c in clips]
            valid=bool(values) and all(v is not None and math.isfinite(v) for v in values)
            median=float(np.median(values)) if valid else None
            level={'valid':valid,'metric':'bs1770_integrated_per_file','unit':'LU','b_minus_a_lu':median,
                   'b_minus_a_db':median,'files':len(values),'aggregate':'median display only; each file must pass'}
        if event_mode:
            from podgoai.analyze.event_level import aggregate as event_aggregate
            level=event_aggregate(clips)
        if visqol_mode:
            scores=[(((c.get('perceptual') or {}).get('standard') or {}).get('tone_similarity') or {}).get('nsim') for c in clips]
            loss=max(1-float(v) for v in scores) if scores and all(v is not None and math.isfinite(v) for v in scores) else None
        if assessments and not visqol_mode:
            loss = max(r["normalized_violation"] for r in assessments) if all(r["valid"] for r in assessments) else None
        return {
            "feasible": not violations,
            "loss_model":"worst_1_minus_visqol_audio_nsim" if visqol_mode else ("normalized_feature_interval_violation" if assessments else "weighted_ten_band_log_energy_distance"),
            "loss_unit":"NSIM_distance" if visqol_mode else ("dimensionless" if assessments else "dB_weighted_MAE"),
            "perceptual_validation":"not established by this score",
            "level": level,
            "feature_assessment": assessments,
            "loss": loss,
            "constraint_violations": violations,
        }


def full_passes(takes, target=None) -> bool:
    """The short-clip rule applied to whole takes."""
    return LevelShapeObjective(target).evaluate({"clips": list(takes or [])})["feasible"]


TC01_TARGET = {
    "active_rms_db": TARGET_DB,
    "tolerance_db": TOLERANCE_DB,
    "loss": "worst_shape_distance",
}


class ToneLevelStrategy:
    """Fit Level on a line, then step Tone by 0.1 in each direction."""

    def __init__(self, start_tone: float, start_level: float, target=None, *, fast_level=False, adaptive_tone=False):
        self.target = target or TC01_TARGET
        self.fast_level=fast_level
        self.adaptive_tone=adaptive_tone
        self._tone_resolution=.05
        self._ranked_tones={}
        self._tone_best=None
        self.termination=None
        self._shared_slope=None
        self.start_tone = _clamp(start_tone)
        self.start_level = _clamp(start_level)
        self._tones = [self.start_tone]
        for direction in (1.0, -1.0):
            moved = _clamp(self.start_tone + direction * (.05 if fast_level else TONE_STEP))
            if abs(moved - self.start_tone) >= 0.01:
                self._tones.append(moved)
        self._index = 0
        self._phase = "begin"
        self._tone = self.start_tone
        self._known: list[tuple[float, float]] = []
        self._measured: dict[float, dict] = {}

    def _extend_tones(self):
        if not self.adaptive_tone or self._tone_best is None:
            return False
        while True:
            center=self._tone_best[0]
            new=[_clamp(center+d*self._tone_resolution) for d in (1,-1)]
            new=[t for t in new if t not in self._tones]
            if new:
                self._tones.extend(dict.fromkeys(new))
                return True
            if self._tone_resolution<=.01:
                self.termination='tone_neighborhood_verified_at_0.01'
                return False
            self._tone_resolution=.02 if self._tone_resolution>.02 else .01

    def suggest(self, budget: Budget) -> Step | None:
        while True:
            if self._phase == "begin":
                if budget.stopped():
                    return None
                if self._index>=len(self._tones) and not self._extend_tones():
                    return None
                self._tone = self._tones[self._index]
                self._index += 1
                self._known = []
                self._measured = {}
                self._phase = "after_start"
                return Step(
                    {"tone": self._tone, "level": self.start_level},
                    measure=True,
                    ranked=False,
                    starts_iteration=True,
                )
            if self._phase == "after_start":
                if self.fast_level and self._known and abs(self._known[-1][1]-self.target.get("active_rms_db",TARGET_DB))<=.1:
                    seen=self._known[-1][0]
                    self._phase="begin"
                    return Step({"tone":self._tone,"level":seen},measure=False,ranked=True,reuse=self._measured[seen])
                if self.fast_level and self._shared_slope is not None and self._known:
                    seen,rms=self._known[-1]
                    guess=_clamp(seen+(self.target.get("active_rms_db",TARGET_DB)-rms)/self._shared_slope)
                    self._phase="begin"
                    self.start_level=guess
                    if abs(guess-seen)<=.005:
                        return Step({"tone":self._tone,"level":seen},measure=False,ranked=True,reuse=self._measured[seen])
                    return Step({"tone":self._tone,"level":guess},measure=True,ranked=True)
                if len(self._known) < 2 and budget.renders < budget.max_renders:
                    nudge_size=.05 if self.fast_level else LEVEL_NUDGE
                    nudge = nudge_size if self.start_level <= 1-nudge_size else -nudge_size
                    other = _clamp(self.start_level + nudge)
                    if abs(other - self.start_level) >= 0.01:
                        self._phase = "after_nudge"
                        return Step(
                            {"tone": self._tone, "level": other},
                            measure=True,
                            ranked=False,
                        )
                self._phase = "after_line"
                continue
            if self._phase == "after_nudge":
                self._phase = "after_line"
                continue
            guess = next_level(self._known, self.target.get("active_rms_db", TARGET_DB))
            self._phase = "begin"
            if guess is None or budget.evaluations >= budget.max_evaluations:
                continue
            if self.fast_level: self.start_level=guess
            for seen, result in self._measured.items():
                if abs(guess - seen) <= 0.01:
                    return Step(
                        {"tone": self._tone, "level": seen},
                        measure=False,
                        ranked=True,
                        reuse=result,
                    )
            if budget.renders >= budget.max_renders:
                continue
            return Step(
                {"tone": self._tone, "level": guess},
                measure=True,
                ranked=True,
            )

    def observe(self, step: Step, metrics: dict | None) -> None:
        if step.ranked and metrics is not None:
            assessment=LevelShapeObjective(self.target).evaluate(metrics)
            if assessment['feasible'] and assessment['loss'] is not None:
                tone=float(step.parameters['tone']);loss=assessment['loss']
                self._ranked_tones[tone]=loss
                if self._tone_best is None or loss<self._tone_best[1]-.0005:
                    self._tone_best=(tone,loss)
        if not step.measure or metrics is None:
            return
        rms = _strong_rms(metrics)
        if rms is None:
            return
        level = float(step.parameters["level"])
        self._known.append((level, rms))
        self._measured[level] = metrics
        if self.fast_level and len(self._known)==2:
            (x0,y0),(x1,y1)=self._known
            if abs(x1-x0)>.001 and abs(y1-y0)>.1:
                slope=(y1-y0)/(x1-x0)
                if math.isfinite(slope) and slope>0: self._shared_slope=slope


class _ProbeMeasurement:
    def __init__(self, probe):
        self._probe = probe

    def evaluate(self, parameters: dict) -> dict:
        return self._probe(float(parameters["tone"]), float(parameters["level"]))


def _candidate(trial: dict) -> dict:
    return {
        "tone": trial["parameters"].get("tone"),
        "level": trial["parameters"].get("level"),
        "feasible": trial["feasible"],
        "worst_shape_distance": max((c["shape_distance"] for c in (trial["measurements"] or {}).get("clips", [])), default=None),
        "objective_loss": trial["loss"],
        "loss_model":trial.get('loss_model'),"loss_unit":trial.get('loss_unit'),
        "feature_assessment": trial.get("feature_assessment", []),
        "clips": list((trial["measurements"] or {}).get("clips") or []),
    }


def search_tone_level(
    start_tone: float,
    start_level: float,
    probe,
    budgets: dict,
    *,
    target: dict | None = None,
    context: dict | None = None,
) -> dict:
    """Move Tone by 0.1 and refit Level. Rank feasible points by the worst clip."""
    budget = Budget(budgets)
    history = History()
    strategy=ToneLevelStrategy(start_tone,start_level,target,
        fast_level=bool(budgets.get('fast_level')),adaptive_tone=bool(budgets.get('adaptive_tone')))
    OptimizationEngine().run(
        strategy,
        _ProbeMeasurement(probe),
        LevelShapeObjective(target),
        history,
        budget,
        target or TC01_TARGET,
        context or {},
    )
    best = history.best_feasible()
    if strategy.adaptive_tone and strategy._tone_best is not None:
        centered=[trial for trial in history.trials if trial['feasible'] and
                  abs(trial['parameters']['tone']-strategy._tone_best[0])<1e-6]
        if centered: best=min(centered,key=lambda trial:trial['loss'])
    return {
        "best": None if best is None else _candidate(best),
        "candidates": [_candidate(trial) for trial in history.trials],
        "trials": history.trials,
        "parameter_evaluations": budget.evaluations,
        "new_b_renders": budget.renders,
        "iterations": budget.iterations,
        "termination": strategy.termination or ('budget_exhausted' if budget.stopped() else 'tone_candidates_evaluated'),
        "tone_convergence": {"center":strategy._tone_best[0] if strategy._tone_best else None,"resolution":strategy._tone_resolution,"minimum_shape_improvement":.0005} if strategy.adaptive_tone else None,
    }


def _clamp(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 2)


def _strong_rms(result: dict) -> float | None:
    if result.get('level_metric') in ('attack_common_sustain','bs1770'):
        from podgoai.analyze.event_level import aggregate as event_aggregate
        return event_aggregate(result.get('clips') or [],result['level_metric']).get('b_minus_a_db')
    if result.get('level_metric')=='a_mode':
        from podgoai.analyze.modal_level import aggregate
        return aggregate(result.get('clips') or []).get('b_minus_a_db')
    clips = result.get("clips") or []
    for clip in clips:
        if clip.get("id") == "strong" or clip.get("role") == "strong":
            return None if clip.get("active_rms_db") is None else float(clip["active_rms_db"])
    if not clips or clips[0].get("active_rms_db") is None:
        return None
    return float(clips[0]["active_rms_db"])


@timed("device.read_sides")
def read_sides(pedal, snapshot_a: int, snapshot_b: int) -> tuple[dict, dict]:
    from podgoai.record.ab_capture import snapshot_readback

    initial = pedal.status()
    current = int(initial["snapshot"])
    try:
        # A fresh current-snapshot readback already proves that side. Do not
        # rewrite the same snapshot (a costly native refresh on this firmware).
        side_a = initial if current == snapshot_a else snapshot_readback(pedal, snapshot_a)
        side_b = side_a if snapshot_a == snapshot_b else snapshot_readback(pedal, snapshot_b)
        return side_a, side_b
    finally:
        if current != int(snapshot_b) or "side_b" not in locals():
            pedal.set_snapshot(current)


def _knobs(side_b: dict) -> tuple[int, float, float, float]:
    scream = _screams(side_b.get("chain") or [])[0]
    params = scream.get("params") or {}
    return (
        int(scream["slot"]),
        float(params.get("Gain", 0.0)),
        float(params.get("Tone", 0.0)),
        float(params.get("Level", 0.0)),
    )


@timed("device.set_parameters")
def _set_tone_level(pedal, snapshot_b: int, slot: int, tone: float, level: float) -> None:
    pedal.set_snapshot(int(snapshot_b))
    pedal.set_param(slot, "Tone", tone)
    pedal.set_param(slot, "Level", level)


def _measure_rows(measured: dict, clip_id: str, role: str) -> dict:
    delta = measured.get("tone_b_minus_a") or {}
    return {
        "id": clip_id,
        "role": role,
        "active_rms_db": delta.get("active_rms_db"),
        "perceptual": delta.get("perceptual"),
        "state_validation": delta.get("state_validation"),
        "a_mode_level": delta.get("a_mode_level"),
        "event_level": delta.get("event_level"),
        "attack_db": delta.get("attack_db"),
        "common_sustain_db": delta.get("common_sustain_db"),
        "attack_common_sustain_db": delta.get("attack_common_sustain_db"),
        "sustain_duration_delta_ms": delta.get("sustain_duration_delta_ms"),
        "default_level_metric": delta.get("default_level_metric"),
        "shape_delta": delta.get("shape_delta"),
        "measurement_version": delta.get("measurement_version"),
        "analysis_signature": delta.get("analysis_signature"),
        "measurement_valid": delta.get("measurement_valid", measured.get("ok", True)),
        "band_delta_db": delta.get("band_delta_db"),
        "band_delta_level_matched_db": delta.get("band_delta_level_matched_db"),
        "spectral_basis": delta.get("spectral_basis"),
        "graphic_eq_10_centers_hz": delta.get("graphic_eq_10_centers_hz"),
        "graphic_eq_10_delta_db": delta.get("graphic_eq_10_delta_db"),
        "graphic_eq_10_level_matched_db": delta.get("graphic_eq_10_level_matched_db"),
        "shape_distance_unit": delta.get("shape_distance_unit"),
        "shape_distance_unweighted": delta.get("shape_distance_unweighted"),
        "frequency_weighting": delta.get("frequency_weighting"),
        "k_weighted_spectral_delta_db": delta.get("k_weighted_spectral_delta_db"),
        "crest_db": delta.get("crest_db"),
        "attack_sustain_db": delta.get("attack_sustain_db"),
        "attack_sustain": delta.get("attack_sustain"),
        "sustain_transfer": delta.get("sustain_transfer"),
        "alignment": delta.get("alignment"),
        "note": measured.get("note"),
        "shape_distance": delta.get("shape_distance"),
        "clip_samples": delta.get("clip_samples_b"),
        "bands": delta.get("bands"),
        "reused_b": measured.get("reused_b"),
        "timings": measured.get("timings"),
    }


from podgoai.record.render_budget import limited, CURRENT


@limited
def execute_optimize(
    pedal,
    takes: list[dict],
    *,
    snapshot_a: int = 0,
    snapshot_b: int = 1,
    fixed_gain: float | None = None,
    external_token: str = "",
    use_short_clips: bool = True,
    budgets: dict | None = None,
    strategy: str = "jacobian",
    target: dict | None = None,
    opener=None,
    closer=None,
    measure=None,
    round_hook=None,
    boundary_hook=None,
    parallel_analysis=False,
    assume_exclusive_owner=True,
) -> dict:
    """Search on the edit buffer. Save is not called. Failure restores the knobs."""
    from podgoai.record.ab_capture import close_reamp_session, measure_pair, open_isolated_reamp_session, reamp_preset

    target = validate_target(dict(TC01_TARGET if target is None else target))
    if (isinstance(fixed_gain, bool) or not isinstance(fixed_gain, (int, float))
            or not math.isfinite(float(fixed_gain)) or not 0 <= float(fixed_gain) <= 1):
        return {"ok": False, "passed": False, "state": "failed",
                "error": "the current 808 Gain must be supplied explicitly as fixed_gain (0..1)"}
    use_checkpoint = opener is None and measure is None
    opener = opener or open_isolated_reamp_session
    closer = closer or close_reamp_session
    measure = measure or measure_pair
    limits = budgets or {}
    side_a, side_b = read_sides(pedal, snapshot_a, snapshot_b)
    problem = check_chain(side_a, side_b, fixed_gain)
    if problem:
        return {"ok": False, "passed": False, "state": "failed", "error": problem}
    if strategy not in ("jacobian", "tone_level", "grid_01"):
        return {"ok": False, "passed": False, "state": "failed", "error": f"unknown strategy {strategy}"}
    slot, gain, tone, level = _knobs(side_b)
    bundle = None
    try:
        if use_short_clips:
            from podgoai.record.montage import input_montage
            montage=input_montage(takes)
            clips=[{**montage,'id':montage['take_id'],'role':'montage'}]
        else:
            clips = []
            for take in takes:
                item = dict(take)
                item["id"] = str(take["take_id"])
                item["role"] = "full"
                clips.append(item)
        checkpoint = None
        replayed = 0
        if use_checkpoint:
            from podgoai.record.resume import ProbeCheckpoint
            from podgoai.record.jacobian_history import analysis_signature
            checkpoint = ProbeCheckpoint({
                "analysis_signature": analysis_signature(),
                "algorithm_version": 8, "assume_exclusive_owner":assume_exclusive_owner, "search_limits": limits, "measurement_version": MEASUREMENT_VERSION, "strategy": strategy, "target": target,
                "a": reamp_preset(side_a), "b": reamp_preset(side_b),
                "external_token": external_token, "snapshots": [snapshot_a, snapshot_b],
                "clips": [{"id": clip["id"], "rate": int(clip["samplerate"]),
                           "sha256": hashlib.sha256(np.asarray(clip["di"], dtype="float32").tobytes()).hexdigest()}
                          for clip in clips],
            })
            terminal = checkpoint.data.get("terminal")
            if terminal:
                return {**terminal, "new_b_renders": 0, "resumed": True,
                        "resume_key": checkpoint.key, "resume_reason": "unchanged_completed_search"}

        historical = {"samples": [], "diagnostics": {"source": "disabled"}}
        if strategy == "jacobian" and use_checkpoint and limits.get("reuse_history", True):
            from podgoai.record.jacobian_history import collect_render_history
            historical = collect_render_history(
                clips, side_a, side_b, snapshot_a, snapshot_b, external_token,
                (tone, level), max_candidates=int(limits.get("max_history_candidates", 32)),
                boundary_hook=boundary_hook)
        history_probes = {
            tuple(round(float(sample["parameters"][k]), 4) for k in ("tone", "level")): sample["metrics"]
            for sample in historical["samples"]
        }
        probe_history = []
        history_probe_hits = 0

        def probe(next_tone: float, next_level_value: float) -> dict:
            nonlocal bundle, replayed, history_probe_hits
            cached = checkpoint.get(next_tone, next_level_value) if checkpoint else None
            from_history = False
            if cached is None:
                import copy
                cached = copy.deepcopy(history_probes.get((round(next_tone, 4), round(next_level_value, 4))))
                if cached is not None:
                    from_history = True
                    cached["level_metric"] = target.get("level_metric", "active_rms")
                    if checkpoint:
                        checkpoint.put(next_tone, next_level_value, cached)
            if cached is not None:
                count("probe_cache_hits")
                if from_history:
                    history_probe_hits += 1
                else:
                    replayed += 1
                probe_history.append({"parameters": {"tone": next_tone, "level": next_level_value},
                                      "clips": cached["clips"], "resumed": not from_history,
                                      "reuse_source": "render_history" if from_history else "checkpoint"})
                if boundary_hook is not None:
                    boundary_hook()
                if round_hook is not None and use_short_clips:
                    round_hook(next_tone,next_level_value,cached['clips'])
                return cached
            if bundle is None:
                bundle = opener(pedal)
            control_started = time.perf_counter()
            _set_tone_level(pedal, snapshot_b, slot, next_tone, next_level_value)
            now_b = pedal.status()
            if assume_exclusive_owner:
                import copy
                now_a=copy.deepcopy(side_a)
            else:
                pedal.set_snapshot(int(snapshot_a))
                now_a = pedal.status()
                pedal.set_snapshot(int(snapshot_b))
            preflight_control_s = time.perf_counter() - control_started
            drift = chain_drift(side_a, side_b, now_a, now_b)
            if drift:
                raise OptimizeError(drift)
            rows = []
            fresh = 0
            def capture_clip(clip, pool, route=None):
                if boundary_hook is not None: boundary_hook()
                return measure(
                    pedal,
                    clip["di"],
                    int(clip["samplerate"]),
                    clip["id"],
                    snapshot_a,
                    snapshot_b,
                    # Audible-chain digests ignore knobs on a bypassed block.
                    # Keep the external context stable so unchanged A is shared
                    # while changed B receives its own parameter-specific cache key.
                    external_token=external_token,
                    session=bundle.session,
                    rate=bundle.rate,
                    **({"verified_sides": (reamp_preset(now_a), reamp_preset(now_b)), "analysis_pool": pool, "render_route": route} if measure is measure_pair else {}),
                )
            def consume_clip(clip, measured):
                nonlocal fresh
                if not measured.get("ok", True):
                    raise OptimizeError(measured.get("error") or "measure failed")
                row = _measure_rows(measured, clip["id"], clip.get("role") or "")
                if row["active_rms_db"] is None or row["shape_distance"] is None:
                    raise OptimizeError("no valid output measurement; stop instead of searching silent renders")
                if not measured.get("reused_b"):
                    fresh += 1
                rows.append(row)
                if boundary_hook is not None:
                    boundary_hook()
            if measure is measure_pair:
                from podgoai.record.measurement_cache import planned_batch
                capture_plan=planned_batch(pedal,clips,(reamp_preset(now_a),reamp_preset(now_b)),
                    snapshot_a,snapshot_b,external_token,capture_clip,consume_clip,enabled=parallel_analysis)
            else:
                capture_plan=[]
                measure_batch(clips, capture_clip, consume_clip, enabled=parallel_analysis)
            control_started = time.perf_counter()
            if assume_exclusive_owner:
                end_a,end_b=now_a,now_b
            else:
                end_a, end_b = read_sides(pedal, snapshot_a, snapshot_b)
            postflight_control_s = time.perf_counter() - control_started
            drift = chain_drift(now_a, now_b, end_a, end_b)
            if drift:
                raise OptimizeError(drift)
            _, _, end_tone, end_level = _knobs(end_b)
            if abs(end_tone - next_tone) > 0.011 or abs(end_level - next_level_value) > 0.011:
                raise OptimizeError("Tone or Level changed during measurement")
            probe_history.append({"parameters": {"tone": next_tone, "level": next_level_value}, "clips": rows,
                                  "capture_plan": capture_plan,
                                  "state_check":"exclusive_owner_assumption" if assume_exclusive_owner else "per_probe_readback",
                                  "preflight_control_s": preflight_control_s,
                                  "postflight_control_s": postflight_control_s})
            result = {"clips": rows, "new_b_renders": fresh,
                      "level_metric":(target or {}).get('level_metric','active_rms')}
            if checkpoint:
                checkpoint.put(next_tone, next_level_value, result)
            if round_hook is not None and use_short_clips:
                round_hook(next_tone, next_level_value, rows)
            return result

        context = {
            "external_token": external_token,
            "fixed_gain": gain,
            "snapshot_a": int(snapshot_a),
            "snapshot_b": int(snapshot_b),
            "preset": side_b.get("name") or side_a.get("name") or "",
        }
        if strategy == "grid_01":
            from podgoai.record.grid_search import search_grid_01
            found=search_grid_01(tone,level,probe,{**limits,'grid_renders_per_point':len(clips)},
                                 target=target,context=context)
        elif strategy == "tone_level":
            found = search_tone_level(tone, level, probe, limits, target=target, context=context)
        else:
            from podgoai.record.jacobian import fixed_chain_digest, search_jacobian

            found = search_jacobian(
                tone,
                level,
                probe,
                limits,
                chain_digest=fixed_chain_digest(side_b, external_token+"|level_metric="+(target or {}).get("level_metric","active_rms")),
                external_token=external_token,
                di_ids=[str(clip["id"])+':'+hashlib.sha256(np.asarray(clip['di'],dtype='float32').tobytes()+
                        str(clip['samplerate']).encode()).hexdigest() for clip in clips],
                target=target,
                context=context,
                historical_samples=historical["samples"],
            )
        best = found["best"]
        full = []
        full_fresh = 0
        full_capture_plan = []
        passed = False
        if best is None:
            if bundle is not None:
                _set_tone_level(pedal, snapshot_b, slot, tone, level)
            failure = found.get("error") or "no feasible short-clip candidate"
        else:
            if bundle is None:
                # A history-only search has not opened audio. Verify the live
                # fixed chain before keeping a cached candidate, and open a
                # stream only when full-input validation actually needs one.
                keep_a, keep_b = read_sides(pedal, snapshot_a, snapshot_b)
                drift = chain_drift(side_a, side_b, keep_a, keep_b)
                if drift:
                    raise OptimizeError(drift)
                if use_short_clips:
                    bundle = opener(pedal)
            _set_tone_level(pedal, snapshot_b, slot, best["tone"], best["level"])
            if use_short_clips:
                if CURRENT.get() is not None:
                    CURRENT.get().phase="validation"
                full_a, full_b = read_sides(pedal, snapshot_a, snapshot_b)
                drift = chain_drift(side_a, side_b, full_a, full_b)
                if drift:
                    raise OptimizeError(drift)
                def capture_full(take, pool, route=None):
                    if boundary_hook is not None: boundary_hook()
                    return measure(
                        pedal,
                        take["di"],
                        int(take["samplerate"]),
                        str(take["take_id"]),
                        snapshot_a,
                        snapshot_b,
                        external_token=external_token,
                        session=bundle.session,
                        rate=bundle.rate,
                        **({"verified_sides": (reamp_preset(full_a), reamp_preset(full_b)), "analysis_pool": pool, "render_route": route} if measure is measure_pair else {}),
                    )
                def consume_full(take, measured):
                    nonlocal full_fresh
                    if not measured.get("ok", True):
                        raise OptimizeError(measured.get("error") or "measure failed")
                    full.append(_measure_rows(measured, str(take["take_id"]), "full"))
                    if boundary_hook is not None:
                        boundary_hook()
                    if not measured.get("reused_b"):
                        full_fresh += 1
                if measure is measure_pair:
                    from podgoai.record.measurement_cache import planned_batch
                    full_items=[{**x,'id':str(x['take_id'])} for x in takes]
                    full_capture_plan=planned_batch(pedal,full_items,(reamp_preset(full_a),reamp_preset(full_b)),
                        snapshot_a,snapshot_b,external_token,capture_full,consume_full,enabled=parallel_analysis)
                else:
                    measure_batch(takes, capture_full, consume_full, enabled=parallel_analysis)
                end_a, end_b = read_sides(pedal, snapshot_a, snapshot_b)
                drift = chain_drift(full_a, full_b, end_a, end_b)
                if drift:
                    raise OptimizeError(drift)
                _, _, end_tone, end_level = _knobs(end_b)
                if abs(end_tone - best["tone"]) > 0.011 or abs(end_level - best["level"]) > 0.011:
                    raise OptimizeError("Tone or Level changed during full validation")
                passed = full_passes(full, target)
                if passed and round_hook is not None:
                    round_hook(best["tone"], best["level"], full)
            else:
                full = list(best["clips"])
                # Fresh final boundary even when per-probe checks were skipped.
                final_a,final_b=read_sides(pedal,snapshot_a,snapshot_b)
                problem=chain_drift(side_a,side_b,final_a,final_b)
                _,_,final_tone,final_level=_knobs(final_b)
                if problem or abs(final_tone-best['tone'])>.0001 or abs(final_level-best['level'])>.0001:
                    raise OptimizeError(problem or 'final candidate readback differs')
                passed = full_passes(full,target)
                if passed and round_hook is not None:
                    round_hook(best["tone"],best["level"],full)
            if not passed:
                _set_tone_level(pedal, snapshot_b, slot, tone, level)
                failure = "full takes did not meet the configured constraints"
            else:
                failure = None
        result = {
            "ok": True,
            "passed": passed,
            "state": "completed",
            "fixed_gain": gain,
            "initial": {"tone": tone, "level": level},
            "kept": {"tone": best["tone"], "level": best["level"]} if passed and best else {"tone": tone, "level": level},
            "best": best,
            "candidates": found["candidates"],
            "trials": found["trials"],
            "parameter_evaluations": found["parameter_evaluations"],
            "new_b_renders": int(found["new_b_renders"]) + full_fresh,
            "iterations": found["iterations"],
            "prediction_error": found.get("prediction_error"),
            "model_updates": found.get("model_updates",[]),
            "termination": found.get("termination"),
            "execution_completed": True,
            "condition_passed": passed,
            "listening_adopted": False,
            "shape_change": found.get("shape_change"),
            "reused_prior": found.get("reused_prior"),
            "prior_source": found.get("prior_source"),
            "history_reuse": {**historical["diagnostics"], "fit": found.get("history_fit"),
                              "probe_hits": history_probe_hits},
            "strategy": strategy,
            "state_validation_policy":"exclusive_owner_with_fresh_final_boundary" if assume_exclusive_owner else "per_probe_readback",
            "handling_notice":"Do not operate POD Go buttons, knobs, or pedals during measurement.",
            "grid": found.get("grid"),
            "full": full,
            "full_capture_plan": full_capture_plan,
            "assessment": {
                "scope": "feature_ranges" if target.get("feature_ranges") else "level_and_spectral_similarity_only",
                "target": target,
                "full_evaluation": LevelShapeObjective(target).evaluate({"clips": full}),
                "listening_required": True,
                "bands_unit": "energy_fraction_difference_not_db",
                "tone_response": "not_a_calibrated_frequency_response",
                "level_constraint_db": [target.get("active_rms_db", TARGET_DB) - target.get("tolerance_db", TOLERANCE_DB), target.get("active_rms_db", TARGET_DB) + target.get("tolerance_db", TOLERANCE_DB)],
                "diagnostics": probe_history,
            },
            "error": failure,
            "resumed": replayed > 0,
            "replayed_probes": replayed,
            "resume_key": checkpoint.key if checkpoint else None,
        }
        observed=pedal.status()
        _,_,observed_tone,observed_level=_knobs(observed)
        kept=result['kept']
        verified=(observed.get('name')==side_b.get('name') and
                  abs(observed_tone-kept['tone'])<.0001 and abs(observed_level-kept['level'])<.0001)
        result['recovery']={'attempted':not passed,'verified':verified,'expected':kept,
                            'observed':{'tone':observed_tone,'level':observed_level},'errors':[]}
        if not verified:
            result.update(ok=False,passed=False,state='recovery_required')
            return result
        if checkpoint and best is None and (failure in ("no feasible grid candidate", "local_model_or_constraints_unresolved") or (failure == "no feasible short-clip candidate" and len(found["candidates"]) == 3)):
            checkpoint.finish_without_candidate(result)
        return result
    except Exception as exc:
        recovery={"attempted":True,"verified":False,"expected":{"tone":tone,"level":level},"errors":[]}
        try:
            _set_tone_level(pedal, snapshot_b, slot, tone, level)
            observed=pedal.status()
            _,_,actual_tone,actual_level=_knobs(observed)
            recovery['observed']={'tone':actual_tone,'level':actual_level,'name':observed.get('name')}
            recovery['verified']=(observed.get('name')==side_b.get('name') and
                abs(actual_tone-tone)<.0001 and abs(actual_level-level)<.0001)
        except Exception as restore_error:
            recovery['errors'].append(str(restore_error))
        result={"ok":False,"passed":False,"state":"failed" if recovery['verified'] else "recovery_required",
                "error":str(exc),"recovery":recovery}
        return result

    finally:
        if bundle is not None:
            try:
                closer(bundle)
                if closer is close_reamp_session:
                    observed=pedal.status()
                    source=pedal.read_input_source().get('source')
                    if observed.get('snapshot')!=bundle.snapshot or source!=bundle.source:
                        raise RuntimeError('input/snapshot readback differs from original')
            except Exception as cleanup_error:
                result.update(ok=False,passed=False,state='recovery_required')
                recovery=result.setdefault('recovery',{'attempted':True,'verified':False,'errors':[]})
                recovery['verified']=False
                recovery['expected_input']=bundle.source
                recovery['expected_snapshot']=bundle.snapshot
                recovery.setdefault('errors',[]).append(str(cleanup_error))



def jobs_dir() -> Path:
    path = takes_dir() / "ab" / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_job(job_id: str, payload: dict) -> Path:
    path = jobs_dir() / f"{job_id}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)
    return path


def read_job(job_id: str) -> dict | None:
    path = jobs_dir() / f"{job_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def mark_interrupted_jobs() -> list[str]:
    """A server that died mid-job cannot put the knobs back. Mark the file."""
    marked = []
    for path in jobs_dir().glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("state") == "running":
            payload["state"] = "interrupted"
            payload["error"] = "the server stopped while this job was running"
            write_job(path.stem, payload)
            marked.append(path.stem)
    return marked


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]

"""Similarity search over measured tone profiles (P2.6); offline, read-only, no hardware.

Distance is a weighted tolerance distance over the requested features only:

    e_f   = max(0, x_f - eps_f) / s_f,   eps_f = max(tolerance_f, repeat_error_f)
    x_f   = |value - target| (exact), target - value (at_least), value - target (at_most)
    D     = sqrt(sum(w_f * e_f^2) / sum(w_f))   over features with a measured value

A feature is met when x_f <= eps_f; s is the feature scale. Tone words give
one-sided targets ("brighter" means at least that much more, not exactly that
much); explicit numeric targets are exact unless a direction is given.

Primary targets are the directional ones (all targets when none is
directional); exact targets beside them act as constraints such as "keep the
attack". targets_met_fraction is the met share of primary target weight; a
candidate meeting none is low confidence, under half is downgraded once.

Missing values never count as zero or as a match; they lower coverage instead,
which is reported separately and added as a penalty to the ranking score.
Coverage is taken over every requested input and feature, so a candidate
measured on one of two requested DIs has at most 50 % coverage. Each replay
input is scored on its own and the measured inputs are combined as RMS.

Modes:

- base_tone:    amp_cab configurations, input->output relation against the DI
- effect_delta: effect configurations, B-minus-A against their own Amp+Cab base
- full_chain:   measured presets (full_chain io) and measured Amp+Cab+effect
                combinations (effect io against the DI), plus estimates base+effect
                over additive features for combinations without that measurement
                (flagged needs_measurement)

Results are metric distances; they do not say which tone is good.
"""
from __future__ import annotations

import math

from podgoai.analyze.relations import profile_vector as pv

MODES = ("base_tone", "effect_delta", "full_chain")
COVERAGE_PENALTY = 1.0
MIN_COVERAGE_CONFIDENT = 0.8
MIN_MET_FRACTION = 0.5
TIERS = {1: "same_chain", 2: "similar_amp_cab", 3: "different_amp_cab", 4: "estimated"}
CONFIDENCE = ("high", "medium", "low")
DIRECTIONS = ("exact", "at_least", "at_most")


def normalize_targets(targets: dict) -> dict:
    """{feature: number | {value, tolerance?, weight?, direction?}} -> {feature: {value, tolerance, weight, ...}}."""
    if not isinstance(targets, dict) or not targets:
        raise ValueError("targets must name at least one profile feature")
    out = {}
    for name, spec in targets.items():
        feature = pv.BY_NAME.get(name)
        if feature is None:
            raise ValueError(f"unknown profile feature {name}")
        spec = {"value": spec} if not isinstance(spec, dict) else dict(spec)
        value = _finite(spec.get("value"))
        tolerance = _finite(spec.get("tolerance", feature.tolerance))
        weight = _finite(spec.get("weight", 1.0))
        if value is None or tolerance is None or tolerance < 0 or weight is None or weight <= 0:
            raise ValueError(f"{name} needs a finite value, nonnegative tolerance and positive weight")
        direction = spec.get("direction", "exact")
        if direction not in DIRECTIONS:
            raise ValueError(f"{name} direction must be one of " + ", ".join(DIRECTIONS))
        out[name] = {"value": value, "tolerance": tolerance, "weight": weight, "direction": direction,
                     "scale": feature.scale, "unit": feature.unit}
    return out


def _excess(delta: float, direction: str) -> float:
    """How far value - target lies on the wrong side, before tolerance."""
    return -delta if direction == "at_least" else delta if direction == "at_most" else abs(delta)


def _finite(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def score_input(features: dict, targets: dict) -> dict:
    """Distance, coverage and per-feature detail for one input's feature map {name: (value, repeat_error)}."""
    total_weight = sum(t["weight"] for t in targets.values())
    present_weight, accumulated, detail = 0.0, 0.0, {}
    for name, target in targets.items():
        value, repeat = features.get(name, (None, None))
        if value is None:
            detail[name] = {"value": None, "missing": True}
            continue
        eps = max(target["tolerance"], repeat or 0.0)
        delta = value - target["value"]
        excess = _excess(delta, target.get("direction", "exact"))
        error = max(0.0, excess - eps) / target["scale"]
        accumulated += target["weight"] * error * error
        present_weight += target["weight"]
        detail[name] = {"value": round(value, 4), "delta": round(delta, 4), "epsilon": round(eps, 4),
                        "error": round(error, 4), "met": excess <= eps,
                        "noise_limited": bool(repeat and repeat > target["tolerance"])}
    distance = math.sqrt(accumulated / present_weight) if present_weight else None
    return {"distance": distance, "coverage": present_weight / total_weight if total_weight else 0.0,
            "detail": detail}


def combine(inputs: list[dict], requested: int | None = None) -> dict:
    """RMS distance over measured inputs; coverage over every requested input (a missing one counts 0)."""
    distances = [i["distance"] for i in inputs if i["distance"] is not None]
    slots = max(requested or 0, len(inputs))
    coverage = sum(i["coverage"] for i in inputs) / slots if slots else 0.0
    distance = math.sqrt(sum(d * d for d in distances) / len(distances)) if distances else None
    score = None if distance is None else distance + COVERAGE_PENALTY * (1.0 - coverage)
    return {"distance": distance, "coverage": coverage, "score": score}


def tier_for(config: dict, context: dict | None, estimated: bool = False) -> int:
    if estimated:
        return 4
    if not context:
        return 3
    base = config.get("base_config_id") or (config["config_id"] if config.get("profile_type") == "amp_cab" else None)
    if context.get("config_id") and context["config_id"] in (config["config_id"], base):
        return 1
    if (context.get("amp_model") and context["amp_model"] == config.get("amp_model")) or (
            context.get("cab_model") and context["cab_model"] == config.get("cab_model")):
        return 2
    return 3


def confidence(tier: int, coverage: float, inputs: int, noise_limited: bool,
               met_fraction: float | None = None) -> tuple[str, list[str]]:
    level = 0 if tier == 1 else 2 if tier == 4 else 1
    downgrades = []
    if coverage < MIN_COVERAGE_CONFIDENT:
        downgrades.append("coverage_below_0.8")
    if inputs < 2:
        downgrades.append("single_input")
    if noise_limited:
        downgrades.append("repeat_noise_exceeds_tolerance")
    if met_fraction is not None and met_fraction < MIN_MET_FRACTION:
        downgrades.append("no_target_met" if met_fraction == 0 else "most_target_weight_unmet")
        if met_fraction == 0:
            return CONFIDENCE[2], downgrades
    return CONFIDENCE[min(2, level + len(downgrades))], downgrades


def context_differences(config: dict, context: dict | None) -> list[str]:
    if not context:
        return []
    found = []
    for key in ("amp_model", "cab_model"):
        if context.get(key) and config.get(key) and context[key] != config[key]:
            found.append(f"{key}: {config[key]} (context {context[key]})")
    relative = (config.get("chain") or {}).get("relative_to_amp") if isinstance(config.get("chain"), dict) else None
    if context.get("relative_to_amp") and relative and relative != context["relative_to_amp"]:
        found.append(f"position {relative} amp (context {context['relative_to_amp']})")
    return found


def _rows(store, profile_type: str, relation: str, *, category=None, model=None, input_ids=None) -> dict:
    """config_id -> {config, inputs: {input_id: {name: (value, repeat_error)}}} for the latest versions."""
    query = ("SELECT m.measurement_id, m.config_id, m.input_id, m.input_name, m.profile_vector_version "
             "FROM measurements m JOIN configurations c ON c.config_id = m.config_id "
             "WHERE c.profile_type=? AND m.relation=? AND m.profile_vector_version=?")
    args = [profile_type, relation, pv.PROFILE_VECTOR_VERSION]
    if category:
        query += " AND c.category=?"
        args.append(category)
    if model:
        query += " AND c.model=?"
        args.append(model)
    found = {}
    for row in store.db.execute(query + " ORDER BY m.measured_at", args):
        if input_ids and row["input_id"] not in input_ids and row["input_name"] not in input_ids:
            continue
        features = {r["name"]: (r["value"], r["repeat_error"]) for r in store.db.execute(
            "SELECT name, value, repeat_error FROM features WHERE measurement_id=?", (row["measurement_id"],))}
        entry = found.setdefault(row["config_id"], {"inputs": {}, "names": {}})
        entry["inputs"][row["input_id"]] = features
        entry["names"][row["input_id"]] = row["input_name"]
    for config_id, entry in found.items():
        entry["config"] = store.configuration(config_id)
    return found


def _estimated_full_chain(store, input_ids=None) -> dict:
    """Effect ab + its base io, summed over additive features only; never a measurement."""
    bases = _rows(store, "amp_cab", "io", input_ids=input_ids)
    effects = _rows(store, "effect", "ab", input_ids=input_ids)
    additive = {f.name for f in pv.FEATURES if f.additive}
    found = {}
    for config_id, effect in effects.items():
        base = bases.get(effect["config"].get("base_config_id"))
        if base is None:
            continue
        inputs = {}
        for input_id, features in effect["inputs"].items():
            if input_id not in base["inputs"]:
                continue
            combined = {}
            for name in additive:
                b, e = base["inputs"][input_id].get(name, (None, None)), features.get(name, (None, None))
                if b[0] is None or e[0] is None:
                    continue
                errors = [x for x in (b[1], e[1]) if x is not None]
                combined[name] = (b[0] + e[0], math.sqrt(sum(x * x for x in errors)) if errors else None)
            inputs[input_id] = combined
        if inputs:
            found["estimate:" + config_id] = {"config": effect["config"], "inputs": inputs,
                                              "names": effect["names"], "estimated_from": [
                                                  effect["config"]["base_config_id"], config_id]}
    return found


def _sources(config: dict) -> list[str]:
    return sorted({s["preset_slot"] for s in config.get("sources") or [] if s.get("preset_slot")})


def _block_settings(config: dict) -> list[dict]:
    parameters = config.get("parameters") or {}
    chain = config.get("chain") or {}
    if config["profile_type"] == "amp_cab":
        return [
            {"category": category, "model": config.get(f"{role}_model"),
             "parameters": parameters.get(role), "source_slot": chain.get(f"{role}_slot")}
            for role, category in (("amp", "Amp"), ("cab", "Cab"))
        ]
    return [{"category": config.get("category"), "model": config.get("model"),
             "parameters": parameters, "source_slot": config.get("position"),
             "relative_to_amp": chain.get("relative_to_amp")}]


def search(store, mode: str, targets: dict, *, context: dict | None = None, category: str | None = None,
           model: str | None = None, input_ids: list[str] | None = None, top_k: int = 10,
           include_estimates: bool = True) -> dict:
    if mode not in MODES:
        raise ValueError("mode must be one of " + ", ".join(MODES))
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("top_k must be 1..100")
    targets = normalize_targets(targets)
    relation = "ab" if mode == "effect_delta" else "io"
    wrong = [n for n in targets if pv.BY_NAME[n].source(relation) is None]
    if wrong:
        raise ValueError(f"features not measured for {mode}: " + ", ".join(wrong))
    pools = []
    if mode == "base_tone":
        pools.append((_rows(store, "amp_cab", "io", input_ids=input_ids), False))
    elif mode == "effect_delta":
        pools.append((_rows(store, "effect", "ab", category=category, model=model, input_ids=input_ids), False))
    else:
        if not category and not model:
            pools.append((_rows(store, "full_chain", "io", input_ids=input_ids), False))
        combos = _rows(store, "effect", "io", category=category, model=model, input_ids=input_ids)
        pools.append((combos, False))
        if include_estimates:
            estimates = {k: v for k, v in _estimated_full_chain(store, input_ids).items()
                         if v["config"]["config_id"] not in combos}
            pools.append((estimates, True))
    primary = sorted(n for n, t in targets.items() if t["direction"] != "exact") or sorted(targets)
    names = {i: n for pool, _ in pools for entry in pool.values() for i, n in entry["names"].items()}
    requested = list(input_ids) if input_ids else sorted({i for pool, _ in pools for e in pool.values()
                                                          for i in e["inputs"]})
    candidates = []
    for pool, estimated in pools:
        for key, entry in pool.items():
            config = entry["config"]
            if estimated and (category and config.get("category") != category or model and config.get("model") != model):
                continue
            per_input = {i: score_input(f, targets) for i, f in entry["inputs"].items()}
            present = {token for token in requested for i in entry["inputs"]
                       if token in (i, entry["names"].get(i))}
            missing_inputs = [names.get(t, t) for t in requested if t not in present]
            overall = combine(list(per_input.values()), len(requested))
            if overall["score"] is None:
                continue
            noise_limited = sorted({n for s in per_input.values() for n, d in s["detail"].items()
                                    if d.get("noise_limited")})
            unmet, reasons, missing = [], [], set()
            met_weight = measured_weight = 0.0
            for name, target in targets.items():
                details = [s["detail"][name] for s in per_input.values()]
                values = [d for d in details if not d.get("missing")]
                if len(values) < len(details):
                    missing.add(name)
                if not values:
                    continue
                worst = max(values, key=lambda d: (d["error"], abs(d["delta"])))
                line = {"feature": name, "target": target["value"], "direction": target["direction"],
                        "value": worst["value"], "delta": worst["delta"],
                        "tolerance": worst["epsilon"], "error": worst["error"], "unit": target["unit"]}
                met = all(d["met"] for d in values)
                (reasons if met else unmet).append(line)
                if name in primary:
                    measured_weight += target["weight"]
                    met_weight += target["weight"] if met else 0.0
            met_fraction = met_weight / measured_weight if measured_weight else None
            tier = tier_for(config, context, estimated)
            level, downgrades = confidence(tier, overall["coverage"], len(per_input), bool(noise_limited),
                                           met_fraction)
            if estimated:
                unmet.extend({"feature": n, "reason": "not additive; needs measurement"} for n in targets
                             if not pv.BY_NAME[n].additive)
            candidates.append({
                "config_id": config["config_id"], "profile_type": config["profile_type"],
                "measured_as": ("estimate: amp_cab io + effect ab" if estimated
                                else "amp_cab+effect vs DI" if config["profile_type"] == "effect" and relation == "io"
                                else f"{config['profile_type']} {relation}"),
                "missing_inputs": missing_inputs,
                "category": config.get("category"), "model": config.get("model"),
                "display_name": config.get("display_name"), "amp_model": config.get("amp_model"),
                "cab_model": config.get("cab_model"), "parameters": config.get("parameters"),
                "block_settings": _block_settings(config) if mode != "full_chain" else [],
                "base_config_id": config.get("base_config_id"),
                "sources": _sources(config), "distance": round(overall["distance"], 4),
                "coverage": round(overall["coverage"], 4), "score": round(overall["score"], 4),
                "targets_met_fraction": None if met_fraction is None else round(met_fraction, 4),
                "inputs": {entry["names"].get(i) or i: {"distance": None if s["distance"] is None
                                                        else round(s["distance"], 4),
                                                        "coverage": round(s["coverage"], 4)}
                           for i, s in per_input.items()},
                "tier": tier, "tier_name": TIERS[tier], "confidence": level, "downgrades": downgrades,
                "reasons": sorted(reasons, key=lambda r: abs(r["delta"]))[:5],
                "unmet": sorted(unmet, key=lambda r: -(r.get("error") or 0.0)),
                "missing_features": sorted(missing), "noise_limited_features": noise_limited,
                "context_differences": context_differences(config, context),
                "needs_measurement": estimated, "estimated_from": entry.get("estimated_from")})
    candidates.sort(key=lambda c: (c["score"], c["tier"]))
    best = max((c["targets_met_fraction"] or 0.0 for c in candidates), default=0.0)
    return {"mode": mode, "relation": relation, "targets": targets, "context": context,
            "considered": len(candidates), "primary_targets": primary,
            "best_targets_met_fraction": round(best, 4),
            "match": ("no candidate meets at least half of the primary target weight; the ranking is closest-first only"
                      if best < MIN_MET_FRACTION else
                      "at least one candidate meets half or more of the primary target weight"),
            "candidates": candidates[:top_k],
            "profile_vector_version": pv.PROFILE_VECTOR_VERSION,
            "note": "metric tolerance distance over measured features; not a tone-quality or preference judgment"}


def profile(store, config_id: str, include_result: bool = False) -> dict:
    """One configuration with its measurements and feature values."""
    config = store.configuration(config_id)
    if config is None:
        raise ValueError(f"unknown configuration {config_id}")
    measurements = store.measurements_for(config_id, with_result=include_result)
    return {"configuration": config, "measurements": measurements,
            "base": store.configuration(config["base_config_id"]) if config.get("base_config_id") else None,
            "feedback": store.feedback(config_id)}


def population_median(store, mode: str, input_ids=None) -> dict:
    """Median of each feature over the mode's measured pool (a neutral reference for vocabulary targets)."""
    import statistics
    pools = {"base_tone": [("amp_cab", "io")], "effect_delta": [("effect", "ab")],
             "full_chain": [("full_chain", "io"), ("effect", "io")]}[mode]
    entries = [e for profile_type, relation in pools
               for e in _rows(store, profile_type, relation, input_ids=input_ids).values()]
    values: dict[str, list[float]] = {}
    for entry in entries:
        for features in entry["inputs"].values():
            for name, (value, _repeat) in features.items():
                if value is not None:
                    values.setdefault(name, []).append(value)
    return {name: statistics.median(v) for name, v in values.items()}


def request(store, mode: str, *, targets: dict | None = None, tolerances: dict | None = None,
            weights: dict | None = None, words: list[str] | None = None, context_config_id: str = "",
            inputs: list[str] | None = None, category: str = "", model: str = "", top_k: int = 10) -> dict:
    """Words and explicit targets -> one search; explicit targets override word targets per feature."""
    from podgoai.record import tone_vocabulary
    if mode not in MODES:
        raise ValueError("mode must be one of " + ", ".join(MODES))
    context, reference, reference_source = None, None, None
    if context_config_id:
        config = store.configuration(context_config_id)
        if config is None:
            raise ValueError(f"unknown context configuration {context_config_id}")
        chain = config.get("chain") if isinstance(config.get("chain"), dict) else {}
        context = {"config_id": config["config_id"], "amp_model": config.get("amp_model"),
                   "cab_model": config.get("cab_model"), "relative_to_amp": chain.get("relative_to_amp")}
    vocabulary = None
    if words:
        if mode != "effect_delta":
            if context:
                config = store.configuration(context["config_id"])
                anchors = [config["config_id"]] if mode == "full_chain" or config["profile_type"] != "effect" else []
                for anchor in anchors + [config.get("base_config_id")]:
                    reference = reference_features(store, anchor, "io", inputs) if anchor else None
                    if reference:
                        reference_source = anchor
                        break
            if reference is None:
                reference = population_median(store, mode, inputs) or None
                reference_source = "population_median" if reference else None
        vocabulary = tone_vocabulary.interpret(words, mode, reference)
        vocabulary["reference_source"] = reference_source
    merged = dict((vocabulary or {}).get("targets") or {})
    for name, value in (targets or {}).items():
        spec = dict(value) if isinstance(value, dict) else {"value": value}
        spec.setdefault("direction", "exact")
        merged[name] = {**merged.get(name, {}), **spec}
    for name, value in (tolerances or {}).items():
        if name in merged:
            merged[name] = {**merged[name], "tolerance": value}
    for name, value in (weights or {}).items():
        if name in merged:
            merged[name] = {**merged[name], "weight": value}
    if not merged:
        return {"ok": False, "error": "no searchable targets", "vocabulary": vocabulary}
    result = search(store, mode, merged, context=context, category=category or None, model=model or None,
                    input_ids=inputs or None, top_k=top_k)
    return {"ok": True, **result, "vocabulary": vocabulary}


def reference_features(store, config_id: str, relation: str, input_ids=None) -> dict:
    """Mean feature values of one measured configuration across its inputs."""
    rows = [m for m in store.measurements_for(config_id, relation)
            if not input_ids or m["input_id"] in input_ids or m["input_name"] in input_ids]
    values: dict[str, list[float]] = {}
    for m in rows:
        for name, f in m["features"].items():
            if f["value"] is not None:
                values.setdefault(name, []).append(f["value"])
    return {name: sum(v) / len(v) for name, v in values.items()}

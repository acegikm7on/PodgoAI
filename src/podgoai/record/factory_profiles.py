"""Factory presets -> tone-profile configurations and measurement variants (P2.3), offline.

Policy per block category:
- Amp + Cab: one ``amp_cab`` configuration per preset, measured against the DI
  with every other block off.
- Dist, Dyn, Delay, Reverb, Mod, Pitch, Filter: one ``effect`` configuration per
  placement, measured ON minus OFF against that preset's Amp+Cab baseline, at
  its factory position with its factory knobs.
- EQ (preset or effects EQ): ``eq_setting``, stored settings only.
- Wah, Volume and Send/Return are not profiled; the baseline turns them off.
  The input gate is not profiled either and stays as stored (the pedal rejects
  gate writes on Factory presets). A bypassed Volume block passes the signal at unity, which
  keeps every render independent of the expression pedal position.
Parameter values are the stored values with the selected snapshot's
snapshot-controller values applied, the state the pedal shows after recall.
"""
from __future__ import annotations

import copy

from podgoai.preset import catalog
from podgoai.record.tone_profiles import config_id_for, content_hash
from podgoai.tone.common import slot_label

EFFECT_CATEGORIES = ("Dist", "Dyn", "Delay", "Reverb", "Mod", "Pitch", "Filter")
EQ_CATEGORIES = ("EQ",)
EXCLUDED_CATEGORIES = ("Wah", "Vol", "Send/Return")
BASE_ON = ("Amp", "Cab")
SNAPSHOT_CONTROLLER = 11
_LAYOUT_ATTRIBUTES = {"@model", "@enabled", "@position", "@type", "@no_snapshot_bypass"}


def _blocks(dsp: dict) -> list[tuple[int, str, dict]]:
    rows = []
    for key, block in dsp.items():
        if key.startswith("block") and isinstance(block, dict) and block.get("@model"):
            rows.append((int(key[5:]), key, block))
    return sorted(rows)


def _snapshot(tone: dict) -> tuple[int, dict]:
    index = int((tone.get("global") or {}).get("@current_snapshot", 0) or 0)
    entry = tone.get(f"snapshot{index}") or {}
    return index, entry if entry.get("@valid") else {}


def block_parameters(tone: dict, key: str, block: dict, snapshot: dict) -> dict:
    """Stored values plus audible attributes, with snapshot-controller values of the snapshot applied."""
    params = {name: copy.deepcopy(value) for name, value in block.items() if name not in _LAYOUT_ATTRIBUTES}
    controllers = ((tone.get("controller") or {}).get("dsp0") or {}).get(key) or {}
    values = ((snapshot.get("controllers") or {}).get("dsp0") or {}).get(key) or {}
    for name, definition in controllers.items():
        if (isinstance(definition, dict) and definition.get("@controller") == SNAPSHOT_CONTROLLER
                and isinstance(values.get(name), dict) and "@value" in values[name]):
            params[name] = values[name]["@value"]
    return params


def _factory_enabled(snapshot: dict, key: str, block: dict) -> bool:
    enables = ((snapshot.get("blocks") or {}).get("dsp0") or {})
    return bool(enables[key]) if key in enables else bool(block.get("@enabled", True))


def _display(model: str) -> str | None:
    info = catalog.model_info(model)
    return info.display_name if info else None


def _variant_hash(blocks: list[dict], enabled: dict[str, bool], output: dict) -> str:
    audible = [[b["slot"], b["model"], b["parameters"]] for b in blocks if enabled.get(str(b["slot"]))]
    return content_hash({"blocks": audible, "output": output, "gate": False, "input": "USB 3/4"})


def preset_profile(body: dict, slot: int, source: str = "factory", *, include_original: bool = False) -> dict:
    """Configurations and render variants of one preset body; never touches hardware."""
    tone = body["tone"]
    dsp = tone.get("dsp0") or {}
    snapshot_index, snapshot = _snapshot(tone)
    label = slot_label(slot)
    name = (body.get("meta") or {}).get("name")
    origin = f"{source}:{label}"
    blocks = []
    for position, key, block in _blocks(dsp):
        model = block["@model"]
        blocks.append({"slot": position, "key": key, "model": model,
                       "category": catalog.display_category(model), "display_name": _display(model),
                       "parameters": block_parameters(tone, key, block, snapshot),
                       "factory_enabled": _factory_enabled(snapshot, key, block)})
    output = {k: v for k, v in (dsp.get("output") or {}).items() if not k.startswith("@")}
    source_body_hash = content_hash({"dsp0": dsp, "snapshot": snapshot, "controller": tone.get("controller")})
    valid_snapshots = sum(1 for i in range(4) if (tone.get(f"snapshot{i}") or {}).get("@valid"))
    profile = {"slot": slot, "slot_label": label, "name": name, "snapshot": snapshot_index,
               "valid_snapshots": valid_snapshots, "source": origin,
               "source_body_hash": source_body_hash, "supported": True, "reason": None,
               "expected_models": {str(b["slot"]): b["model"] for b in blocks},
               "blocks": blocks, "configurations": [], "excluded": [], "variants": []}
    amps = [b for b in blocks if b["category"] == "Amp"]
    cabs = [b for b in blocks if b["category"] == "Cab"]
    if len(amps) != 1 or len(cabs) != 1:
        profile.update(supported=False, reason=f"expected one Amp and one Cab, found {len(amps)} and {len(cabs)}")
        return profile
    amp, cab = amps[0], cabs[0]
    common = {"source": origin, "preset_slot": label, "preset_name": name, "snapshot": snapshot_index,
              "source_body_hash": source_body_hash, "amp_model": amp["model"], "cab_model": cab["model"]}
    amp_cab_hash = content_hash({"type": "amp_cab", "amp": [amp["model"], amp["parameters"]],
                                 "cab": [cab["model"], cab["parameters"]], "cab_after_amp": cab["slot"] > amp["slot"]})
    amp_cab_id = config_id_for("amp_cab", amp_cab_hash)
    profile["amp_cab_config_id"] = amp_cab_id
    profile["configurations"].append({
        **common, "config_id": amp_cab_id, "profile_type": "amp_cab", "category": "Amp+Cab",
        "model": f"{amp['model']}+{cab['model']}",
        "display_name": f"{amp['display_name'] or amp['model']} + {cab['display_name'] or cab['model']}",
        "position": amp["slot"], "parameters": {"amp": amp["parameters"], "cab": cab["parameters"]},
        "chain": {"amp_slot": amp["slot"], "cab_slot": cab["slot"]}, "config_hash": amp_cab_hash})
    base = {str(b["slot"]): b["category"] in BASE_ON for b in blocks}
    profile["variants"].append({"id": "base", "kind": "base", "slot": None, "enabled": base,
                                "config_id": amp_cab_id, "variant_hash": _variant_hash(blocks, base, output)})
    for block in blocks:
        category = block["category"]
        relative = "pre" if block["slot"] < amp["slot"] else "post"
        if category in EFFECT_CATEGORIES or category in EQ_CATEGORIES:
            kind = "effect" if category in EFFECT_CATEGORIES else "eq_setting"
            config_hash = content_hash({"type": kind, "model": block["model"], "category": category,
                                        "position": block["slot"], "relative": relative,
                                        "params": block["parameters"], "base": amp_cab_hash})
            config_id = config_id_for(kind, config_hash)
            profile["configurations"].append({
                **common, "config_id": config_id, "profile_type": kind, "category": category,
                "model": block["model"], "display_name": block["display_name"], "position": block["slot"],
                "parameters": block["parameters"], "chain": {"relative_to_amp": relative,
                                                             "factory_enabled": block["factory_enabled"]},
                "config_hash": config_hash, "base_config_id": amp_cab_id})
            if kind == "effect":
                enabled = {**base, str(block["slot"]): True}
                profile["variants"].append({"id": f"fx{block['slot']}", "kind": "effect", "slot": block["slot"],
                                            "enabled": enabled, "config_id": config_id,
                                            "variant_hash": _variant_hash(blocks, enabled, output)})
        elif category not in BASE_ON:
            profile["excluded"].append({"slot": block["slot"], "model": block["model"], "category": category,
                                        "reason": "not profiled; off in every render" if category in
                                        EXCLUDED_CATEGORIES else "category outside the P2 policy"})
    chain = [{"slot": b["slot"], "model": b["model"], "enabled": b["factory_enabled"], "parameters": b["parameters"]}
             for b in blocks]
    full_hash = content_hash({"type": "full_chain", "chain": chain, "output": output})
    full_id = config_id_for("full_chain", full_hash)
    profile["configurations"].append({
        **common, "config_id": full_id, "profile_type": "full_chain", "category": "Preset",
        "model": name, "display_name": name, "position": None, "parameters": {"output": output},
        "chain": chain, "config_hash": full_hash, "base_config_id": amp_cab_id})
    profile["full_chain_config_id"] = full_id
    if include_original:
        enabled = {str(b["slot"]): b["factory_enabled"] for b in blocks}
        profile["variants"].append({"id": "original", "kind": "original", "slot": None, "enabled": enabled,
                                    "config_id": full_id, "variant_hash": _variant_hash(blocks, enabled, output),
                                    "note": "expression-controlled blocks follow the pedal position"})
    return profile


def build_configurations(presets: list[dict | None], source: str = "factory", *, include_original: bool = False,
                         slots: list[int] | None = None) -> dict:
    profiles = []
    for slot, body in enumerate(presets):
        if body is None or "tone" not in body or (slots is not None and slot not in slots):
            continue
        profiles.append(preset_profile(body, slot, source, include_original=include_original))
    configurations = [row for profile in profiles for row in profile["configurations"]]
    return {"presets": profiles, "configurations": configurations, "summary": summarize(profiles)}


def summarize(profiles: list[dict]) -> dict:
    supported = [p for p in profiles if p["supported"]]
    rows = [c for p in supported for c in p["configurations"]]
    by_type = {}
    for row in rows:
        by_type.setdefault(row["profile_type"], []).append(row)
    amp_cab = by_type.get("amp_cab", [])
    effects = by_type.get("effect", [])
    variants = [v for p in supported for v in p["variants"]]
    excluded = {}
    for p in supported:
        for item in p["excluded"]:
            excluded[item["category"]] = excluded.get(item["category"], 0) + 1
    return {
        "presets": len(profiles), "supported_presets": len(supported),
        "unsupported": [{"slot": p["slot_label"], "reason": p["reason"]} for p in profiles if not p["supported"]],
        "amp_models": len({r["amp_model"] for r in amp_cab}), "cab_models": len({r["cab_model"] for r in amp_cab}),
        "amp_cab_model_pairs": len({(r["amp_model"], r["cab_model"]) for r in amp_cab}),
        "amp_cab_configurations": len({r["config_hash"] for r in amp_cab}),
        "effect_models": len({r["model"] for r in effects}), "effect_placements": len(effects),
        "effect_configurations": len({r["config_hash"] for r in effects}),
        "eq_settings": len(by_type.get("eq_setting", [])),
        "effects_by_category": {c: sum(1 for r in effects if r["category"] == c) for c in EFFECT_CATEGORIES},
        "excluded_blocks": excluded,
        "multi_snapshot_presets": sum(1 for p in supported if p.get("valid_snapshots", 0) > 1),
        "renders_per_input": len(variants),
        "unique_renders_per_input": len({v["variant_hash"] for v in variants}),
    }

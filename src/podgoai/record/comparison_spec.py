"""Unified comparison specification, diff-based preparation, and verification."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

PARAM_TOLERANCE = 1e-4
_EXTERNAL_UNVERIFIED_DEFAULTS = (
    "physical_amp_knobs",
    "cab_or_speaker_volume",
    "room_monitoring_level",
)


def _canonical(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def spec_digest(spec: dict[str, Any]) -> str:
    """Stable content digest ignoring cosmetic labels, notes, and dates."""
    core = {
        "source_preset": spec.get("source_preset"),
        "work_slot": spec.get("work_slot"),
        "takes": spec.get("takes"),
        "snapshot_a": spec.get("snapshot_a"),
        "snapshot_b": spec.get("snapshot_b"),
        "input_source": spec.get("input_source"),
        "keep_blocks": spec.get("keep_blocks"),
        "bypass_slots": spec.get("bypass_slots"),
        "enable_slots": spec.get("enable_slots"),
        "ab_diff": spec.get("ab_diff"),
        "target": spec.get("target"),
        "external_context": spec.get("external_context"),
        "validation_chain": spec.get("validation_chain"),
    }
    encoded = json.dumps(_canonical(core), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_external_context(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize external amp/monitoring context and mark unverified hardware fields."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("external_context must be a dict")
    amp_settings = dict(raw.get("amp_settings") or {})
    monitoring_path = raw.get("monitoring_path")
    unverified = list(raw.get("unverified_external_fields") or [])
    if not amp_settings and "physical_amp_knobs" not in unverified:
        unverified.append("physical_amp_knobs")
    if not monitoring_path and "room_monitoring_level" not in unverified:
        unverified.append("room_monitoring_level")
    for key in _EXTERNAL_UNVERIFIED_DEFAULTS:
        if key not in unverified and raw.get(f"{key}_verified") is not True:
            unverified.append(key)
    return {
        "rig_id": raw.get("rig_id"),
        "revision": raw.get("revision"),
        "settings": dict(raw.get("settings") or {}),
        "amp_settings": amp_settings,
        "monitoring_path": monitoring_path,
        "unverified_external_fields": sorted(set(str(x) for x in unverified)),
    }


def _normalize_slot_list(raw: Any, name: str) -> list[int]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a list of slot indices")
    slots: list[int] = []
    for item in raw:
        idx = int(item)
        if idx < 0:
            raise ValueError(f"{name} contains negative slot index: {idx}")
        if idx not in slots:
            slots.append(idx)
    return sorted(slots)


def parse_comparison_spec(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a unified comparison specification."""
    if not isinstance(raw, dict):
        raise ValueError("comparison spec must be a dict")
    snapshot_a = int(raw.get("snapshot_a", 0))
    snapshot_b = int(raw.get("snapshot_b", 1))
    if not (0 <= snapshot_a <= 3 and 0 <= snapshot_b <= 3):
        raise ValueError("snapshot_a and snapshot_b must be in 0..3")
    if snapshot_a == snapshot_b:
        raise ValueError("snapshot_a and snapshot_b must differ")

    takes = [str(x).strip() for x in (raw.get("takes") or []) if str(x).strip()]
    keep_blocks: list[dict[str, Any]] = []
    for block in raw.get("keep_blocks") or []:
        if not isinstance(block, dict) or "slot" not in block:
            raise ValueError("each keep_blocks entry must be a dict with 'slot'")
        entry: dict[str, Any] = {"slot": int(block["slot"])}
        if block.get("model") is not None:
            entry["model"] = str(block["model"])
        if "enabled" in block and block["enabled"] is not None:
            entry["enabled"] = bool(block["enabled"])
        if block.get("params") is not None:
            entry["params"] = dict(block["params"])
        keep_blocks.append(entry)

    bypass_slots = _normalize_slot_list(raw.get("bypass_slots"), "bypass_slots")
    enable_slots = _normalize_slot_list(raw.get("enable_slots"), "enable_slots")
    overlap = set(bypass_slots) & set(enable_slots)
    if overlap:
        raise ValueError(f"slots cannot be in both bypass_slots and enable_slots: {sorted(overlap)}")

    ab_raw = raw.get("ab_diff") or {}
    if not isinstance(ab_raw, dict):
        raise ValueError("ab_diff must be a dict")
    ab_slot = int(ab_raw["slot"]) if ab_raw.get("slot") is not None else None
    ab_diff = {
        "slot": ab_slot,
        "model": str(ab_raw["model"]) if ab_raw.get("model") is not None else None,
        "a_enabled": bool(ab_raw.get("a_enabled", False)),
        "b_enabled": bool(ab_raw.get("b_enabled", True)),
        "a_params": dict(ab_raw.get("a_params") or {}),
        "b_params": dict(ab_raw.get("b_params") or {}),
        "allowed_diff_fields": sorted(
            set(str(x) for x in (ab_raw.get("allowed_diff_fields") or ["enabled", "params"]))
        ),
    }

    spec = {
        "source_preset": dict(raw["source_preset"]) if raw.get("source_preset") else None,
        "work_slot": dict(raw["work_slot"]) if raw.get("work_slot") else None,
        "takes": takes,
        "snapshot_a": snapshot_a,
        "snapshot_b": snapshot_b,
        "input_source": str(raw["input_source"]) if raw.get("input_source") else None,
        "keep_blocks": keep_blocks,
        "bypass_slots": bypass_slots,
        "enable_slots": enable_slots,
        "ab_diff": ab_diff,
        "target": dict(raw.get("target") or {}),
        "external_context": normalize_external_context(raw.get("external_context")),
        "validation_chain": dict(raw["validation_chain"]) if raw.get("validation_chain") else None,
    }
    spec["spec_digest"] = spec_digest(spec)
    return spec


def _same_param(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= PARAM_TOLERANCE
    return a == b


def _extract_controllers(pedal: Any, state: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Extract per-slot bypass target and param controller assignments if available."""
    if isinstance(state.get("controllers"), dict):
        return {int(k): v for k, v in state["controllers"].items()}
    device = getattr(pedal, "device", None)
    active_preset = getattr(device, "active_preset", None)
    if not callable(active_preset):
        return {}
    try:
        from podgoai.preset.editor import PresetEditor

        preset = active_preset()
        editor = PresetEditor(copy.deepcopy(preset))
        controllers: dict[int, dict[str, Any]] = {}
        for block in state.get("chain") or []:
            slot = int(block["slot"])
            if block.get("empty"):
                continue
            param_names = list((block.get("params") or {}).keys())
            param_ctrls = {}
            for idx, pname in enumerate(param_names):
                assign = editor.controller_assignment(slot, idx)
                if assign:
                    param_ctrls[pname] = assign
            controllers[slot] = {
                "bypass_target": editor.bypass_target(slot),
                "params": param_ctrls,
            }
        return controllers
    except Exception:
        return {}


def read_comparison_state(
    pedal: Any, snapshot_a: int, snapshot_b: int
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Read snapshot A and B states with minimal snapshot switches."""
    status = pedal.status()
    current = int(status.get("snapshot", snapshot_a))
    switches = 0

    def _read_one(target_snap: int) -> dict[str, Any]:
        nonlocal current, switches
        if current != target_snap:
            pedal.set_snapshot(target_snap)
            switches += 1
            current = target_snap
            st = pedal.status()
        else:
            st = status
        st = copy.deepcopy(st)
        ctrls = _extract_controllers(pedal, st)
        if ctrls:
            st["controllers"] = ctrls
        return st

    if current == snapshot_b:
        state_b = _read_one(snapshot_b)
        state_a = _read_one(snapshot_a)
    else:
        state_a = _read_one(snapshot_a)
        state_b = _read_one(snapshot_b)
    return state_a, state_b, switches


def _block_by_slot(state: dict[str, Any], slot: int) -> dict[str, Any] | None:
    for block in state.get("chain") or []:
        if int(block.get("slot", -1)) == slot:
            return block
    return None


def _model_matches(block: dict[str, Any] | None, target_model: str) -> bool:
    if not block or block.get("empty"):
        return False
    target_lower = target_model.strip().lower()
    for field in ("model", "display_name", "podgo_name"):
        val = block.get(field)
        if val and str(val).strip().lower() == target_lower:
            return True
    return False


def _desired_bypass_for_snapshot(spec: dict[str, Any], is_b: bool) -> dict[int, bool]:
    desired: dict[int, bool] = {}
    for slot in spec["bypass_slots"]:
        desired[slot] = False
    for slot in spec["enable_slots"]:
        desired[slot] = True
    for kb in spec["keep_blocks"]:
        if "enabled" in kb:
            desired[kb["slot"]] = bool(kb["enabled"])
    ab = spec["ab_diff"]
    if ab["slot"] is not None:
        desired[ab["slot"]] = ab["b_enabled"] if is_b else ab["a_enabled"]
    return desired


def _desired_params_for_snapshot(spec: dict[str, Any], is_b: bool) -> dict[int, dict[str, Any]]:
    desired: dict[int, dict[str, Any]] = {}
    for kb in spec["keep_blocks"]:
        if kb.get("params"):
            desired.setdefault(kb["slot"], {}).update(kb["params"])
    ab = spec["ab_diff"]
    if ab["slot"] is not None:
        params = ab["b_params"] if is_b else ab["a_params"]
        if params:
            desired.setdefault(ab["slot"], {}).update(params)
    return desired


def compute_comparison_diff(
    state_a: dict[str, Any], state_b: dict[str, Any], spec: dict[str, Any]
) -> dict[str, Any]:
    """Compute minimal changes required to reach target state from current A/B state."""
    changes: list[dict[str, Any]] = []

    current_input = ((state_a.get("input") or {}).get("@input") or {}).get("source")
    input_change = None
    if spec["input_source"] and current_input != spec["input_source"]:
        input_change = {"from": current_input, "to": spec["input_source"]}
        changes.append({"kind": "input_source", **input_change})

    model_changes: list[dict[str, Any]] = []
    expected_models: dict[int, str] = {}
    for kb in spec["keep_blocks"]:
        if kb.get("model"):
            expected_models[kb["slot"]] = kb["model"]
    if spec["ab_diff"]["slot"] is not None and spec["ab_diff"].get("model"):
        expected_models[spec["ab_diff"]["slot"]] = spec["ab_diff"]["model"]

    for slot, target_model in sorted(expected_models.items()):
        blk = _block_by_slot(state_a, slot)
        if not _model_matches(blk, target_model):
            cur_name = None if not blk else (blk.get("model") or blk.get("display_name"))
            item = {"slot": slot, "from": cur_name, "to": target_model}
            model_changes.append(item)
            changes.append({"kind": "model", **item})

    bypass_plan: dict[str, dict[str, list[int]]] = {}
    param_plan: dict[str, list[dict[str, Any]]] = {}

    for label, state, is_b in (("a", state_a, False), ("b", state_b, True)):
        desired_bypass = _desired_bypass_for_snapshot(spec, is_b)
        enable_list: list[int] = []
        disable_list: list[int] = []
        for slot, target_enabled in sorted(desired_bypass.items()):
            blk = _block_by_slot(state, slot)
            if blk is None or blk.get("empty"):
                continue
            if bool(blk.get("enabled")) != target_enabled:
                (enable_list if target_enabled else disable_list).append(slot)
                changes.append(
                    {"kind": "bypass", "snapshot": label, "slot": slot, "from": bool(blk.get("enabled")), "to": target_enabled}
                )
        bypass_plan[label] = {"enable": enable_list, "disable": disable_list}

        desired_params = _desired_params_for_snapshot(spec, is_b)
        p_changes: list[dict[str, Any]] = []
        for slot, pmap in sorted(desired_params.items()):
            blk = _block_by_slot(state, slot)
            cur_params = (blk or {}).get("params") or {}
            for pname, target_val in sorted(pmap.items()):
                cur_val = cur_params.get(pname)
                if cur_val is None or not _same_param(cur_val, target_val):
                    item = {"slot": slot, "param": pname, "from": cur_val, "to": target_val}
                    p_changes.append(item)
                    changes.append({"kind": "param", "snapshot": label, **item})
        param_plan[label] = p_changes

    return {
        "needs_changes": bool(changes),
        "changes": changes,
        "input_source_change": input_change,
        "model_changes": model_changes,
        "bypass_plan": bypass_plan,
        "param_plan": param_plan,
    }


def _compare_ab_states(
    state_a: dict[str, Any], state_b: dict[str, Any], ab_diff: dict[str, Any]
) -> list[dict[str, Any]]:
    """Verify only allowed differences exist between snapshot A and snapshot B."""
    unexpected: list[dict[str, Any]] = []
    ab_slot = ab_diff.get("slot")
    allowed_fields = set(ab_diff.get("allowed_diff_fields") or ["enabled", "params"])

    if _canonical(state_a.get("input")) != _canonical(state_b.get("input")):
        unexpected.append({"scope": "input", "a": state_a.get("input"), "b": state_b.get("input")})
    if _canonical(state_a.get("output")) != _canonical(state_b.get("output")):
        unexpected.append({"scope": "output", "a": state_a.get("output"), "b": state_b.get("output")})

    ctrls_a = state_a.get("controllers") or {}
    ctrls_b = state_b.get("controllers") or {}
    if ctrls_a or ctrls_b:
        for slot in sorted(set(ctrls_a) | set(ctrls_b)):
            if slot == ab_slot and "controllers" in allowed_fields:
                continue
            if _canonical(ctrls_a.get(slot)) != _canonical(ctrls_b.get(slot)):
                unexpected.append(
                    {"scope": "controllers", "slot": slot, "a": ctrls_a.get(slot), "b": ctrls_b.get(slot)}
                )

    chain_a = {int(b["slot"]): b for b in (state_a.get("chain") or [])}
    chain_b = {int(b["slot"]): b for b in (state_b.get("chain") or [])}
    for slot in sorted(set(chain_a) | set(chain_b)):
        ba = chain_a.get(slot) or {}
        bb = chain_b.get(slot) or {}
        if bool(ba.get("empty")) != bool(bb.get("empty")):
            unexpected.append({"scope": "block_empty", "slot": slot, "a": ba.get("empty"), "b": bb.get("empty")})
            continue
        if ba.get("model_id") != bb.get("model_id") or ba.get("model") != bb.get("model"):
            unexpected.append({"scope": "model", "slot": slot, "a": ba.get("model"), "b": bb.get("model")})
        if bool(ba.get("enabled")) != bool(bb.get("enabled")):
            if not (slot == ab_slot and "enabled" in allowed_fields):
                unexpected.append({"scope": "enabled", "slot": slot, "a": ba.get("enabled"), "b": bb.get("enabled")})
        pa = ba.get("params") or {}
        pb = bb.get("params") or {}
        for pname in sorted(set(pa) | set(pb)):
            if not _same_param(pa.get(pname), pb.get(pname)):
                if not (slot == ab_slot and "params" in allowed_fields):
                    unexpected.append({"scope": "param", "slot": slot, "param": pname, "a": pa.get(pname), "b": pb.get(pname)})
    return unexpected


def verify_comparison_state(
    state_a: dict[str, Any], state_b: dict[str, Any], spec: dict[str, Any]
) -> dict[str, Any]:
    """Verify models, params, bypass state, controllers, I/O paths, and A/B allowed diffs."""
    issues: list[dict[str, Any]] = []

    if spec["work_slot"] and spec["work_slot"].get("name"):
        actual_name = str(state_b.get("name") or state_a.get("name") or "")
        if actual_name != 'New Preset' and actual_name != str(spec["work_slot"]["name"]):
            issues.append(
                {"scope": "work_slot_name", "expected": spec["work_slot"]["name"], "actual": actual_name}
            )

    if spec["input_source"]:
        actual_in = ((state_a.get("input") or {}).get("@input") or {}).get("source")
        if actual_in != spec["input_source"]:
            issues.append({"scope": "input_source", "expected": spec["input_source"], "actual": actual_in})

    for kb in spec["keep_blocks"]:
        slot = kb["slot"]
        blk_a = _block_by_slot(state_a, slot)
        blk_b = _block_by_slot(state_b, slot)
        if blk_a is None or blk_a.get("empty"):
            issues.append({"scope": "keep_block_missing", "slot": slot})
            continue
        if kb.get("model") and not _model_matches(blk_a, kb["model"]):
            issues.append({"scope": "keep_block_model", "slot": slot, "expected": kb["model"], "actual": blk_a.get("model")})
        if "enabled" in kb:
            if bool(blk_a.get("enabled")) != bool(kb["enabled"]) or bool((blk_b or {}).get("enabled")) != bool(kb["enabled"]):
                issues.append({"scope": "keep_block_enabled", "slot": slot, "expected": kb["enabled"]})
        for pname, expected_val in (kb.get("params") or {}).items():
            actual_val = (blk_a.get("params") or {}).get(pname)
            if actual_val is None or not _same_param(actual_val, expected_val):
                issues.append({"scope": "keep_block_param", "slot": slot, "param": pname, "expected": expected_val, "actual": actual_val})

    for label, state, is_b in (("a", state_a, False), ("b", state_b, True)):
        for slot, expected_enabled in sorted(_desired_bypass_for_snapshot(spec, is_b).items()):
            blk = _block_by_slot(state, slot)
            if blk is None or blk.get("empty"):
                issues.append({"scope": "missing_slot", "snapshot": label, "slot": slot})
            elif bool(blk.get("enabled")) != expected_enabled:
                issues.append(
                    {"scope": "enabled", "snapshot": label, "slot": slot, "expected": expected_enabled, "actual": bool(blk.get("enabled"))}
                )
        for slot, pmap in sorted(_desired_params_for_snapshot(spec, is_b).items()):
            blk = _block_by_slot(state, slot)
            cur_params = (blk or {}).get("params") or {}
            for pname, expected_val in sorted(pmap.items()):
                actual_val = cur_params.get(pname)
                if actual_val is None or not _same_param(actual_val, expected_val):
                    issues.append(
                        {"scope": "param", "snapshot": label, "slot": slot, "param": pname, "expected": expected_val, "actual": actual_val}
                    )

    ab = spec["ab_diff"]
    if ab["slot"] is not None and ab.get("model"):
        blk_b = _block_by_slot(state_b, ab["slot"])
        if not _model_matches(blk_b, ab["model"]):
            issues.append(
                {"scope": "ab_model", "slot": ab["slot"], "expected": ab["model"], "actual": None if not blk_b else blk_b.get("model")}
            )

    unexpected_ab_diffs = _compare_ab_states(state_a, state_b, ab)
    verified = not issues and not unexpected_ab_diffs
    return {
        "verified": verified,
        "issues": issues,
        "unexpected_ab_diffs": unexpected_ab_diffs,
        "controllers_checked": bool(state_a.get("controllers") or state_b.get("controllers")),
        "io_checked": bool(state_a.get("input") and state_a.get("output")),
    }


def _apply_bypass_batch(pedal: Any, slots: list[int], enabled: bool) -> int:
    if not slots:
        return 0
    if hasattr(pedal, "set_bypass_many"):
        res = pedal.set_bypass_many(slots, enabled)
        if not res.get("ok"):
            raise RuntimeError(f"batch bypass failed: {res}")
        return int(res.get("usb_writes", len(slots)))
    for slot in slots:
        pedal.set_bypass(slot, enabled)
    return len(slots)


def prepare_comparison(
    pedal: Any,
    raw_spec: dict[str, Any],
    *,
    apply: bool = True,
    verify: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Prepare, apply minimal diff, and verify a comparison specification in one call."""
    spec = parse_comparison_spec(raw_spec)
    # Eligibility is name-based. Default-named slots are explicitly disposable;
    # another WIP or a source preset must be rejected before any setting write.
    active=pedal.status()
    expected=(spec.get('work_slot') or {}).get('name')
    name=str(active.get('name') or '')
    if name!='New Preset' and not (expected and name==expected and name.startswith('WIP ')):
        raise ValueError('active preset name is neither New Preset nor this comparison WIP')
    setup_changes=[]
    backup_performed=False
    snapshots=active.get('snapshots') or []
    validity={row['index']:row.get('valid') for row in snapshots if isinstance(row,dict) and 'index' in row}
    missing=[idx for idx in (spec['snapshot_a'],spec['snapshot_b']) if validity and not validity.get(idx,False)]
    if missing:
        if dry_run or not apply:
            return {'ok':True,'ready':False,'verified':False,'applied':False,'usb_writes':0,
                    'snapshot_switches':0,'spec_digest':spec['spec_digest'],'missing_snapshots':missing,
                    'diff_plan':{'needs_changes':True,'create_snapshots':missing}}
        valid=[idx for idx,val in validity.items() if val]
        if not valid: raise ValueError('no valid snapshot to use as comparison template')
        if not all(callable(getattr(pedal,name,None)) for name in ('copy_snapshot','paste_snapshot')):
            raise ValueError('snapshot preparation capability is unavailable')
        backup=getattr(pedal,'backup_preset',None)
        if callable(backup):
            backup();backup_performed=True
        for idx in missing:
            seed=spec['snapshot_a'] if validity.get(spec['snapshot_a']) else valid[0]
            pedal.copy_snapshot(seed);pedal.paste_snapshot(idx)
            validity[idx]=True
            setup_changes.append({'kind':'create_snapshot','index':idx,'from':seed})
    ab=spec['ab_diff']
    if apply and not dry_run and ab['slot'] is not None and ab['a_enabled']!=ab['b_enabled']:
        mode=getattr(pedal,'set_snapshot_bypass_mode',None)
        device=getattr(pedal,'device',None)
        if callable(mode) and callable(getattr(device,'active_preset',None)):
            from podgoai.preset.editor import PresetEditor
            if not PresetEditor(device.active_preset()).snapshot_bypass_follows(ab['slot']):
                mode(ab['slot'],True)
                setup_changes.append({'kind':'snapshot_bypass','slot':ab['slot'],'follows':True})
    state_a, state_b, switches = read_comparison_state(pedal, spec["snapshot_a"], spec["snapshot_b"])
    diff = compute_comparison_diff(state_a, state_b, spec)

    if not diff["needs_changes"]:
        verification = verify_comparison_state(state_a, state_b, spec) if verify else {"verified": False, "issues": [{"scope":"verification_skipped"}], "unexpected_ab_diffs": []}
        ready = bool(verification["verified"])
        return {
            "ok": ready,
            "ready": ready,
            "already_ready": not bool(setup_changes),
            "applied": bool(setup_changes),
            "verified": bool(verification["verified"]),
            "usb_writes": len(setup_changes),
            "snapshot_switches": switches,
            "diff_plan": diff,
            "changes_applied": setup_changes,
            "verification": verification,
            "unexpected_ab_diffs": verification["unexpected_ab_diffs"],
            "spec_digest": spec["spec_digest"],
            "external_context": spec["external_context"],
        }

    if dry_run or not apply:
        return {
            "ok": True,
            "ready": False,
            "already_ready": False,
            "applied": False,
            "verified": False,
            "usb_writes": 0,
            "snapshot_switches": switches,
            "diff_plan": diff,
            "changes_applied": [],
            "verification": None,
            "unexpected_ab_diffs": [],
            "spec_digest": spec["spec_digest"],
            "external_context": spec["external_context"],
        }

    if diff['model_changes'] and not backup_performed:
        backup=getattr(pedal,'backup_preset',None)
        if callable(backup): backup()
    usb_writes = len(setup_changes)
    applied_changes: list[dict[str, Any]] = list(setup_changes)
    current_snap = int(pedal.status().get("snapshot", spec["snapshot_a"]))

    def _ensure_snap(target: int) -> None:
        nonlocal current_snap, switches
        if current_snap != target:
            pedal.set_snapshot(target)
            current_snap = target
            switches += 1

    if diff["input_source_change"]:
        pedal.set_input_source(diff["input_source_change"]["to"])
        usb_writes += 1
        applied_changes.append({"kind": "input_source", **diff["input_source_change"]})

    for mc in diff["model_changes"]:
        pedal.set_model(mc["slot"], mc["to"])
        usb_writes += 1
        applied_changes.append({"kind": "model", **mc})

    for label, snap_idx in (("a", spec["snapshot_a"]), ("b", spec["snapshot_b"])):
        bplan = diff["bypass_plan"][label]
        pplan = diff["param_plan"][label]
        if not (bplan["disable"] or bplan["enable"] or pplan):
            continue
        _ensure_snap(snap_idx)
        if bplan["disable"]:
            usb_writes += _apply_bypass_batch(pedal, bplan["disable"], False)
            applied_changes.append({"kind": "bypass_many", "snapshot": label, "slots": bplan["disable"], "enabled": False})
        if bplan["enable"]:
            usb_writes += _apply_bypass_batch(pedal, bplan["enable"], True)
            applied_changes.append({"kind": "bypass_many", "snapshot": label, "slots": bplan["enable"], "enabled": True})
        if pplan:
            if hasattr(pedal, "set_params_many"):
                batch_updates = [{"slot": pc["slot"], "param": pc["param"], "value": pc["to"]} for pc in pplan]
                res = pedal.set_params_many(batch_updates)
                if not res.get("ok"):
                    raise RuntimeError(f"batch set_params_many failed: {res}")
                usb_writes += int(res.get("usb_writes", len(pplan)))
                for pc in pplan:
                    applied_changes.append({"kind": "param", "snapshot": label, **pc})
            else:
                for pc in pplan:
                    pedal.set_param(pc["slot"], pc["param"], pc["to"])
                    usb_writes += 1
                    applied_changes.append({"kind": "param", "snapshot": label, **pc})

    post_a, post_b, post_switches = read_comparison_state(pedal, spec["snapshot_a"], spec["snapshot_b"])
    switches += post_switches
    verification = verify_comparison_state(post_a, post_b, spec) if verify else {"verified": False, "issues": [{"scope":"verification_skipped"}], "unexpected_ab_diffs": []}
    ready = bool(verification["verified"])
    return {
        "ok": ready,
        "ready": ready,
        "already_ready": False,
        "applied": True,
        "verified": bool(verification["verified"]),
        "usb_writes": usb_writes,
        "snapshot_switches": switches,
        "diff_plan": diff,
        "changes_applied": applied_changes,
        "verification": verification,
        "unexpected_ab_diffs": verification["unexpected_ab_diffs"],
        "spec_digest": spec["spec_digest"],
        "external_context": spec["external_context"],
    }


def format_param_units(block: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return device-exact unit, range, and display value metadata for each block param."""
    if not block or block.get("empty"):
        return {}
    from podgoai.preset import catalog

    model_name = block.get("model")
    info = catalog.model_info(model_name) if model_name else None
    out: dict[str, dict[str, Any]] = {}
    for pname, raw_val in (block.get("params") or {}).items():
        spec = info.params.get(pname) if info else None
        ctrl = catalog.control_spec(spec.display_type) if spec else None
        display_val = raw_val
        if spec and spec.is_bool and isinstance(raw_val, (int, float)):
            display_val = bool(raw_val)
        elif ctrl and ctrl.labels and isinstance(raw_val, (int, float)):
            idx = int(round(float(raw_val)))
            if 0 <= idx < len(ctrl.labels):
                display_val = ctrl.labels[idx]
        out[pname] = {
            "raw": raw_val,
            "display": display_val,
            "min": spec.vmin if spec else None,
            "max": spec.vmax if spec else None,
            "display_type": spec.display_type if spec else None,
            "control_type": ctrl.control_type if ctrl else None,
            "is_discrete": ctrl.is_discrete if ctrl else (spec.is_bool if spec else None),
        }
    return out


def chain_param_units(chain: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, Any]]]:
    """Return per-slot parameter unit/range parity metadata for a preset chain."""
    return {
        int(block["slot"]): format_param_units(block)
        for block in (chain or [])
        if not block.get("empty")
    }


def validation_spec(raw_spec: dict[str, Any], parameters=None) -> dict[str, Any]:
    """Build the real-use spec without replacing the adopted search coordinates."""
    spec = parse_comparison_spec(raw_spec)
    vc = spec.get("validation_chain")
    if not vc:
        raise ValueError('no validation_chain configured')
    merged = copy.deepcopy(raw_spec)
    if "enable_slots" in vc:
        merged["enable_slots"] = sorted(set(spec["enable_slots"]) | set(vc["enable_slots"]))
        merged["bypass_slots"] = [s for s in spec["bypass_slots"] if s not in merged["enable_slots"]]
    if "bypass_slots" in vc:
        merged["bypass_slots"] = sorted(set(merged.get("bypass_slots") or []) | set(vc["bypass_slots"]))
    if "keep_blocks" in vc:
        merged["keep_blocks"] = list(vc["keep_blocks"])
    if "ab_diff" in vc:
        merged["ab_diff"] = dict(vc["ab_diff"])
    merged.pop("validation_chain", None)
    if parameters:
        merged['ab_diff']=copy.deepcopy(merged.get('ab_diff') or {})
        merged['ab_diff'].setdefault('b_params',{}).update(parameters)
    if 'target' in vc: merged['target']=dict(vc['target'])
    return merged


def verify_validation_chain(pedal, raw_spec, *, apply=True):
    if not raw_spec.get('validation_chain'):
        return {'ok':True,'skipped':True,'reason':'no validation_chain configured'}
    return prepare_comparison(pedal,validation_spec(raw_spec),apply=apply,verify=True)


def state_fingerprint(
    preset_a: dict[str, Any], preset_b: dict[str, Any], external_token: str = ""
) -> dict[str, Any]:
    """Capture a canonical state + external context fingerprint for drift detection."""
    def _side(p: dict[str, Any]) -> dict[str, Any]:
        return {
            "snapshot": p.get("snapshot"),
            "input": _canonical(p.get("input")),
            "output": _canonical(p.get("output")),
            "chain": [
                {
                    "slot": b.get("slot"),
                    "empty": bool(b.get("empty")),
                    "model_id": b.get("model_id"),
                    "enabled": bool(b.get("enabled")),
                    "params": _canonical(b.get("params") or {}),
                }
                for b in (p.get("chain") or [])
            ],
        }

    payload = {"a": _side(preset_a), "b": _side(preset_b), "external": str(external_token or "")}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return {"digest": digest, "payload": payload}


JOB_PURPOSES = ("setting_change", "preset_output", "guitar_operation")
WIP_POLICIES = ("verified_blank", "existing_wip", "none")
ORIGINAL_EDIT_POLICIES = ("preserve", "ask_permission")
SAVE_SCOPES = ("none", "wip", "target")
STRATEGIES = ("local_search", "candidates", "sustain_search", "measure_only", "listen_only")
PRECONDITIONS = ("target_block_off_a_on_b", "amp_cab_off", "single_enabled_fx_loop",
                 "rest_matches_ab", "fixed_gain_chain")
RANKINGS = ("strategy_passed", "sustain_gap", "decay_improvement", "none")
_JOB_KEYS = {"target", "purpose", "allowed_changes", "inputs", "scope", "profile"}


def content_sha256(take_id: str) -> str:
    """Hash of the replay DI samples, the identity stored with each input."""
    import numpy as np
    from podgoai.record.ab_capture import load_di
    _, di, _ = load_di(take_id)
    return hashlib.sha256(np.asarray(di, dtype=np.float32).reshape(-1).tobytes()).hexdigest()


def _job_target(raw: Any) -> dict[str, Any]:
    from podgoai.tone.common import parse_slot
    raw = dict(raw or {})
    unknown = set(raw) - {"device", "setlist", "preset", "snapshot", "target_fingerprint"}
    if unknown:
        raise ValueError("unsupported target fields: " + str(sorted(unknown)))
    setlist = raw.get("setlist", 1)
    if type(setlist) is not int or setlist < 0:
        raise ValueError("target.setlist must be a nonnegative integer")
    preset = raw.get("preset")
    preset = parse_slot(preset) if preset is not None else None
    snapshot = raw.get("snapshot")
    if snapshot is not None and (type(snapshot) is not int or not 0 <= snapshot <= 3):
        raise ValueError("target.snapshot must be 0..3")
    # The fingerprint is read from the device during preparation, never trusted from intake.
    return {"device": raw.get("device"), "setlist": setlist, "preset": preset,
            "snapshot": snapshot, "target_fingerprint": None}


def _job_change(raw: Any, catalog: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("each allowed_changes entry must be an object")
    unknown = set(raw) - {"slot", "expected_model", "param", "range", "unit", "kind"}
    if unknown:
        raise ValueError("unsupported allowed_changes fields: " + str(sorted(unknown)))
    slot = raw.get("slot")
    if slot is not None and (type(slot) is not int or not 0 <= slot <= 9):
        raise ValueError("allowed_changes slot must be a chain position 0..9")
    kind = raw.get("kind", "param")
    if kind not in ("param", "bypass"):
        raise ValueError("allowed_changes kind must be param or bypass")
    model = raw.get("expected_model")
    if model is not None and not isinstance(model, str):
        raise ValueError("expected_model must be a model name")
    entry = {"kind": kind, "slot": slot, "expected_model": model}
    if kind == "bypass":
        return entry
    param = raw.get("param")
    if not isinstance(param, str) or not param:
        raise ValueError("allowed_changes param is required")
    entry["param"] = param
    spec = None
    if model is not None:
        info = catalog.model_info(model)
        if info is None:
            raise ValueError("unknown model in allowed_changes: " + model)
        spec = info.params.get(param)
        if spec is None:
            raise ValueError(f"parameter {param} does not exist on {model}")
    bounds = raw.get("range")
    if bounds is not None:
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           and math.isfinite(v) for v in bounds) or bounds[0] > bounds[1]):
            raise ValueError(f"range for {param} must be [low, high]")
        bounds = [float(bounds[0]), float(bounds[1])]
    if spec is not None and isinstance(spec.vmin, (int, float)) and isinstance(spec.vmax, (int, float)) \
            and not isinstance(spec.vmin, bool):
        if bounds is None:
            bounds = [float(spec.vmin), float(spec.vmax)]
        elif bounds[0] < spec.vmin - PARAM_TOLERANCE or bounds[1] > spec.vmax + PARAM_TOLERANCE:
            raise ValueError(f"range for {param} exceeds {model} limits {spec.vmin}..{spec.vmax}")
    entry["range"] = bounds
    entry["unit"] = raw.get("unit") or (spec.display_type if spec else None)
    return entry


def _job_inputs(raw: Any, purpose: str, takes: Any, required: bool = True) -> list[dict[str, Any]]:
    if not required and not raw:
        return []
    if not isinstance(raw, list) or not raw:
        raise ValueError("inputs must list at least one DI")
    resolved = []
    for item in raw:
        item = {"take_id": item} if isinstance(item, str) else dict(item or {})
        unknown = set(item) - {"take_id", "ref", "content_sha256", "window", "snapshot",
                               "external_context", "side"}
        if unknown:
            raise ValueError("unsupported input fields: " + str(sorted(unknown)))
        take_id = item.get("take_id")
        if item.get("ref") is not None:
            from podgoai.record.takes import resolve_di_refs
            ref_id = resolve_di_refs([item["ref"]])[0]
            if take_id is not None and take_id != ref_id:
                raise ValueError("input ref and take_id disagree")
            take_id = ref_id
        if not isinstance(take_id, str) or not take_id.strip():
            raise ValueError("each input needs a take_id or a {preset, di} ref")
        sha = takes(take_id) if takes else item.get("content_sha256")
        if item.get("content_sha256") and sha and item["content_sha256"] != sha:
            raise ValueError(f"DI contents changed for {take_id}")
        window = item.get("window")
        if window is not None and (not isinstance(window, (list, tuple)) or len(window) != 2
                                   or not all(isinstance(v, (int, float)) for v in window)
                                   or not 0 <= window[0] < window[1]):
            raise ValueError("input window must be [start_s, end_s]")
        side = item.get("side")
        if side not in (None, "a", "b"):
            raise ValueError("input side must be a or b")
        if purpose == "setting_change" and side is not None:
            raise ValueError("setting_change replays the same DI on both sides; remove side")
        snapshot = item.get("snapshot")
        if snapshot is not None and (type(snapshot) is not int or not 0 <= snapshot <= 3):
            raise ValueError("input snapshot must be 0..3")
        resolved.append({"take_id": take_id, "content_sha256": sha,
                         "window": [float(window[0]), float(window[1])] if window else None,
                         "snapshot": snapshot, "side": side,
                         "external_context": normalize_external_context(item.get("external_context"))})
    if len({(x["take_id"], x["side"]) for x in resolved}) != len(resolved):
        raise ValueError("duplicate DI input")
    if purpose == "guitar_operation" and resolved and {x["side"] for x in resolved} != {"a", "b"}:
        raise ValueError("guitar_operation compares a side-a DI with a side-b DI")
    return resolved


def _job_scope(raw: Any) -> dict[str, Any]:
    raw = dict(raw or {})
    unknown = set(raw) - {"budget", "wip_policy", "original_edit_policy", "save_scope",
                          "wip_use", "save_original"}
    if unknown:
        raise ValueError("unsupported scope fields: " + str(sorted(unknown)))
    budget = dict(raw.get("budget") or {})
    for name, value in budget.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("budget must be a nonnegative integer: " + name)
    scope = {"budget": budget,
             "wip_policy": raw.get("wip_policy", "verified_blank"),
             "original_edit_policy": raw.get("original_edit_policy", "ask_permission"),
             "save_scope": raw.get("save_scope", "none"),
             # WIP use and saving the original are separate permissions.
             "wip_use": bool(raw.get("wip_use", False)),
             "save_original": bool(raw.get("save_original", False))}
    for name, allowed in (("wip_policy", WIP_POLICIES), ("original_edit_policy", ORIGINAL_EDIT_POLICIES),
                          ("save_scope", SAVE_SCOPES)):
        if scope[name] not in allowed:
            raise ValueError(f"{name} must be one of {', '.join(allowed)}")
    if scope["save_scope"] == "target" and not scope["save_original"]:
        raise ValueError("save_scope target requires the separate save_original permission")
    return scope


def _job_profile(raw: Any, changes: list[dict[str, Any]]) -> dict[str, Any]:
    raw = dict(raw or {})
    unknown = set(raw) - {"strategy", "preconditions", "ranking", "fixed", "require_sustain_transfer",
                          "short_clips"}
    if unknown:
        raise ValueError("unsupported profile fields: " + str(sorted(unknown)))
    profile = {"strategy": raw.get("strategy", "measure_only"),
               "preconditions": list(raw.get("preconditions") or []),
               "ranking": raw.get("ranking", "none"),
               "fixed": dict(raw.get("fixed") or {}),
               "require_sustain_transfer": bool(raw.get("require_sustain_transfer", False)),
               "short_clips": bool(raw.get("short_clips", False))}
    if profile["strategy"] not in STRATEGIES:
        raise ValueError("profile.strategy must be one of " + ", ".join(STRATEGIES))
    if profile["ranking"] not in RANKINGS:
        raise ValueError("profile.ranking must be one of " + ", ".join(RANKINGS))
    bad = [p for p in profile["preconditions"] if p not in PRECONDITIONS]
    if bad:
        raise ValueError("unknown profile preconditions: " + ", ".join(bad))
    params = {c.get("param") for c in changes if c["kind"] == "param"}
    if set(profile["fixed"]) & params:
        raise ValueError("a parameter cannot be both fixed and allowed to change")
    return profile


def normalize_job_definition(raw: dict[str, Any], catalog: Any = None, takes: Any = None,
                             require_inputs: bool = True) -> dict[str, Any]:
    """Validate the slot/model-independent job block shared by every job kind.

    ``catalog`` defaults to ``podgoai.preset.catalog``; ``takes`` maps a take id
    to its content SHA-256 (None keeps the supplied hash, for tests and legacy jobs).
    """
    if not isinstance(raw, dict):
        raise ValueError("job definition must be an object")
    unknown = set(raw) - _JOB_KEYS
    if unknown:
        raise ValueError("unsupported job fields: " + str(sorted(unknown)))
    if catalog is None:
        from podgoai.preset import catalog
    purpose = raw.get("purpose")
    if purpose not in JOB_PURPOSES:
        raise ValueError("purpose must be one of " + ", ".join(JOB_PURPOSES))
    changes = [_job_change(c, catalog) for c in raw.get("allowed_changes") or []]
    keys = [(c["slot"], c["kind"], c.get("param")) for c in changes]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate allowed change")
    models = {}
    for c in changes:
        if c["slot"] is not None and c["expected_model"] is not None:
            if models.setdefault(c["slot"], c["expected_model"]) != c["expected_model"]:
                raise ValueError(f"slot {c['slot']} names two expected models")
    job = {"target": _job_target(raw.get("target")), "purpose": purpose, "allowed_changes": changes,
           "inputs": _job_inputs(raw.get("inputs"), purpose, takes, require_inputs),
           "scope": _job_scope(raw.get("scope")),
           "profile": _job_profile(raw.get("profile"), changes)}
    job["same_di_required"] = purpose == "setting_change"
    return job


def legacy_job(definition: dict[str, Any]) -> dict[str, Any]:
    """Map a TC1/TC2/TC3, measure_output, tone_profile or live_tune definition to the job block."""
    d = definition
    kind = d.get("kind")
    inputs = [{"take_id": t} for t in d.get("takes") or []]
    if kind == "measure_output":
        return {"purpose": "preset_output", "inputs": inputs,
                "target": {"preset": d.get("source_slot"), "snapshot": d.get("snapshot")},
                "allowed_changes": [], "profile": {"strategy": "measure_only"},
                "scope": {"wip_policy": "verified_blank" if d.get("isolate", True) else "none",
                          "original_edit_policy": "ask_permission", "save_scope": "none",
                          "wip_use": bool(d.get("isolate", True))}}
    if kind == "tone_profile":
        return {"purpose": "preset_output", "inputs": inputs, "target": {"setlist": 0},
                "allowed_changes": [], "profile": {"strategy": "measure_only"},
                "scope": {"wip_policy": "none", "original_edit_policy": "preserve", "save_scope": "none",
                          "wip_use": False}}
    if kind == "live_tune":
        return {"purpose": "setting_change", "inputs": inputs or [{"take_id": "live"}],
                "allowed_changes": [{"slot": d.get("slot"), "param": d.get("parameter", "Level")}],
                "profile": {"strategy": "local_search"},
                "scope": {"wip_policy": "none", "original_edit_policy": "preserve", "save_scope": "none"}}
    finalization = d.get("finalization") or {}
    save_scope = "target" if finalization else "wip" if d.get("save_wip") else "none"
    scope = {"budget": {k: v for k, v in (d.get("budgets") or {}).items() if k.startswith("max_")},
             "wip_policy": "existing_wip", "original_edit_policy": "ask_permission",
             "save_scope": save_scope, "wip_use": bool(d.get("save_wip")),
             "save_original": bool(finalization)}
    target = {"preset": finalization.get("target_slot"), "snapshot": d.get("snapshot_b", 1)}
    if d.get("tc") == "tc1":
        model = d.get("expected_model", "HD2_DistScream808Mono")
        changes = [{"slot": None, "expected_model": model, "param": p} for p in ("Tone", "Level")]
        profile = {"strategy": "local_search", "ranking": "strategy_passed",
                   "preconditions": ["fixed_gain_chain"], "fixed": (
                       {"Gain": d["fixed_gain"]} if d.get("fixed_gain") is not None else {}),
                   "short_clips": bool(d.get("use_short_clips", True))}
    else:
        model = d.get("expected_model")
        changes = [{"slot": d.get("slot"), "expected_model": model, "param": p}
                   for p in (d.get("candidates") or [{}])[0]]
        profile = {"strategy": "sustain_search" if d.get("sustain_search") else "candidates",
                   "ranking": "sustain_gap" if d.get("tc") == "tc2" else "decay_improvement",
                   "preconditions": ["amp_cab_off", "single_enabled_fx_loop",
                                     "target_block_off_a_on_b", "rest_matches_ab"],
                   "require_sustain_transfer": d.get("tc") == "tc2",
                   "short_clips": d.get("tc") == "tc3" and bool(d.get("use_short_clips", False))}
    return {"purpose": "setting_change", "inputs": inputs, "target": target,
            "allowed_changes": changes, "profile": profile, "scope": scope}


def attach_job(definition: dict[str, Any], takes: Any = None) -> dict[str, Any]:
    """Return the definition with its normalized ``job`` block (new form or legacy)."""
    d = copy.deepcopy(definition)
    if isinstance(d.get("job"), dict):
        raw = {k: v for k, v in d["job"].items() if k in _JOB_KEYS}
    else:
        raw, takes = legacy_job(d), None
    d["job"] = normalize_job_definition(raw, takes=takes)
    return d


def job_of(definition: dict[str, Any]) -> dict[str, Any]:
    """The normalized job block; legacy definitions stored without one are mapped on read."""
    job = definition.get("job")
    if isinstance(job, dict) and "same_di_required" in job:
        return job
    return normalize_job_definition(legacy_job(definition), require_inputs=False)


def check_measurement_drift(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Detect whether knobs, bypass, I/O, or external context changed mid-measurement."""
    if before.get("digest") == after.get("digest"):
        return {"drift_detected": False, "details": []}
    details: list[dict[str, Any]] = []
    pa = before.get("payload") or {}
    pb = after.get("payload") or {}
    if pa.get("external") != pb.get("external"):
        details.append({"scope": "external_context", "before": pa.get("external"), "after": pb.get("external")})
    for side in ("a", "b"):
        sa = pa.get(side) or {}
        sb = pb.get(side) or {}
        if sa.get("input") != sb.get("input"):
            details.append({"scope": "input", "side": side})
        if sa.get("output") != sb.get("output"):
            details.append({"scope": "output", "side": side})
        ca = {b["slot"]: b for b in (sa.get("chain") or [])}
        cb = {b["slot"]: b for b in (sb.get("chain") or [])}
        for slot in sorted(set(ca) | set(cb)):
            if ca.get(slot) != cb.get(slot):
                details.append({"scope": "chain", "side": side, "slot": slot, "before": ca.get(slot), "after": cb.get(slot)})
    return {"drift_detected": True, "details": details}

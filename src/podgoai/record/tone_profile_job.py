"""Durable factory-preset tone profiling (P2.4) on the shared worker, store and device lock.

Each factory preset is recalled from the read-only Factory setlist. The job
then changes only its own unsaved settings in that buffer (input source to
USB 3/4, block bypass per render variant; the input gate stays as stored and
is recorded, because the pedal rejects gate writes on Factory presets), records every
variant with every replay input, and discards those edits by recalling a
neighbouring factory slot (recalling the loaded slot again keeps the edits on
the pedal); the landing slot is read back. Nothing is saved and no WIP slot is used:
save, import and structural commands are refused by this adapter. After the
last preset the original slot is recalled and its captured buffer verified
(scalar repair only, as in the single-output job). Analysis of the stored
audio into the tone-profile database runs last, offline from the caches.

Resume never reopens audio for an uncertain capture without a valid cached
render; a preset whose edits may be incomplete is recalled again.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import numpy as np

from podgoai.record import output_job as out
from podgoai.tone.common import parse_slot, slot_label

KIND = "tone_profile"
FACTORY = 0
MAX_TAKES = 4
MAX_RENDER_ATTEMPTS = 10000
USB_INPUT = "USB 3/4"
ALLOWED_COMMANDS = frozenset({"status", "recall", "read_input_source", "set_input_source", "set_bypass",
                              "set_snapshot", "set_param", "set_tempo", "list_presets"})
HARDWARE_KINDS = ("output_prepare", "profile_load", "profile_configure", "output_preflight",
                  "profile_capture", "profile_discard")
SKIPPABLE = ("profile_configure", "output_preflight", "profile_capture")
PARAM_TOLERANCE = 1e-4


def _compact(profile: dict) -> dict:
    keep = ("slot", "slot_label", "name", "snapshot", "valid_snapshots", "source", "source_body_hash",
            "expected_models", "variants", "configurations", "excluded", "amp_cab_config_id", "full_chain_config_id")
    entry = {k: profile.get(k) for k in keep}
    entry["blocks"] = [{"slot": b["slot"], "model": b["model"], "category": b["category"],
                        "parameters": b["parameters"]} for b in profile["blocks"]]
    return entry


def native_body(body: dict) -> dict:
    """The backup preset as the native buffer can hold it, so every stored value is device-verifiable."""
    from podgoai.preset.editor import PresetEditor
    editor, _warnings = PresetEditor.from_pgp({"data": body})
    converted = editor.to_pgp((body.get("meta") or {}).get("name") or "Factory")["data"]
    converted["meta"] = copy.deepcopy(body.get("meta") or {})
    return converted


def unverifiable_fields(body: dict, native: dict) -> list[dict]:
    """Backup fields the native buffer does not carry; they are not stored as measured settings."""
    from podgoai.record.factory_profiles import preset_profile
    stored = {b["slot"]: b["parameters"] for b in native["blocks"]}
    return [{"slot": b["slot"], "model": b["model"], "param": name, "backup": value}
            for b in preset_profile(body, native["slot"])["blocks"]
            for name, value in b["parameters"].items() if name not in stored.get(b["slot"], {})]


def build_plan(pgb_path: str, presets=None, include_original: bool = False) -> dict:
    """Offline: parse the backup's Factory setlist into the job's preset entries."""
    from podgoai.preset.pgb import file_sha256, read_pgb
    from podgoai.record.factory_profiles import build_configurations
    path = Path(pgb_path).expanduser()
    if not path.is_file():
        raise ValueError(f"backup not found: {path}")
    setlists = read_pgb(path)
    factory = setlists.get("Factory")
    if factory is None:
        raise ValueError("the backup has no Factory setlist")
    slots = None
    if presets not in (None, "all", []):
        if not isinstance(presets, list):
            raise ValueError("presets must be 'all' or a list of slot labels")
        slots = [parse_slot(p) for p in presets]
        if len(set(slots)) != len(slots):
            raise ValueError("duplicate preset slot")
        missing = [slot_label(s) for s in slots if s >= len(factory) or factory[s] is None]
        if missing:
            raise ValueError("empty factory slots: " + ", ".join(missing))
    native = [native_body(body) if body is not None else None for body in factory]
    built = build_configurations(native, "factory", include_original=include_original, slots=slots)
    unsupported = [p for p in built["presets"] if not p["supported"]]
    if slots is not None and unsupported:
        raise ValueError("unsupported presets: " + "; ".join(f"{p['slot_label']} {p['reason']}" for p in unsupported))
    entries = []
    for profile in built["presets"]:
        if profile["supported"]:
            entry = _compact(profile)
            entry["unverifiable_backup_fields"] = unverifiable_fields(factory[profile["slot"]], profile)
            entries.append(entry)
    if not entries:
        raise ValueError("no supported factory preset selected")
    return {"pgb_path": str(path), "pgb_sha256": file_sha256(path), "setlist": "Factory",
            "include_original": include_original, "presets": entries, "summary": built["summary"],
            "skipped_presets": [{"slot": p["slot_label"], "reason": p["reason"]} for p in unsupported]}


def unique_renders(entries: list[dict]) -> int:
    return len({v["variant_hash"] for e in entries for v in e["variants"]})


def dry_run(pgb_path: str, takes: list[str], presets=None, include_original: bool = False,
            store_path=None) -> dict:
    """Offline render plan: configurations, render count and which measurements already exist."""
    from podgoai.record.output_job import load_input
    from podgoai.record.tone_profiles import ProfileStore
    from podgoai.record.virtual_di import canonical
    from podgoai.record.reamp import TAIL_SECONDS
    plan_ = build_plan(pgb_path, presets, include_original)
    inputs = []
    for take in takes or []:
        take = canonical(take)
        dry, rate, identity = load_input(take)
        inputs.append({"take": take, "input_id": identity, "seconds": round(len(dry) / rate, 2)})
    with ProfileStore(store_path) as store:
        existing = store.existing_keys()
    rows, missing, analyses = [], 0, 0
    for entry in plan_["presets"]:
        for variant in entry["variants"]:
            relations = ("ab", "io") if variant["kind"] == "effect" else ("io",)
            analyses += len(relations) * len(inputs)
            have = {r: [i["take"] for i in inputs if (variant["config_id"], i["input_id"], r) in existing]
                    for r in relations}
            missing += sum(len(inputs) - len(v) for v in have.values())
            rows.append({"slot": entry["slot_label"], "variant": variant["id"], "config_id": variant["config_id"],
                         "relations": list(relations), "measured_inputs": have})
    renders = sum(len(e["variants"]) for e in plan_["presets"]) * len(inputs)
    unique = unique_renders(plan_["presets"]) * len(inputs)
    playback = sum(i["seconds"] + TAIL_SECONDS for i in inputs) * unique_renders(plan_["presets"])
    return {"pgb_sha256": plan_["pgb_sha256"], "summary": plan_["summary"], "skipped_presets": plan_["skipped_presets"],
            "inputs": inputs, "renders": renders, "unique_renders": unique, "analyses": analyses,
            "missing_measurements": missing,
            "playback_seconds_lower_bound": round(playback, 1), "variants": rows,
            "hardware": "not accessed; the measurement job needs explicit authorization"}


def validate(raw: dict) -> dict:
    d = copy.deepcopy(raw)
    allowed = {"kind", "takes", "external_token", "external_context", "pgb_path", "presets", "include_original",
               "preflight", "max_render_attempts", "device", "device_choice"}
    if set(d) - allowed:
        raise ValueError("unsupported tone profile fields: " + str(sorted(set(d) - allowed)))
    takes = d.get("takes")
    if (not isinstance(takes, list) or not 1 <= len(takes) <= MAX_TAKES
            or any(not isinstance(t, str) or not t.strip() for t in takes)):
        raise ValueError(f"takes must contain 1..{MAX_TAKES} replay input ids")
    from podgoai.record.virtual_di import canonical
    d["takes"] = [canonical(t) for t in takes]
    if len(set(d["takes"])) != len(d["takes"]):
        raise ValueError("takes must be distinct")
    from podgoai.record.measurement_cache import context_token
    d["external_token"] = context_token(d.get("external_token", ""), d.pop("external_context", None))
    if not isinstance(d["external_token"], str) or not d["external_token"].strip():
        raise ValueError("nonempty external chain context is required")
    if not isinstance(d.get("pgb_path"), str) or not d["pgb_path"].strip():
        raise ValueError("pgb_path names the factory backup that defines the configurations")
    d["include_original"] = d.get("include_original", False)
    d.setdefault("preflight", True)
    if type(d["include_original"]) is not bool or type(d["preflight"]) is not bool:
        raise ValueError("include_original and preflight must be boolean")
    d["profile"] = build_plan(d.pop("pgb_path"), d.pop("presets", None), d["include_original"])
    renders = unique_renders(d["profile"]["presets"]) * len(d["takes"])
    d.setdefault("max_render_attempts", min(MAX_RENDER_ATTEMPTS, 2 * renders + 4))
    if type(d["max_render_attempts"]) is not int or not 1 <= d["max_render_attempts"] <= MAX_RENDER_ATTEMPTS:
        raise ValueError(f"max_render_attempts must be 1..{MAX_RENDER_ATTEMPTS}")
    from podgoai.record.device_binding import inventory, resolve, select
    d["device"] = (resolve(d["device"], inventory()) if d.get("device")
                   else select(inventory(), d.pop("device_choice", None)))
    d.pop("device_choice", None)
    d.update(kind=KIND, enabled={}, isolate=False, chain_mode="current")
    from podgoai.record.comparison_spec import attach_job
    return attach_job(d)


def plan(d: dict) -> list[dict]:
    tasks = [dict(id="prepare", phase="prepared", kind="output_prepare")]
    preflight = d["preflight"]
    for entry in d["profile"]["presets"]:
        label = entry["slot_label"]
        tasks.append(dict(id=f"load-{label}", phase="prepared", kind="profile_load", payload={"slot": entry["slot"]}))
        for variant in entry["variants"]:
            payload = {"slot": entry["slot"], "variant": variant["id"]}
            tasks.append(dict(id=f"configure-{label}-{variant['id']}", phase="prepared", kind="profile_configure",
                              payload=payload))
            if preflight:
                tasks.append(dict(id="preflight", phase="prepared", kind="output_preflight", payload=payload))
                preflight = False
            for i, take in enumerate(d["takes"]):
                tasks.append(dict(id=f"capture-{label}-{variant['id']}-{i}", phase="measuring",
                                  kind="profile_capture", payload={**payload, "take": take}))
        tasks.append(dict(id=f"discard-{label}", phase="recovering", kind="profile_discard",
                          payload={"slot": entry["slot"]}))
    tasks += [dict(id="restore", phase="recovering", kind="profile_restore"),
              dict(id="analyze", phase="validating", kind="profile_analyze")]
    return tasks


def _number(value):
    if isinstance(value, bool):
        return float(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _same(a, b) -> bool:
    x, y = _number(a), _number(b)
    if x is None or y is None:
        return a == b
    return abs(x - y) <= PARAM_TOLERANCE * max(1.0, abs(x))


def device_profile(preset, slot: int, name: str) -> dict:
    """The live buffer through the same extraction as the backup (snapshot values applied)."""
    from podgoai.preset.editor import PresetEditor
    from podgoai.record.factory_profiles import preset_profile
    return preset_profile(PresetEditor(copy.deepcopy(preset)).to_pgp(name or "Factory")["data"], slot)


def parameter_drift(entry: dict, device: dict) -> list[dict]:
    """Every difference between the backup entry and the device profile; any entry means the
    backup does not describe what would be rendered, so the preset must not be measured."""
    found = []
    if device.get("snapshot") != entry.get("snapshot"):
        found.append({"reason": "snapshot_differs", "backup": entry.get("snapshot"), "device": device.get("snapshot")})
    blocks = {b["slot"]: b for b in device.get("blocks") or []}
    for block in entry["blocks"]:
        other = blocks.get(block["slot"])
        if other is None or other["model"] != block["model"]:
            found.append({"reason": "model_differs", "slot": block["slot"], "backup": block["model"],
                          "device": other and other["model"]})
            continue
        for name in sorted(set(block["parameters"]) | set(other["parameters"])):
            if name not in other["parameters"] or name not in block["parameters"]:
                found.append({"reason": "parameter_set_differs", "slot": block["slot"], "param": name})
            elif not _same(block["parameters"][name], other["parameters"][name]):
                found.append({"reason": "value_differs", "slot": block["slot"], "param": name,
                              "backup": block["parameters"][name], "device": other["parameters"][name]})
    for slot in set(blocks) - {b["slot"] for b in entry["blocks"]}:
        found.append({"reason": "model_differs", "slot": slot, "backup": None, "device": blocks[slot]["model"]})

    def output(profile):
        chain = next((c for c in profile.get("configurations") or [] if c["profile_type"] == "full_chain"), {})
        return (chain.get("parameters") or {}).get("output") or {}
    backup_out, device_out = output(entry), output(device)
    for name in sorted(set(backup_out) | set(device_out)):
        if name not in backup_out or name not in device_out or not _same(backup_out[name], device_out[name]):
            found.append({"reason": "output_differs", "param": name, "backup": backup_out.get(name),
                          "device": device_out.get(name)})
    return found


def _changes(before: dict, after: dict) -> set:
    """Fields that differ between two status views (chain, input, output, snapshot)."""
    found = set()
    if before.get("snapshot") != after.get("snapshot"):
        found.add(("snapshot",))
    old = {b.get("slot"): b for b in before.get("chain") or []}
    new = {b.get("slot"): b for b in after.get("chain") or []}
    for slot in set(old) | set(new):
        a, b = old.get(slot) or {}, new.get(slot) or {}
        if a.get("model_id") != b.get("model_id") or bool(a.get("empty")) != bool(b.get("empty")):
            found.add(("model", slot))
            continue
        if bool(a.get("enabled")) != bool(b.get("enabled")):
            found.add(("enabled", slot))
        params_a, params_b = a.get("params") or {}, b.get("params") or {}
        for name in set(params_a) | set(params_b):
            if not _same(params_a.get(name), params_b.get(name)):
                found.add(("param", slot, name))
    for io in ("input", "output"):
        side_a, side_b = before.get(io) or {}, after.get(io) or {}
        for name in set(side_a) | set(side_b):
            if (side_a.get(name) or {}).get("value") != (side_b.get(name) or {}).get("value"):
                found.add((io, name))
    return found


def capture_problem(result):
    from podgoai.record.tone_job import capture_problem as problem
    return problem(result)


class ToneProfileAdapter(out.OutputAdapter):
    """Factory-buffer measurement; inherits receipts, rendering, capture cache and origin repair."""

    def entry(self, slot: int) -> dict:
        return next(e for e in self.d["profile"]["presets"] if e["slot"] == slot)

    def variant(self, slot: int, variant_id: str) -> dict:
        return next(v for v in self.entry(slot)["variants"] if v["id"] == variant_id)

    def call(self, command, *args, reason=None):
        if command not in ALLOWED_COMMANDS:
            raise RuntimeError(f"{command} is refused by factory profiling; it never saves or edits structure")
        if command == "recall" and args and args[0] in (1, "user") and len(args) > 1:
            origin = self.receipt("origin") or {}
            if parse_slot(args[1]) != origin.get("slot") or origin.get("setlist") != 1:
                raise RuntimeError("factory profiling recalls User presets only to return to the original")
        return super().call(command, *args, reason=reason)

    # ownership

    def assert_owner(self, reason="verify_ownership"):
        owner = self.receipt("owner")
        if not owner:
            raise RuntimeError("no measurement ownership receipt")
        observed = self.observed(reason)
        state = observed["state"]
        if (state.get("setlist") != FACTORY or state.get("slot") != owner["slot"]
                or observed["native_id"] not in owner["allowed_ids"]):
            raise RuntimeError("unrecognized edit buffer; refusing to discard possible user edits")
        return observed

    def recognized(self, observed: dict) -> str | None:
        """Why the current buffer may be replaced by a recall, or None when it is unknown."""
        state = observed["state"]
        origin = self.receipt("origin")
        if (origin and state.get("setlist") == origin.get("setlist") and state.get("slot") == origin["slot"]
                and out.device_identity_accepted(origin, observed["native_id"])):
            return "original"
        if state.get("setlist") != FACTORY:
            return None
        owner = self.receipt("owner") or {}
        if owner.get("slot") == state.get("slot") and observed["native_id"] in owner.get("allowed_ids", []):
            return "job_edit"
        parked = self.receipt("parked") or {}
        if parked.get("slot") == state.get("slot") and parked.get("native_id") == observed["native_id"]:
            return "parked_factory"
        factory = self.receipt(f"factory:{state.get('slot')}")
        if factory and self.matches_factory(self.read(), factory):
            return "stored_factory"
        return None

    @staticmethod
    def first_recall(factory: dict):
        """The native buffer read right after the first recall of this factory slot, if kept."""
        import msgpack
        from podgoai.preset.l6helix import parse_body
        path = factory.get("backup")
        if not path or not Path(path).exists():
            return None
        return parse_body(msgpack.unpackb(Path(path).read_bytes(), strict_map_key=False))

    def matches_factory(self, current, factory: dict) -> bool:
        """Same stored factory tone; a recall may permute controller rows or move the UI cursor only."""
        if out.tone_native_id(current) == factory["tone_id"]:
            return True
        first = self.first_recall(factory)
        return first is not None and out.tone_native_id(first) == factory["tone_id"] \
            and out.buffer_equivalent(current, first)

    def park(self, slot: int, reason: str) -> dict:
        """Leave the edited factory buffer by recalling a neighbouring factory slot.

        The pedal keeps edit-buffer changes when the slot already loaded is
        recalled again, so only a different slot discards them.
        """
        neighbour = slot + 1 if slot < 127 else slot - 1
        self.call("recall", FACTORY, neighbour, reason=reason)
        observed = self.observed(f"{reason}.readback")
        if observed["state"].get("setlist") != FACTORY or observed["state"].get("slot") != neighbour:
            raise RuntimeError(f"recall away from factory {slot_label(slot)} did not land on {slot_label(neighbour)}")
        self.persist("parked", {"setlist": FACTORY, "slot": neighbour, "native_id": observed["native_id"],
                                "left": slot}, "readback_verified")
        return observed

    def recall_factory(self, slot: int, reason: str) -> dict:
        current = self.observed(f"{reason}.identify_buffer")
        why = self.recognized(current)
        if why is None:
            raise RuntimeError("unrecognized edit buffer; refusing to recall away from possible user edits")
        if why == "job_edit" and current["state"].get("slot") == slot:
            self.park(slot, f"{reason}.leave_edited")
        self.persist("recall-intent", {"slot": slot, "from": current["state"].get("slot"),
                                       "from_setlist": current["state"].get("setlist"), "recognized_as": why},
                     "pending")
        self.call("recall", FACTORY, slot, reason=reason)
        observed = self.observed(f"{reason}.readback")
        if observed["state"].get("setlist") != FACTORY or observed["state"].get("slot") != slot:
            raise RuntimeError(f"factory recall readback mismatch for {slot_label(slot)}")
        return observed

    def write(self, command: str, *args):
        """One scalar write on the owned factory buffer, read back; never retried blindly."""
        before = self.assert_owner(f"{command}.verify_owner_before_write")
        owner = self.receipt("owner")
        if command == "set_bypass":
            allowed, check = {("enabled", int(args[0]))}, lambda s: next(
                b for b in s["chain"] if b.get("slot") == int(args[0])).get("enabled") == bool(args[1])
        elif command == "set_input_source":
            allowed, check = {("input", "@input")}, lambda s: self.call(
                "read_input_source", reason="verify_input_write").get("source") == args[0]
        else:
            raise ValueError(f"unsupported profiling write {command}")
        self.persist("pending-write", {"command": command, "arguments": list(args),
                                       "before_id": before["native_id"]}, "pending")
        try:
            self.call(command, *args, reason=f"apply.{command}")
        except Exception:
            after = self.observed(f"{command}.uncertain_write_readback")
            if not (_changes(before["state"], after["state"]) <= allowed and check(after["state"])):
                raise
            self.persist("uncertain-write-applied", {"command": command, "arguments": list(args)})
        after = self.observed(f"{command}.write_readback")
        extra = _changes(before["state"], after["state"]) - allowed
        if extra or not check(after["state"]):
            raise RuntimeError(f"{command} readback mismatch: " + ", ".join(sorted(map(str, extra))) if extra
                               else f"{command} readback mismatch")
        owner["allowed_ids"] = [after["native_id"]]
        self.persist("owner", owner, "readback_verified")
        self.persist("pending-write", {"command": command, "arguments": list(args),
                                       "after_id": after["native_id"]}, "verified")
        return after

    # tasks

    def prepare(self, task, job):
        from podgoai.record.device_binding import inventory, require_control, resolve
        binding = self.d["device"]
        host = binding["input"]["host"].lower()
        resolve(binding, inventory("asio") if host == "asio" else inventory())
        require_control(binding, getattr(self.pedal.device, "info", None))
        self.persist("readiness", {"device_discovered": True, "control_verified": True,
                                   "audio_path_recognized": True, "stream_verified": False, "signal_received": False})
        manifest = {t: self.input(t)[2] for t in self.d["takes"]}
        previous = self.receipt("inputs")
        if previous is not None and previous != manifest:
            raise RuntimeError("replay input contents changed; create a new profiling job")
        self.persist("inputs", manifest)
        origin = self.receipt("origin")
        if origin is None:
            import msgpack
            initial = self.call("status", reason="prepare.identify_source")
            raw = self.read()
            folder = out.takes_dir() / "output" / self.job_id
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "original.msgpack"
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(msgpack.packb(raw.body, use_bin_type=True))
            os.replace(temporary, path)
            origin = self.persist("origin", {
                "setlist": initial.get("setlist"), "slot": initial["slot"], "state": initial,
                "native_id": out.native_id(raw), "clone_id": out.native_id(raw, True),
                "input_source": self.call("read_input_source", reason="prepare.backup_input")["source"],
                "backup": str(path)})
        return {"backup": origin["backup"], "source_setlist": origin.get("setlist"), "source_slot": origin["slot"],
                "work": None, "device_id": self.d["device"]["device_id"]}

    def load(self, task, job):
        slot = task["payload"]["slot"]
        entry = self.entry(slot)
        label = entry["slot_label"]
        observed = self.recall_factory(slot, "load.recall_factory")
        state = observed["state"]
        raw = self.read()
        import msgpack
        folder = out.takes_dir() / "output" / self.job_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"factory-{slot}.msgpack"
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(msgpack.packb(raw.body, use_bin_type=True))
        os.replace(temporary, path)
        factory = {"slot": slot, "native_id": observed["native_id"], "tone_id": out.tone_native_id(raw),
                   "backup": str(path),
                   "name": state.get("name"), "firmware": state.get("firmware"), "snapshot": state.get("snapshot"),
                   "chain": state.get("chain"), "input": state.get("input"), "output": state.get("output")}
        self.persist(f"factory:{slot}", factory, "recorded")
        self.persist("owner", {"job_id": self.job_id, "setlist": FACTORY, "slot": slot,
                               "allowed_ids": [observed["native_id"]]}, "readback_verified")
        drift = parameter_drift(entry, device_profile(raw, slot, state.get("name")))
        if drift:
            self.persist(f"factory-drift:{slot}", {"differences": drift}, "skipped")
            return {"skipped": "device_differs_from_backup", "slot": label, "differences": drift[:20],
                    "difference_count": len(drift)}
        if self.call("read_input_source", reason="load.check_input")["source"] != USB_INPUT:
            self.write("set_input_source", USB_INPUT)
        gate = {k: (v or {}).get("value") for k, v in (state.get("input") or {}).items()
                if k in ("noiseGate", "threshold", "decay")}
        return {"loaded": True, "slot": label, "native_id": observed["native_id"], "matches_backup": True,
                "input_gate_as_stored": gate, "storage_verified": False, "saved": False}

    def configure(self, task, job):
        slot, variant_id = task["payload"]["slot"], task["payload"]["variant"]
        variant = self.variant(slot, variant_id)
        state = self.assert_owner("configure.verify_owner")["state"]
        for block in state.get("chain") or []:
            if block.get("empty"):
                continue
            wanted = variant["enabled"].get(str(block["slot"]))
            if wanted is None:
                raise RuntimeError(f"block {block['slot']} is not in the variant plan")
            if bool(block.get("enabled")) != wanted:
                state = self.write("set_bypass", block["slot"], wanted)["state"]
        actual = self.assert_owner("configure.verify_render_state")["state"]
        enabled = {str(b["slot"]): b["enabled"] for b in actual["chain"] if b.get("model")}
        if enabled != variant["enabled"]:
            raise RuntimeError("variant bypass expectation mismatch")
        if self.call("read_input_source", reason="configure.check_input")["source"] != USB_INPUT:
            raise RuntimeError("input source is not USB 3/4 after load")
        self.persist("expected", {"snapshot": actual["snapshot"], "enabled": enabled})
        from podgoai.record.ab_capture import audible_digest, reamp_preset
        render_state = reamp_preset(actual)
        self.persist("render-state", render_state)
        self.persist(f"variant:{slot}:{variant_id}", {"enabled": enabled, "audible": audible_digest(render_state),
                                                      "render_state": render_state})
        return {"slot": slot_label(slot), "variant": variant_id, "readback_verified": True, "enabled": enabled,
                "audio_effect_proven": False}

    def capture(self, task, job):
        result = super().capture(task, job)
        problem = capture_problem(result)
        result.update(slot=task["payload"]["slot"], variant=task["payload"]["variant"],
                      error_code=problem, valid=problem is None)
        return result

    def capture_key(self, identity, render_state=None):
        if render_state is None:
            return super().capture_key(identity)
        stored = self.receipt
        self.receipt = lambda key: render_state if key == "render-state" else stored(key)
        try:
            return super().capture_key(identity)
        finally:
            del self.receipt

    def cached_capture(self, task) -> bool:
        """True when a valid stored render exists for this task's variant and input."""
        import hashlib
        state = self.receipt(f"variant:{task['payload']['slot']}:{task['payload']['variant']}")
        if not state:
            return False
        _, _, identity = self.input(task["payload"]["take"])
        key = self.capture_key(identity, state["render_state"])
        for path in self.cache_candidates(key):
            if not path.is_file():
                continue
            try:
                with np.load(path, allow_pickle=False) as cached:
                    meta = json.loads(str(cached["metadata"]))
                    if meta.get("key") == key and hashlib.sha256(cached["output"].tobytes()).hexdigest() \
                            == meta.get("output_sha256"):
                        return True
            except (OSError, ValueError, KeyError):
                continue
        return False

    def discard(self, task, job):
        slot = task["payload"]["slot"]
        factory = self.receipt(f"factory:{slot}")
        if factory is None:
            return {"required": False, "readback_verified": True, "saved": False}
        parked = self.receipt("parked") or {}
        current = self.observed("discard.identify_buffer")
        if (parked.get("left") == slot and current["state"].get("setlist") == FACTORY
                and current["state"].get("slot") == parked["slot"] and current["native_id"] == parked["native_id"]):
            before, observed = {"native_id": None}, current
        else:
            before = self.assert_owner("discard.verify_owner")
            observed = self.park(slot, "discard.leave_factory")
        self.persist(f"discard:{slot}", {"edited_native_id": before["native_id"],
                                         "landed": observed["state"].get("slot"),
                                         "landed_native_id": observed["native_id"]}, "verified")
        return {"required": True, "discarded": True, "readback_verified": True, "saved": False,
                "slot": slot_label(slot), "left_for": slot_label(observed["state"]["slot"]),
                "factory_storage": "unchanged: save and import commands are refused by this job"}

    def restore(self, task, job):
        origin = self.receipt("origin")
        if origin is None:
            return {"attempted": False, "readback_verified": True, "reason": "no_device_mutation"}
        actual = self.observed("restore.identify_buffer")
        state = actual["state"]
        if (state.get("setlist") == origin.get("setlist") and state.get("slot") == origin["slot"]
                and out.device_identity_accepted(origin, actual["native_id"])):
            return {"attempted": False, "readback_verified": True, "slot": origin["slot"],
                    "setlist": origin.get("setlist")}
        if self.recognized(actual) is None:
            raise RuntimeError("unrecognized edit buffer; original not recalled and no edits discarded")
        self.call("recall", origin.get("setlist", 1), origin["slot"], reason="restore.return_source")
        actual = self.restore_source_buffer(origin)
        if (actual["state"].get("slot") != origin["slot"]
                or actual["state"].get("setlist", origin.get("setlist")) != origin.get("setlist")
                or not out.device_identity_accepted(origin, actual["native_id"])):
            raise RuntimeError("original return readback failed; native backup retained")
        return {"attempted": True, "readback_verified": True, "slot": origin["slot"],
                "setlist": origin.get("setlist")}

    def analyze(self, task, job):
        from podgoai.record.tone_profile_ingest import ingest_job
        return ingest_job(job, self.persist, self.receipt)


def _handler(adapter, kind):
    return {"output_prepare": adapter.prepare, "profile_load": adapter.load, "profile_configure": adapter.configure,
            "output_preflight": adapter.preflight, "profile_capture": adapter.capture,
            "profile_discard": adapter.discard}[kind]


def _set(store, job_id, task_id, state, result=None, error=None):
    with store.db:
        store.db.execute("UPDATE tasks SET state=?, result=?, error=? WHERE job_id=? AND id=?",
                         (state, None if result is None else json.dumps(result), error, job_id, task_id))


def _reconcile(store, job_id, adapter) -> str | None:
    """Resume rules: cached captures resume without audio; an open preset is recalled again."""
    job = store.snapshot(job_id)
    for task in job["tasks"]:
        if task["state"] not in ("uncertain", "running") or task["kind"] in ("profile_restore", "profile_analyze"):
            continue
        if task["kind"] == "profile_capture":
            if adapter.cached_capture(task):
                _set(store, job_id, task["id"], "pending")
                continue
            return "capture_uncertain_audio_retry_requires_approval"
        _set(store, job_id, task["id"], "pending")
    job = store.snapshot(job_id)
    for entry in adapter.d["profile"]["presets"]:
        rows = [t for t in job["tasks"] if (t.get("payload") or {}).get("slot") == entry["slot"]
                and t["kind"] != "output_preflight"]
        load = next(t for t in rows if t["kind"] == "profile_load")
        discard = next(t for t in rows if t["kind"] == "profile_discard")
        if load["state"] != "completed" or discard["state"] == "completed" or (load.get("result") or {}).get("skipped"):
            continue
        pending = {t["payload"].get("variant") for t in rows if t["kind"] == "profile_capture"
                   and t["state"] != "completed"}
        if not pending:
            continue
        _set(store, job_id, load["id"], "pending")
        for t in rows:
            if t["kind"] == "profile_configure" and t["payload"]["variant"] in pending:
                _set(store, job_id, t["id"], "pending")
    return None


def _skip_preset(store, job_id, slot, reason):
    with store.db:
        for task in store.snapshot(job_id)["tasks"]:
            if ((task.get("payload") or {}).get("slot") == slot
                    and task["kind"] in SKIPPABLE and task["state"] != "completed"):
                store.db.execute("UPDATE tasks SET state='completed', result=? WHERE job_id=? AND id=?",
                                 (json.dumps({"skipped": reason}), job_id, task["id"]))


RETRY_ARCHIVED = ("owner", "expected", "render-state", "communication", "abort", "readiness", "recovery",
                  "failure", "pending-write", "recall-intent")


def reset_for_retry(store, job_id) -> dict:
    """Explicit audio retry after a verified original return: archive transient receipts, reopen unfinished tasks.

    Completed captures, presets already discarded and their analysis stay; the
    render budget and backups stay. Only the user's fresh retry request may call this.
    """
    import uuid
    job = store.snapshot(job_id)
    recovery = store.receipt("output:" + job_id + ":recovery")
    restore = (json.loads(recovery["payload"]) if recovery else {}).get("restore") or {}
    if not restore.get("readback_verified"):
        return {"ok": False, "state": "recovery_required", "job_id": job_id,
                "error": "verify the original return before retrying audio"}
    suffix = uuid.uuid4().hex
    with store.db:
        for key in RETRY_ARCHIVED:
            rid = "output:" + job_id + ":" + key
            row = store.receipt(rid)
            if row:
                store.db.execute("INSERT INTO receipts VALUES (?,?,?,?)",
                                 (rid + ":history:" + suffix, job_id, row["state"], row["payload"]))
                store.db.execute("DELETE FROM receipts WHERE id=?", (rid,))
        store.db.execute("UPDATE tasks SET state='pending', error=NULL WHERE job_id=? AND "
                         "(state!='completed' OR kind IN ('profile_restore','profile_analyze'))", (job_id,))
        store.db.execute("UPDATE jobs SET state='ready' WHERE id=?", (job_id,))
    reopened = [t["id"] for t in job["tasks"] if t["state"] != "completed"]
    return {"ok": True, "job_id": job_id, "reopened": reopened}


def run(store, job_id, adapter):
    """Hardware tasks, then original return, then offline analysis; never an automatic audio retry."""
    failure, abort, halted = None, adapter.receipt("abort"), None
    blocked = None if abort else _reconcile(store, job_id, adapter)
    if not abort and not blocked and (adapter.receipt("communication") or {}).get("unstable"):
        blocked = "communication_unstable_recovery_only"
    if blocked:
        failure = blocked
        adapter.persist("failure", {"kind": "resume", "error": blocked, "stream_open_allowed": False})
    if not blocked and not abort:
        skipped = set()
        for task in store.snapshot(job_id)["tasks"]:
            if task["kind"] not in HARDWARE_KINDS or task["state"] == "completed":
                continue
            if (task.get("payload") or {}).get("slot") in skipped and task["kind"] in SKIPPABLE:
                continue
            abort = adapter.receipt("abort")
            if abort:
                break
            if store.snapshot(job_id)["state"] in ("paused", "cancelled"):
                halted = store.snapshot(job_id)["state"]
                break
            with store.db:
                store.db.execute("UPDATE tasks SET state='running' WHERE job_id=? AND id=?", (job_id, task["id"]))
                store.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
            try:
                adapter.current_task = task["id"]
                from podgoai.record.performance import span
                with span("output.task", kind=task["kind"]):
                    result = _handler(adapter, task["kind"])(task, store.snapshot(job_id))
                store.finish(job_id, task["id"], result)
                if task["kind"] == "profile_load" and result.get("skipped"):
                    _skip_preset(store, job_id, task["payload"]["slot"], result["skipped"])
                    skipped.add(task["payload"]["slot"])
            except Exception as exc:
                store.uncertain(job_id, task["id"], exc)
                failure = str(exc)
                category = ("communication" if (adapter.receipt("communication") or {}).get("unstable")
                            else "render_budget" if "budget exhausted" in failure
                            else "audio_stream_or_signal" if (adapter.receipt("readiness") or {}).get("error")
                            else "state_or_input_contract")
                adapter.persist("failure", {"task": task["id"], "category": category, "error": failure})
                break
    recovery = {}
    restore = next(t for t in store.snapshot(job_id)["tasks"] if t["kind"] == "profile_restore")
    hardware_done = all(t["state"] == "completed" for t in store.snapshot(job_id)["tasks"]
                        if t["kind"] in HARDWARE_KINDS)
    if restore["state"] == "completed":
        recovery["restore"] = restore["result"]
    else:
        with store.db:
            store.db.execute("UPDATE tasks SET state='running' WHERE job_id=? AND id=?", (job_id, restore["id"]))
        try:
            adapter.current_task = restore["id"]
            result = adapter.restore(restore, store.snapshot(job_id))
            if hardware_done:
                store.finish(job_id, restore["id"], result)
            else:
                _set(store, job_id, restore["id"], "pending", result)
            recovery["restore"] = result
        except Exception as exc:
            store.uncertain(job_id, restore["id"], exc)
            recovery["restore"] = {"readback_verified": False, "error": str(exc)}
    adapter.persist("recovery", recovery)
    analysis = next(t for t in store.snapshot(job_id)["tasks"] if t["kind"] == "profile_analyze")
    if recovery["restore"].get("readback_verified") and analysis["state"] != "completed":
        with store.db:
            store.db.execute("UPDATE tasks SET state='running' WHERE job_id=? AND id=?", (job_id, analysis["id"]))
        try:
            adapter.current_task = analysis["id"]
            result = adapter.analyze(analysis, store.snapshot(job_id))
            if hardware_done and result.get("complete"):
                store.finish(job_id, analysis["id"], result)
            else:
                _set(store, job_id, analysis["id"], "pending", result)
        except Exception as exc:
            store.uncertain(job_id, analysis["id"], exc)
            failure = failure or str(exc)
            adapter.persist("failure", {"task": analysis["id"], "category": "analysis", "error": str(exc)})
    job = store.snapshot(job_id)
    complete = all(t["state"] == "completed" for t in job["tasks"])
    state = ("completed" if complete
             else "recovery_required" if not recovery["restore"].get("readback_verified")
             else "aborted" if abort else halted or "blocked_device")
    with store.db:
        store.db.execute("UPDATE jobs SET state=? WHERE id=?", (state, job_id))
    store.event(job_id, state, {"error": failure, "recovery": recovery})
    return store.snapshot(job_id)


def summary(job, store) -> dict:
    def receipt(key):
        row = store.receipt("output:" + job["id"] + ":" + key)
        return json.loads(row["payload"]) if row else None
    tasks = job["tasks"]
    captures = [t for t in tasks if t["kind"] == "profile_capture"]
    done = [t for t in captures if t["state"] == "completed" and not (t.get("result") or {}).get("skipped")]
    skipped = [t for t in tasks if t["kind"] == "profile_load" and (t.get("result") or {}).get("skipped")]
    discards = [t for t in tasks if t["kind"] == "profile_discard"]
    analysis = next((t for t in tasks if t["kind"] == "profile_analyze"), {})
    recovery = receipt("recovery") or {}
    return {"execution_completed": job["state"] == "completed",
            "presets": len(job["definition"]["profile"]["presets"]),
            "captures_completed": len(done), "captures_planned": len(captures),
            "new_renders": sum(1 for t in done if not t["result"].get("reused_output")),
            "invalid_captures": [{"task": t["id"], "error_code": t["result"].get("error_code")}
                                 for t in done if t["result"].get("error_code")],
            "skipped_presets": [{"task": t["id"], **t["result"]} for t in skipped],
            "factory_discards_verified": sum(1 for t in discards if t["state"] == "completed"
                                             and (t.get("result") or {}).get("readback_verified")),
            "original_return_verified": bool((recovery.get("restore") or {}).get("readback_verified")),
            "analysis": analysis.get("result"), "source_preset_saved": False, "factory_preset_saved": False,
            "wip_used": False, "readiness": receipt("readiness"), "failure": receipt("failure"),
            "communication": receipt("communication"), "render_attempts": receipt("attempts"),
            "device": job["definition"]["device"]}

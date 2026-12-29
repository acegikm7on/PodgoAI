"""Block models, parameters, bypass, and controller assignment."""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path

from podgoai.preset import catalog, dsp
from podgoai.pedal.device import (
    GLOBAL_EQ_ENABLE,
    GLOBAL_EQ_HIGH_CUT_FREQ,
    GLOBAL_EQ_LOW_CUT_FREQ,
    GLOBAL_EQ_LOW_PEAK_FREQ,
    GLOBAL_EQ_LOW_PEAK_GAIN,
    GLOBAL_EQ_LOW_PEAK_Q,
    GLOBAL_EQ_MID_GAIN,
    PodGo,
)
from podgoai.preset.editor import (
    BYPASS_TARGETS,
    FS_COLOR_NAMES,
    PresetEditor,
    controller_number,
    uses_fixed_block_import,
)
from podgoai.preset import model_names
from podgoai.preset.l6helix import Preset
from podgoai.pedal.midi import MidiError, MidiOut
from podgoai.preset.backup_files import official_backup_dir, safe_filename
from podgoai.preset.preset import load_pgp, save_pgp
from podgoai.pedal.usb_transport import TransportError

log = logging.getLogger(__name__)

RECALL_SETTLE_S = 0.3
RECALL_RETRIES = 4
from podgoai.tone.common import *  # noqa: F401,F403

class ChainOps:
    def set_param(self, slot: str | int, param: str, value) -> dict:
        parsed = parse_value(value)
        preset = self.device.active_preset()
        editor = PresetEditor(copy.deepcopy(preset))
        target = str(slot).strip().lower()
        if target in ("input", "in", "output", "out"):
            io = "input" if target.startswith("in") else "output"
            names = [symbol for symbol, _label, _spec in catalog.io_param_meta(io)]
            index = _param_index(names, param)
            editor.set_io_param(io, index, parsed)
            sent = editor.io_values(io)[index]
            block_index = editor.io_block_index(io)
            where = io
        else:
            slot_index = parse_chain_slot(slot)
            block = preset.chain[slot_index] if slot_index < len(preset.chain) else None
            if block is None:
                raise ControlError(f"slot {slot_index} is empty")
            names = editor._block_param_names(slot_index)
            index = _param_index(names, param)
            if index >= len(block.params):
                raise ControlError(f"{param} is not stored on this block")
            editor.set_param(slot_index, index, parsed)
            sent = editor.preset.chain[slot_index].params[index]
            block_index = editor.block_index(slot_index)
            where = slot_index
        if not self.device.set_param(block_index, index, sent):
            raise ControlError("pedal rejected the parameter write")
        follows_snapshot = (
            not isinstance(where, str) and editor.param_follows_snapshot(where, index)
        )
        if follows_snapshot:
            # POD Go Edit uses op 30 alone for an assigned snapshot knob.
            # Never overwrite the pedal's native update with a serialized preset.
            actual = self.device.active_preset()
            if actual.current_snapshot != preset.current_snapshot:
                raise ControlError("snapshot changed during parameter write; readback is uncertain")
            actual_editor = PresetEditor(actual)
            stored = {
                (slot, param_idx): value
                for slot, param_idx, value in actual_editor.snapshot_param_pushes(
                    actual.current_snapshot
                )
            }
            if (not actual_editor.param_follows_snapshot(where, index)
                    or (where, index) not in stored
                    or not _same(sent, stored[(where, index)])):
                raise ControlError(
                    "native parameter write did not verify in the selected snapshot; "
                    "no full-preset fallback was sent"
                )
            readback = actual.chain[where].params[index]
        else:
            readback = self._read_param(where, index)
        if not _same(sent, readback):
            raise ControlError(
                f"parameter readback {readback!r} does not match sent {sent!r}"
            )
        return {
            "ok": True,
            "slot": where,
            "param": param,
            "value": _json_value(readback),
            "snapshot_value_verified": bool(follows_snapshot),
        }

    def set_params_many(self, updates: list[dict], *, remember=None) -> dict:
        """Batch parameter writes: one initial/readback pair, scalar writes only.

        Each item in updates is {'slot': str|int, 'param': str, 'value': Any}.
        Validates all items before any USB write, skips unchanged values, stops
        on the first rejected/uncertain write, and verifies via a single final
        preset readback.
        """
        if not isinstance(updates, list):
            raise ControlError("updates must be a list of {'slot', 'param', 'value'} dicts")
        if not updates:
            return {"ok": True, "state": "no_op", "requested": [], "changed": [],
                    "unchanged": [], "attempted": [], "usb_writes": 0, "saved": False}

        before = self.device.active_preset()
        identity = self.device.active_state()
        edit = PresetEditor(copy.deepcopy(before))

        # Validate all entries upfront; keep last value if (where, index) repeats.
        resolved: dict[tuple[str | int, int], dict] = {}
        order: list[tuple[str | int, int]] = []
        for raw in updates:
            if not isinstance(raw, dict) or not {"slot", "param", "value"}.issubset(raw):
                raise ControlError("each update must be a dict with 'slot', 'param', and 'value'")
            parsed = parse_value(raw["value"])
            param_name = str(raw["param"])
            target = str(raw["slot"]).strip().lower()
            if target in ("input", "in", "output", "out"):
                io = "input" if target.startswith("in") else "output"
                names = [symbol for symbol, _label, _spec in catalog.io_param_meta(io)]
                index = _param_index(names, param_name)
                orig = before.io_values(io)[index] if hasattr(before, "io_values") else edit.io_values(io)[index]
                edit.set_io_param(io, index, parsed)
                sent = edit.io_values(io)[index]
                block_index = edit.io_block_index(io)
                where: str | int = io
                follows_snap = False
            else:
                slot_index = parse_chain_slot(raw["slot"])
                block = before.chain[slot_index] if slot_index < len(before.chain) else None
                if block is None:
                    raise ControlError(f"slot {slot_index} is empty")
                names = edit._block_param_names(slot_index)
                index = _param_index(names, param_name)
                if index >= len(block.params):
                    raise ControlError(f"{param_name} is not stored on this block")
                orig = block.params[index]
                edit.set_param(slot_index, index, parsed)
                sent = edit.preset.chain[slot_index].params[index]
                block_index = edit.block_index(slot_index)
                where = slot_index
                follows_snap = edit.param_follows_snapshot(slot_index, index)

            key = (where, index)
            if key not in resolved:
                order.append(key)
            resolved[key] = {
                "where": where,
                "param": names[index],
                "index": index,
                "block_index": block_index,
                "original": orig,
                "sent": sent,
                "follows_snapshot": follows_snap,
            }

        pending = [resolved[k] for k in order if not _same(resolved[k]["original"], resolved[k]["sent"])]
        unchanged = [
            {"slot": resolved[k]["where"], "param": resolved[k]["param"], "value": _json_value(resolved[k]["original"])}
            for k in order if _same(resolved[k]["original"], resolved[k]["sent"])
        ]
        if not pending:
            return {
                "ok": True,
                "state": "unchanged",
                "snapshot": before.current_snapshot,
                "changed": [],
                "unchanged": unchanged,
                "attempted": [],
                "not_attempted": [],
                "requested_state_verified": True,
                "communication_unstable": False,
                "usb_writes": 0,
                "saved": False,
            }

        attempted, accepted = [], []
        error = None
        for item in pending:
            if remember is not None:
                remember(item["where"], item["index"], item["original"], identity, item["param"])
            attempted.append(item)
            try:
                if not self.device.set_param(item["block_index"], item["index"], item["sent"]):
                    raise ControlError("pedal rejected the parameter write")
                accepted.append(item)
            except Exception as exc:
                error = f"slot {item['where']} param {item['param']}: {exc}"
                log.warning("batch set_params_many stopped: %s", error)
                break

        observed: list[dict] = []
        verification_error = None
        verified = False
        try:
            after = self.device.active_preset()
            now = self.device.active_state()
            if ((now.setlist, now.slot) != (identity.setlist, identity.slot)
                    or after.current_snapshot != before.current_snapshot
                    or [b.model_id if b else None for b in after.chain]
                       != [b.model_id if b else None for b in before.chain]):
                raise ControlError("preset, snapshot or block models changed during batch")
            after_editor = PresetEditor(after)
            snap_pushes = {
                (s, p_idx): val
                for s, p_idx, val in after_editor.snapshot_param_pushes(after.current_snapshot)
            }
            all_ok = True
            for k in order:
                item = resolved[k]
                where = item["where"]
                idx = item["index"]
                if isinstance(where, str):
                    rb = after_editor.io_values(where)[idx]
                else:
                    rb = after.chain[where].params[idx]
                    if item["follows_snapshot"]:
                        if (not after_editor.param_follows_snapshot(where, idx)
                                or (where, idx) not in snap_pushes
                                or not _same(item["sent"], snap_pushes[(where, idx)])):
                            all_ok = False
                if not _same(item["sent"], rb):
                    all_ok = False
                observed.append({
                    "slot": where,
                    "param": item["param"],
                    "value": _json_value(rb),
                    "matched": _same(item["sent"], rb),
                })
            verified = all_ok
            if not verified:
                verification_error = "one or more parameters did not match sent values after readback"
        except Exception as exc:
            verification_error = str(exc)

        changed = [
            {"slot": o["slot"], "param": o["param"], "value": o["value"]}
            for o in observed if o["matched"] and any(a["where"] == o["slot"] and a["param"] == o["param"] for a in attempted)
        ]
        result = {
            "ok": verified and error is None and verification_error is None,
            "state": "verified" if verified and error is None and verification_error is None
                     else "verified_with_warning" if verified and verification_error is None else "partial_or_uncertain",
            "snapshot": before.current_snapshot,
            "changed": changed,
            "unchanged": unchanged,
            "attempted": [{"slot": a["where"], "param": a["param"]} for a in attempted],
            "acknowledged": [{"slot": a["where"], "param": a["param"]} for a in accepted],
            "not_attempted": [{"slot": p["where"], "param": p["param"]} for p in pending if p not in attempted],
            "observed": observed,
            "requested_state_verified": verified and verification_error is None,
            "communication_unstable": error is not None,
            "usb_writes": len(attempted),
            "atomic": False,
            "saved": False,
        }
        if error:
            result["error"] = error
        if verification_error:
            result["verification_error"] = verification_error
        return result
    def set_bypass(self, slot: str | int, enabled: bool) -> dict:
        slot_index = parse_chain_slot(slot)
        preset = self.device.active_preset()
        editor = PresetEditor(preset)
        if slot_index >= len(preset.chain) or preset.chain[slot_index] is None:
            raise ControlError(f"slot {slot_index} is empty")
        editor.set_bypass(slot_index, bool(enabled))
        block_index = editor.block_index(slot_index)
        if not self.device.set_block_enabled(block_index, bool(enabled)):
            raise ControlError("pedal rejected the bypass write")
        readback = self.device.active_preset()
        actual = bool(readback.chain[slot_index].enabled)
        if actual != bool(enabled):
            raise ControlError(
                f"bypass readback is {actual}, requested {bool(enabled)}"
            )
        return {"ok": True, "slot": slot_index, "enabled": actual}
    def set_bypass_many(self, slots: list[int], enabled: bool, *, remember=None) -> dict:
        """Absolute batch bypass: one initial/readback pair, scalar writes only.

        Stops after the first uncertain/rejected write. Never toggles, dumps the
        preset, switches snapshots, saves, or automatically rolls back a batch.
        """
        if not isinstance(slots, list) or any(type(s) is not int or s < 0 for s in slots):
            raise ControlError("slots must be a list of nonnegative zero-based block indices")
        if type(enabled) is not bool:
            raise ControlError("enabled must be boolean")
        unique = list(dict.fromkeys(slots))
        if not unique:
            return {"ok": True, "state": "no_op", "requested": [], "changed": [],
                    "unchanged": [], "attempted": [], "usb_writes": 0, "saved": False}
        before = self.device.active_preset()
        for slot in unique:
            if slot >= len(before.chain) or before.chain[slot] is None:
                raise ControlError(f"slot {slot} is empty or outside the current chain")
        original = {s: bool(before.chain[s].enabled) for s in unique}
        pending = [s for s in unique if original[s] != enabled]
        unchanged = [s for s in unique if original[s] == enabled]
        if not pending:
            return {"ok": True, "state": "unchanged", "requested": unique,
                "enabled": enabled, "snapshot": before.current_snapshot, "changed": [],
                "unchanged": unchanged, "attempted": [], "not_attempted": [],
                "observed": original, "requested_state_verified": True,
                "communication_unstable": False, "usb_writes": 0, "saved": False}
        identity = self.device.active_state()
        edit = PresetEditor(copy.deepcopy(before))
        attempted, accepted = [], []
        error = None
        for slot in pending:
            if remember is not None:
                remember(slot, original[slot], identity)
            attempted.append(slot)
            log.info("batch bypass slot=%d block=%d enabled=%s pending", slot, edit.block_index(slot), enabled)
            try:
                if not self.device.set_block_enabled_once(edit.block_index(slot), enabled):
                    raise ControlError("pedal rejected the bypass write")
                accepted.append(slot)
                log.info("batch bypass slot=%d acknowledged", slot)
            except Exception as exc:
                error = f"slot {slot}: {exc}"
                log.warning("batch bypass stopped: %s", error)
                break
        observed, verification_error, verified = {}, None, False
        try:
            after = self.device.active_preset()
            now = self.device.active_state()
            if ((now.setlist, now.slot) != (identity.setlist, identity.slot)
                    or after.current_snapshot != before.current_snapshot
                    or [b.model_id if b else None for b in after.chain]
                       != [b.model_id if b else None for b in before.chain]):
                raise ControlError("preset, snapshot or block models changed during batch")
            observed = {s: bool(after.chain[s].enabled) for s in unique}
            if any(bool(a.enabled) != bool(b.enabled) for i,(a,b) in enumerate(zip(before.chain,after.chain))
                   if a is not None and b is not None and i not in unique):
                raise ControlError("an unrequested block changed during batch")
            verified = all(observed[s] == enabled for s in unique)
            if not verified:
                verification_error = "one or more requested blocks did not reach the requested state"
        except Exception as exc:
            verification_error = str(exc)
        changed = [s for s in attempted if observed.get(s) == enabled and original[s] != enabled]
        result = {"ok": verified and error is None and verification_error is None,
            "state": "verified" if verified and error is None and verification_error is None
                     else "verified_with_warning" if verified and verification_error is None else "partial_or_uncertain",
            "requested": unique, "enabled": enabled, "snapshot": before.current_snapshot,
            "changed": changed, "unchanged": unchanged, "attempted": attempted,
            "acknowledged": accepted, "not_attempted": [s for s in pending if s not in attempted],
            "observed": observed, "requested_state_verified": verified and verification_error is None,
            "communication_unstable": error is not None,
            "usb_writes": len(attempted), "atomic": False, "saved": False}
        if error: result["error"] = error
        if verification_error: result["verification_error"] = verification_error
        log.info("batch bypass result=%s", result)
        return result

    def assign_controller(
        self,
        slot: str | int,
        param: str,
        source: str | None = None,
        clear: bool = False,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> dict:
        """Assign, clear, or set the min/max of one knob controller.

        source is EXP 1, EXP 2, FS1–FS8, or Snapshots. clear sends controller 0.
        minimum and maximum are fractions from 0 to 1 (opcodes 65 and 66).
        """
        editor = self._editor_for_active()
        slot_index = parse_chain_slot(slot)
        names = _chain_param_names(editor, slot_index)
        index = _param_index(names, param)
        block_index = editor.block_index(slot_index)
        number = 0
        if clear:
            if not self.device.set_controller_assign(block_index, index, 0):
                raise ControlError("pedal rejected the controller clear")
        elif source:
            number = controller_number(source)
            if number == 11:
                try:
                    editor.require_ordered_snapshot_assignment(slot_index, index)
                except ValueError as exc:
                    raise ControlError(str(exc)) from exc
            if not self.device.set_controller_assign(block_index, index, number):
                raise ControlError("pedal rejected the controller assignment")
        elif minimum is None and maximum is None:
            raise ControlError("pass a controller source, --clear, or min/max")
        if minimum is not None:
            if not self.device.set_controller_min(block_index, index, float(minimum)):
                raise ControlError("pedal rejected the controller minimum")
        if maximum is not None:
            if not self.device.set_controller_max(block_index, index, float(maximum)):
                raise ControlError("pedal rejected the controller maximum")
        if number == 11:
            actual = PresetEditor(self.device.active_preset())
            assignment = actual.controller_assignment(slot_index, index)
            if not assignment or assignment["num"] != 11:
                raise ControlError("snapshot controller assignment did not verify")
            try:
                actual.require_ordered_snapshot_assignment(slot_index, index)
            except ValueError as exc:
                raise ControlError("device controller order did not verify: " + str(exc)) from exc
            if ((minimum is not None and not _same(minimum, assignment["min"]))
                    or (maximum is not None and not _same(maximum, assignment["max"]))):
                raise ControlError("snapshot controller range did not verify")
        return {
            "ok": True,
            "slot": slot_index,
            "param": names[index],
            "controller": number if source or clear else None,
            "source": source,
            "min": minimum,
            "max": maximum,
        }
    def assign_bypass(self, slot: str | int, target: str | None) -> dict:
        """Assign or clear one block's bypass switch. Opcodes 56 and 57.

        target is FS1-FS8, EXP Toe, or none. Clearing sends the switch that
        was assigned. A different switch is cleared first, then assigned.
        """
        editor = self._editor_for_active()
        slot_index = parse_chain_slot(slot)
        block_index = editor.block_index(slot_index)
        previous = editor.bypass_target(slot_index)
        wanted = None if target is None or str(target).strip().lower() == "none" else str(target)
        if wanted is not None and wanted not in BYPASS_TARGETS:
            raise ControlError(f"unknown bypass target {target!r}")
        prev_id = None if previous is None else BYPASS_TARGETS.index(previous)
        new_id = None if wanted is None else BYPASS_TARGETS.index(wanted)
        if prev_id != new_id and prev_id is not None:
            if not self.device.clear_bypass_target(block_index, prev_id):
                raise ControlError("pedal rejected the bypass clear")
        if prev_id != new_id and new_id is not None:
            if not self.device.set_bypass_target(block_index, new_id):
                raise ControlError("pedal rejected the bypass assignment")
        return {
            "ok": True,
            "slot": slot_index,
            "target": wanted,
        }
    def set_input_source(self, source: str) -> dict:
        """Select Guitar or USB 3/4 on the input block.

        Sends opcode 42 with field 51. Guitar is 1 and USB 3/4 is 4.
        """
        value = catalog.input_source_value(source)
        editor = self._editor_for_active()
        block_index = editor.io_block_index("input")
        if not self.device.set_input_source(value, block_index):
            raise ControlError("pedal rejected the input source")
        readback = PresetEditor(self.device.active_preset()).input_source()
        return {
            "ok": True,
            "source": catalog.input_source_name(value),
            "value": value,
            "readback": readback,
            "readback_source": catalog.input_source_name(readback),
        }
    def set_gate(
        self,
        enabled: bool | None = None,
        threshold: float | None = None,
        decay: float | None = None,
    ) -> dict:
        """Input noise gate. Omit a field to leave it unchanged."""
        editor = self._editor_for_active()
        block_index = editor.io_block_index("input")
        writes: list[tuple[int, float]] = []
        if enabled is not None:
            editor.set_io_param("input", 0, bool(enabled))
            writes.append((0, float(bool(enabled))))
        if threshold is not None:
            editor.set_io_param("input", 1, float(threshold))
            writes.append((1, float(threshold)))
        if decay is not None:
            editor.set_io_param("input", 2, float(decay))
            writes.append((2, float(decay)))
        if not writes:
            raise ControlError("pass enabled, threshold, or decay")
        for index, value in writes:
            if not self.device.set_param(block_index, index, value):
                raise ControlError(f"pedal rejected input gate parameter {index}")
        values = self.device.active_preset()
        view = _io_view(PresetEditor(values), "input")
        view["ok"] = True
        return view
    def set_model(self, slot: str | int, model: str) -> dict:
        slot_index = parse_chain_slot(slot)
        info = resolve_model(model)
        if info.wire_id is None:
            raise ControlError(f"{info.name} has no wire id in the catalog")
        preset = self.device.active_preset()
        if slot_index >= len(preset.chain):
            raise ControlError(f"slot {slot_index} is out of range")
        editor = PresetEditor(preset)
        current = preset.chain[slot_index]
        if uses_fixed_block_import(current, info.name):
            state = self.device.active_state()
            pgp = editor.prepare_fixed_block_pgp(
                slot_index, info.name, state.name or "Preset"
            )
            imported = apply_imported_pgp(
                self.device, self.midi, pgp, state.setlist, state.slot
            )
            imported.pop("preset", None)
            imported["model"] = info.name
            imported["display_name"] = info.display_name
            imported["chain_slot"] = slot_index
            return imported
        if current is None:
            editor.swap_model(slot_index, info.name)
            if not self.device.write_chain_blob(editor.to_blob(), editor.block_index(slot_index)):
                raise ControlError("pedal rejected filling the empty slot")
        else:
            block_index = editor.block_index(slot_index)
            if not self.device.set_model(block_index, info.wire_id):
                raise ControlError(f"pedal rejected model {info.name}")
        readback = self.device.active_preset()
        found = catalog.lookup(readback.chain[slot_index].model_id)
        actual = found.name if found else None
        if actual != info.name:
            raise ControlError(f"model readback is {actual}, requested {info.name}")
        return {
            "ok": True,
            "slot": slot_index,
            "model": actual,
            "display_name": info.display_name,
        }
    def restore_amp_cab(self, amp_model: str, cab_model: str,
                        amp_slot: int = 5, cab_slot: int = 6) -> dict:
        """Restore the two empty dedicated slots in bypass; never save here.

        Build only those blocks from the factory template and keep the active
        native body, including controller rows and all unrelated settings.
        """
        from podgoai.preset.l6helix import BLK_ENABLED, ENTRY_PAYLOAD
        from podgoai.preset.dsp import assert_safe_edit
        if amp_slot == cab_slot or any(i < 0 or i >= 10 for i in (amp_slot, cab_slot)):
            raise ControlError("Amp/Cab restoration needs two distinct chain slots")
        for name, category in ((amp_model, "Amp"), (cab_model, "Cab")):
            if catalog.display_category(name) != category:
                raise ControlError(f"{name} is not an {category} model")
        original = self.device.active_preset()
        if len(original.chain) != 10:
            raise ControlError("Amp/Cab restoration requires the intact ten-slot row")
        for slot in (amp_slot, cab_slot):
            if original.chain[slot] is not None:
                raise ControlError(f"slot {slot} is occupied; no block was overwritten")
        for block in original.chain:
            info = catalog.lookup(block.model_id) if block else None
            if info and catalog.display_category(info.name) in ("Amp", "Cab"):
                raise ControlError("the preset already contains an Amp or Cab")
        from podgoai.preset.local_data import require_default_preset
        try:
            template_path = require_default_preset()
        except (FileNotFoundError, ValueError) as exc:
            raise ControlError(str(exc)) from exc
        donor, warnings = PresetEditor.from_pgp(load_pgp(template_path))
        if warnings:
            raise ControlError("factory template could not be decoded cleanly")
        donor.swap_model(5, amp_model)
        donor.swap_model(6, cab_model)
        target = PresetEditor(copy.deepcopy(original))
        for slot, source in ((amp_slot, 5), (cab_slot, 6)):
            entry = copy.deepcopy(donor._chain_entries()[source])
            entry[ENTRY_PAYLOAD][BLK_ENABLED] = False
            destination = target._chain_entries()[slot]
            destination.clear()
            destination.update(entry)
            for index in range(4):
                target.set_snapshot_block_enabled(index, slot, False)
        assert_safe_edit(original, target.preset)
        ack_error = None
        try:
            if not self.device.write_chain_blob(target.to_blob(), None):
                ack_error = "write returned false"
        except TransportError as exc:
            # The write may have applied. Never retransmit before readback.
            ack_error = str(exc)
        actual = self.device.active_preset()
        if not _restored_native_body_matches(target.body, actual.body):
            raise ControlError("Amp/Cab restore readback mismatch; do not save; recovery required")
        return {"ok": True, "saved": False, "amp_slot": amp_slot,
                "amp_model": amp_model, "cab_slot": cab_slot,
                "cab_model": cab_model, "enabled": False,
                "all_four_snapshots_bypassed": True,
                "native_readback_verified": True, "write_ack_error": ack_error}

    def move_block(self, src: str | int, dest: str | int) -> dict:
        src_index = parse_chain_slot(src)
        dest_index = parse_chain_slot(dest)
        editor = PresetEditor(self.device.active_preset())
        editor.move_block(src_index, dest_index)
        block_index = None
        try:
            block_index = editor.block_index(dest_index)
        except ValueError:
            block_index = None
        if not self.device.write_chain_blob(editor.to_blob(), block_index):
            raise ControlError("pedal rejected the block move")
        return self.status()
    def clear_slot(self, slot: str | int) -> dict:
        slot_index = parse_chain_slot(slot)
        preset = self.device.active_preset()
        editor = PresetEditor(preset)
        if uses_fixed_block_import(preset.chain[slot_index], None):
            state = self.device.active_state()
            pgp = editor.prepare_fixed_block_pgp(
                slot_index, None, state.name or "Preset"
            )
            imported = apply_imported_pgp(
                self.device, self.midi, pgp, state.setlist, state.slot
            )
            imported.pop("preset", None)
            return {"ok": True, "slot": slot_index, "empty": True, "saved": True}
        editor.clear_slot(slot_index)
        if not self.device.write_chain_blob(editor.to_blob(), None):
            raise ControlError("pedal rejected clearing the slot")
        readback = self.device.active_preset()
        if readback.chain[slot_index] is not None:
            raise ControlError(f"slot {slot_index} is still occupied after clear")
        return {"ok": True, "slot": slot_index, "empty": True}

    def read_param_value(self, slot: str | int, param: str) -> dict:
        """Current value of one parameter, without writing."""
        preset = self.device.active_preset()
        editor = PresetEditor(preset)
        target = str(slot).strip().lower()
        if target in ("input", "in", "output", "out"):
            io = "input" if target.startswith("in") else "output"
            names = [symbol for symbol, _label, _spec in catalog.io_param_meta(io)]
            index = _param_index(names, param)
            value = editor.io_values(io)[index]
            where: str | int = io
        else:
            slot_index = parse_chain_slot(slot)
            block = preset.chain[slot_index] if slot_index < len(preset.chain) else None
            if block is None:
                raise ControlError(f"slot {slot_index} is empty")
            names = editor._block_param_names(slot_index)
            index = _param_index(names, param)
            if index >= len(block.params):
                raise ControlError(f"{param} is not stored on this block")
            value = block.params[index]
            where = slot_index
        return {"slot": where, "name": names[index], "value": _json_value(value)}

    def read_bypass(self, slot: str | int) -> dict:
        """Whether a chain block is enabled, without writing."""
        slot_index = parse_chain_slot(slot)
        preset = self.device.active_preset()
        if slot_index >= len(preset.chain) or preset.chain[slot_index] is None:
            raise ControlError(f"slot {slot_index} is empty")
        return {"slot": slot_index, "enabled": bool(preset.chain[slot_index].enabled)}

    def read_input_source(self) -> dict:
        """Current input source label and wire value, without writing."""
        editor = self._editor_for_active()
        value = editor.input_source()
        return {
            "source": catalog.input_source_name(value),
            "value": value,
        }


def _restored_native_body_matches(expected, actual):
    """Ignore controller entry order and float32 roundoff, nothing else."""
    import math
    def canonical(body):
        body = copy.deepcopy(body)
        for group in body.get(4) or []:
            if group:
                group.sort(key=lambda entry: entry[0])
        return body
    def same(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, bool) or isinstance(b, bool):
            return type(a) is type(b) and a == b
        if isinstance(a, (float, int)) and isinstance(b, (float, int)):
            return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-6)
        return a == b
    return same(canonical(expected), canonical(actual))

"""Setlists, recall, directory order, and saving the edit buffer."""

from __future__ import annotations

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
from podgoai.pedal.session import SessionError
from podgoai.pedal.usb_transport import TransportError

log = logging.getLogger(__name__)

RECALL_SETTLE_S = 0.3
RECALL_RETRIES = 4
from podgoai.tone.common import *  # noqa: F401,F403

class PresetOps:
    def list_setlists(self) -> dict:
        names = self.device.list_setlists() or ["Factory", "User"]
        return {
            "ok": True,
            "setlists": [
                {"index": index, "name": name} for index, name in enumerate(names)
            ],
        }
    def list_presets(self, setlist: str | int = 0, name: str = "") -> dict:
        names = self.device.list_setlists() or ["Factory", "User"]
        index = parse_setlist(setlist, names)
        entries = self.device.list_presets(index)
        prefix = str(name or "").strip()
        presets = [
            {
                "slot": entry.slot,
                "slot_label": slot_label(entry.slot),
                "name": entry.name,
                "index": entry.index,
            }
            for entry in entries
            if not prefix or str(entry.name).startswith(prefix)
        ]
        return {
            "ok": True,
            "setlist": index,
            "setlist_name": names[index] if index < len(names) else str(index),
            "presets": presets,
        }
    def active(self) -> dict:
        return self.status()
    def recall(self, setlist: str | int, slot: str | int) -> dict:
        names = self.device.list_setlists() or ["Factory", "User"]
        setlist_index = parse_setlist(setlist, names)
        slot_index = parse_slot(slot)
        self.device.change_preset(setlist_index, slot_index)
        state = self._wait_for_slot(setlist_index, slot_index)
        if state is None and self.midi is not None:
            self.midi.recall(setlist_index, slot_index)
            state = self._wait_for_slot(setlist_index, slot_index)
        if state is None:
            raise ControlError(
                f"preset did not load (setlist {setlist_index}, slot {slot_index})"
            )
        return self.status()
    def reorder_presets(self, src: str | int, dest: str | int) -> dict:
        """Move a User preset. The slots between the two positions shift by one."""
        src_index = parse_slot(src)
        dest_index = parse_slot(dest)
        try:
            ok = self.device.reorder_presets(1, src_index, dest_index)
        except ValueError as exc:
            raise ControlError(str(exc)) from exc
        if not ok:
            raise ControlError("pedal rejected the preset move")
        return {
            "ok": True,
            "from": slot_label(src_index),
            "to": slot_label(dest_index),
        }
    def save_preset(
        self,
        name: str | None = None,
        setlist: str | int | None = None,
        slot: str | int | None = None,
        *,
        verify_storage: bool = False,
    ) -> dict:
        """Write the edit buffer. Job callers may perform their own stored readback."""
        state = self.device.active_state()
        names = self.device.list_setlists() or ["Factory", "User"]
        setlist_index = state.setlist if setlist is None else parse_setlist(setlist, names)
        slot_index = state.slot if slot is None else parse_slot(slot)
        preset_name = name if name else state.name
        from podgoai.tone.clone import validate_new_preset_name
        validate_new_preset_name(preset_name, state.name)
        result = {"setlist": setlist_index, "slot": slot_index,
                  "slot_label": slot_label(slot_index), "name": preset_name,
                  "storage_verified": False}
        if verify_storage:
            import msgpack
            import uuid

            from podgoai.record.output_job import copy_equivalent
            from podgoai.record.takes import takes_dir

            expected = self.device.active_preset()
            if len(expected.chain) != 10 or not any(expected.chain):
                raise ControlError("refusing to save an empty or malformed preset chain")
            away = next((p["slot"] for p in self.list_presets(setlist_index)["presets"]
                         if p["slot"] != slot_index), None)
            if away is None:
                raise ControlError("no alternate slot for stored preset verification")
            folder = takes_dir() / "save-backups"
            folder.mkdir(parents=True, exist_ok=True)
            backup = folder / f"{setlist_index}-{slot_label(slot_index)}-{uuid.uuid4().hex}.msgpack"
            backup.write_bytes(msgpack.packb(expected.body, use_bin_type=True))
            result["native_backup"] = str(backup)
        try:
            acknowledged = self.device.save_preset(setlist_index, slot_index, preset_name)
        except (TransportError, SessionError, OSError) as exc:
            if not verify_storage:
                raise
            return {**result, "ok": False, "saved": False, "save_acknowledged": False,
                    "save_outcome": "uncertain", "error": str(exc)}
        if not acknowledged:
            if not verify_storage:
                raise ControlError("save was not confirmed; inspect the slot before another save")
            return {**result, "ok": False, "saved": False, "save_acknowledged": False,
                    "save_outcome": "unconfirmed", "error": "save was not confirmed; edit buffer retained for recovery"}
        result["save_acknowledged"] = True
        if verify_storage:
            try:
                self.recall(setlist_index, away)
                stored = self.recall(setlist_index, slot_index)
                if ((stored.get("setlist"), stored.get("slot"), stored.get("name"))
                        != (setlist_index, slot_index, preset_name)
                        or not copy_equivalent(expected, self.device.active_preset())):
                    raise ControlError("stored preset differs from the intended preset")
            except (ControlError, TransportError, SessionError, OSError) as exc:
                return {**result, "ok": False, "saved": False,
                        "save_outcome": "verification_failed", "error": str(exc)}
            result["storage_verified"] = True
        return {**result, "ok": True, "saved": True}
    def export_pgp(
        self,
        path: str,
        setlist: str | int | None = None,
        slot: str | int | None = None,
    ) -> dict:
        """Write a preset to a .pgp file. Does not change stored pedal memory.

        With a setlist or slot, that preset is recalled first. Otherwise the
        active preset is written.
        """
        if setlist is not None or slot is not None:
            names = self.device.list_setlists() or ["Factory", "User"]
            state = self.device.active_state()
            setlist_index = state.setlist if setlist is None else parse_setlist(setlist, names)
            slot_index = state.slot if slot is None else parse_slot(slot)
            if state.setlist != setlist_index or state.slot != slot_index:
                self.recall(setlist_index, slot_index)
        state = self.device.active_state()
        editor = PresetEditor(self.device.active_preset())
        destination = Path(path)
        save_pgp(editor.to_pgp(state.name), destination)
        return {
            "ok": True,
            "path": str(destination.resolve()),
            "name": state.name,
            "slot": state.slot,
            "slot_label": slot_label(state.slot),
            "format": "pgp",
        }
    def import_pgp(
        self,
        path: str,
        setlist: str | int | None = None,
        slot: str | int | None = None,
    ) -> dict:
        """Load a .pgp into a pedal slot and save it.

        The file's chain is written to the pedal. A file that changes the
        10-slot row, adds a second amp, cab, wah, volume, send/return, or
        preset EQ, or passes the DSP limit is refused before anything is
        sent. The slot is saved only when the pedal reads back the file's chain.
        """
        pgp = load_pgp(path)
        names = self.device.list_setlists() or ["Factory", "User"]
        state = self.device.active_state()
        setlist_index = state.setlist if setlist is None else parse_setlist(setlist, names)
        slot_index = state.slot if slot is None else parse_slot(slot)
        result = apply_imported_pgp(
            self.device, self.midi, pgp, setlist_index, slot_index
        )
        result.pop("preset", None)
        result["path"] = str(Path(path).resolve())
        return result
    def backup_preset(self) -> dict:
        """Save the active preset as a .pgp in POD Go Edit's backup folder.

        A full .pgb also holds IRs and global settings, which this app cannot
        read, so the editor's Create Backup remains the way to write one.
        """
        state = self.device.active_state()
        folder = official_backup_dir()
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d")
        path = folder / f"{safe_filename(state.name)} {stamp}.pgp"
        suffix = 2
        while path.exists():
            path = folder / f"{safe_filename(state.name)} {stamp}-{suffix}.pgp"
            suffix += 1
        saved = self.export_pgp(str(path))
        saved["format"] = "pgp"
        return saved

    def copy_preset_settings(
        self,
        source_setlist: str | int,
        source_slot: str | int,
        *,
        copy_snapshot_meta: bool = True,
        copy_snapshot_bypass: bool = True,
        copy_enabled: bool = False,
        exclude_slots: list[int] | None = None,
        save: bool = False,
    ) -> dict:
        """Read source slot once and batch-apply snapshot meta / bypasses to active slot."""
        names = self.device.list_setlists() or ["Factory", "User"]
        src_setlist = parse_setlist(source_setlist, names)
        src_slot = parse_slot(source_slot)

        target_state = self.device.active_state()
        dst_setlist, dst_slot = target_state.setlist, target_state.slot

        if (src_setlist, src_slot) == (dst_setlist, dst_slot):
            raise ControlError("source and target slots must differ")

        self.recall(src_setlist, src_slot)
        src_preset = self.device.active_preset()
        src_ed = PresetEditor(src_preset)

        self.recall(dst_setlist, dst_slot)
        dst_preset = self.device.active_preset()
        dst_ed = PresetEditor(dst_preset)

        excluded = set(int(s) for s in (exclude_slots or []))
        copied_snapshots: list[dict] = []
        if copy_snapshot_meta:
            updates = [
                {
                    "index": idx,
                    "name": src_preset.snapshots[idx].name,
                    "color": src_ed.snapshot_color(idx),
                }
                for idx in range(min(4, len(src_preset.snapshots)))
            ]
            meta_res = self.set_snapshots_meta(updates)
            copied_snapshots = meta_res["snapshots"]
            dst_preset = self.device.active_preset()
            dst_ed = PresetEditor(dst_preset)

        bypass_changes: list[dict] = []
        if copy_snapshot_bypass or copy_enabled:
            src_by_model: dict[int, list[int]] = {}
            for s, b in enumerate(src_preset.chain):
                if b is not None:
                    src_by_model.setdefault(b.model_id, []).append(s)

            for slot_idx, dst_blk in enumerate(dst_preset.chain):
                if dst_blk is None or slot_idx in excluded:
                    continue
                matched_src = None
                same_model = src_by_model.get(dst_blk.model_id, [])
                if slot_idx in same_model:
                    matched_src = slot_idx
                elif len(same_model) == 1:
                    matched_src = same_model[0]
                elif src_preset.chain[slot_idx] is not None:
                    matched_src = slot_idx
                if matched_src is None:
                    continue

                src_blk = src_preset.chain[matched_src]
                src_follows = src_ed.snapshot_bypass_follows(matched_src)
                dst_follows = dst_ed.snapshot_bypass_follows(slot_idx)
                changed_follows = False
                if copy_snapshot_bypass and dst_follows != src_follows:
                    self.set_snapshot_bypass_mode(slot_idx, src_follows)
                    changed_follows = True

                changed_enabled = False
                if copy_enabled and dst_blk.enabled != src_blk.enabled:
                    self.set_bypass(slot_idx, src_blk.enabled)
                    changed_enabled = True

                if changed_follows or changed_enabled:
                    bypass_changes.append({
                        "slot": slot_idx,
                        "source_slot": matched_src,
                        "follows": src_follows if copy_snapshot_bypass else dst_follows,
                        "enabled": src_blk.enabled if copy_enabled else dst_blk.enabled,
                    })

        saved_res = self.save_preset(verify_storage=True) if save else None
        result = {
            "ok": saved_res is None or saved_res.get("storage_verified") is True,
            "source": {"setlist": src_setlist, "slot": slot_label(src_slot)},
            "target": {"setlist": dst_setlist, "slot": slot_label(dst_slot)},
            "excluded_slots": sorted(excluded),
            "snapshots": copied_snapshots,
            "bypass_changes": bypass_changes,
            "saved": bool(saved_res and saved_res.get("storage_verified")),
        }
        if saved_res is not None:
            result["save_result"] = saved_res
            if not result["ok"]:
                result["error"] = saved_res.get("error", "preset storage could not be verified")
        return result

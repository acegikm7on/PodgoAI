"""Snapshot select, names, and which values follow the snapshot."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from podgoai.preset import catalog, dsp, l6helix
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

class SnapshotOps:
    def set_snapshot(self, index: int, *, known_valid_snapshots: set[int] | None = None) -> dict:
        if not 0 <= index <= 3:
            raise ControlError("snapshot index must be 0-3")
        if known_valid_snapshots is None or index not in known_valid_snapshots:
            snaps = self._editor_for_active().preset.snapshots
            if index >= len(snaps) or not snaps[index].valid:
                raise ControlError(
                    f"snapshot {index} is not valid, so selecting it does not load its bypasses"
                )
        ok = self.device.set_snapshot(index)
        if not ok and self.midi is not None:
            self.midi.snapshot(index)
            ok = True
        if not ok:
            raise ControlError(f"pedal rejected snapshot {index}")
        time.sleep(RECALL_SETTLE_S)
        view = self.status()
        if view["snapshot"] != index:
            raise ControlError(
                f"snapshot readback is {view['snapshot']}, requested {index}"
            )
        outcome = getattr(self.device, "last_write_outcome", None)
        if isinstance(outcome, dict):
            view["transport_outcome"] = outcome
        return view
    def rename_snapshot(self, index: int, name: str) -> dict:
        editor = self._editor_for_active()
        editor.rename_snapshot(index, name)
        readback = self._write_editor(editor)
        actual = readback.snapshots[index].name
        wanted = name.replace("\x00", "").strip()
        if actual != wanted:
            raise ControlError(f"snapshot name readback is {actual!r}, requested {wanted!r}")
        return {"ok": True, "index": index, "name": actual}
    def set_snapshot_color(self, index: int, color: str | int) -> dict:
        color_index = parse_color(color)
        editor = self._editor_for_active()
        editor.set_snapshot_color(index, color_index)
        readback = self._write_editor(editor)
        actual = PresetEditor(readback).snapshot_color(index)
        if actual != color_index:
            raise ControlError(
                f"snapshot color readback is {actual}, requested {color_index}"
            )
        return {
            "ok": True,
            "index": index,
            "color": actual,
            "color_name": FS_COLOR_NAMES[actual],
        }

    def set_snapshots_meta(self, snapshots: list[dict]) -> dict:
        """Batch-update snapshot names and/or LED colors in one chain write."""
        if not snapshots:
            raise ControlError("snapshots list must not be empty")
        normalized: list[tuple[int, str | None, int | None]] = []
        for entry in snapshots:
            if not isinstance(entry, dict) or "index" not in entry:
                raise ControlError("each snapshot entry must be a dict with 'index'")
            idx = int(entry["index"])
            if not 0 <= idx <= 3:
                raise ControlError("snapshot index must be 0-3")
            name = entry.get("name")
            color = entry.get("color")
            if name is None and color is None:
                raise ControlError(f"snapshot {idx} entry must specify 'name' and/or 'color'")
            wanted_name = None if name is None else str(name).replace("\x00", "").strip()
            wanted_color = None if color is None else parse_color(color)
            normalized.append((idx, wanted_name, wanted_color))

        editor = self._editor_for_active()
        for idx, wanted_name, wanted_color in normalized:
            if wanted_name is not None:
                editor.rename_snapshot(idx, wanted_name)
            if wanted_color is not None:
                editor.set_snapshot_color(idx, wanted_color)

        readback = self._write_editor(editor)
        readback_ed = PresetEditor(readback)
        results = []
        for idx, wanted_name, wanted_color in normalized:
            actual_name = readback.snapshots[idx].name
            actual_color = readback_ed.snapshot_color(idx)
            if wanted_name is not None and actual_name != wanted_name:
                raise ControlError(
                    f"snapshot {idx} name readback is {actual_name!r}, requested {wanted_name!r}"
                )
            if wanted_color is not None and actual_color != wanted_color:
                raise ControlError(
                    f"snapshot {idx} color readback is {actual_color}, requested {wanted_color}"
                )
            results.append({
                "index": idx,
                "name": actual_name,
                "color": actual_color,
                "color_name": FS_COLOR_NAMES[actual_color],
            })
        return {"ok": True, "snapshots": results}
    def copy_snapshot(self, index: int) -> dict:
        editor = self._editor_for_active()
        self._snapshot_clip = editor.copy_snapshot_settings(index)
        return {
            "ok": True,
            "index": index,
            "settings": _json_settings(self._snapshot_clip),
        }
    def paste_snapshot(self, index: int, settings: dict | None = None) -> dict:
        if settings is None:
            if not self._snapshot_clip:
                raise ControlError("copy a snapshot first")
            stored = self._snapshot_clip
        else:
            stored = _settings_from_json(settings)
        editor = self._editor_for_active()
        kept_name = editor.preset.snapshots[index].name
        kept_color = editor.snapshot_color(index)
        editor.paste_snapshot_settings(index, stored)
        readback_editor = PresetEditor(self._write_editor(editor))
        if readback_editor.preset.snapshots[index].name != kept_name:
            raise ControlError("paste changed the snapshot name")
        if readback_editor.snapshot_color(index) != kept_color:
            raise ControlError("paste changed the snapshot LED color")
        return {
            "ok": True,
            "index": index,
            "name": kept_name,
            "color": kept_color,
        }
    def set_snapshot_bypass_mode(self, slot: str | int, follows: bool) -> dict:
        """Use the captured native toggle and verify fresh device readback.

        Never serialize model field 23 or fall back to a full-chain write.
        This changes the edit buffer only; it does not save the preset.
        """
        if type(follows) is not bool:
            raise ControlError("follows must be a boolean")
        slot_index = parse_chain_slot(slot)
        editor = self._editor_for_active()
        if editor.preset.chain[slot_index] is None:
            raise ControlError(f"slot {slot_index} is empty")
        before = editor.preset
        if editor.body.get(l6helix.BODY_SNAPSHOTS, {}).get(13) is None:
            raise ControlError("native Snapshot Bypass flag table missing; no write sent")
        editor.snapshot_bypass_follows(slot_index)  # Validate before transmitting.
        acknowledged = self.device.set_snapshot_bypass_mode(
            editor.block_index(slot_index), follows
        )
        # Even an uncertain ACK must be checked, never automatically retried.
        actual = self.device.active_preset()
        signature = lambda p: [
            None if block is None else (block.model_id, block.params, block.enabled)
            for block in p.chain
        ]
        if signature(actual) != signature(before):
            raise ControlError("snapshot bypass changed the chain; do not save")
        actual_editor = PresetEditor(actual)
        if actual_editor.body.get(l6helix.BODY_SNAPSHOTS, {}).get(13) is None:
            raise ControlError("native Snapshot Bypass flag table missing from readback")
        if actual_editor.snapshot_bypass_follows(slot_index) != follows:
            raise ControlError(
                "snapshot bypass readback did not match; no fallback write was sent"
            )
        return {
            "ok": True, "slot": slot_index, "follows_snapshot": follows,
            "verified": True, "acknowledged": acknowledged, "saved": False,
        }
    def set_snapshot_valid(self, index: int) -> dict:
        """Store snapshot index so its bypasses load when it is selected."""
        if not 0 <= index <= 3:
            raise ControlError("snapshot index must be 0-3")
        editor = self._editor_for_active()
        if index < len(editor.preset.snapshots) and editor.preset.snapshots[index].valid:
            return {"ok": True, "index": index, "valid": True}
        editor.set_snapshot_valid(index)
        readback = self._write_editor(editor)
        if not readback.snapshots[index].valid:
            raise ControlError(f"snapshot {index} stayed empty")
        return {"ok": True, "index": index, "valid": True}

    def set_snapshot_block_enabled(
        self, slot: str | int, index: int, enabled: bool
    ) -> dict:
        """Turn one block on or off inside one snapshot."""
        if not 0 <= index <= 3:
            raise ControlError("snapshot index must be 0-3")
        slot_index = parse_chain_slot(slot)
        editor = self._editor_for_active()
        editor.set_snapshot_block_enabled(index, slot_index, bool(enabled))
        if not self.device.write_chain_blob(editor.to_blob()):
            raise ControlError("pedal rejected the snapshot bypass change")
        return {
            "ok": True,
            "slot": slot_index,
            "index": index,
            "enabled": bool(enabled),
        }
    def set_snapshot_param(self, slot: str | int, param: str, follows: bool) -> dict:
        """Give this knob its own value in each snapshot, or use one value."""
        slot_index = parse_chain_slot(slot)
        editor = self._editor_for_active()
        names = _chain_param_names(editor, slot_index)
        index = _param_index(names, param)
        editor.set_snapshot_param(slot_index, index, bool(follows))
        if not self.device.write_chain_blob(editor.to_blob()):
            raise ControlError("pedal rejected the snapshot knob change")
        return {
            "ok": True,
            "slot": slot_index,
            "param": names[index],
            "follows_snapshot": editor.param_follows_snapshot(slot_index, index),
        }
    def set_tempo_sync(
        self, slot: str | int, enabled: bool, note: str | None = None
    ) -> dict:
        """Follow tap tempo, or keep a fixed time. note is a division such as 1/8."""
        slot_index = parse_chain_slot(slot)
        editor = self._editor_for_active()
        names = _chain_param_names(editor, slot_index)
        if "TempoSync1" not in names:
            raise ControlError("this block has no tap-tempo switch")
        sync_index = names.index("TempoSync1")
        editor.set_param(slot_index, sync_index, bool(enabled))
        note_index = None
        note_value = None
        if note is not None:
            if "SyncSelect1" not in names:
                raise ControlError("this block has no note division")
            note_index = names.index("SyncSelect1")
            note_value = _sync_note_value(note)
            editor.set_param(slot_index, note_index, note_value)
        block_index = editor.block_index(slot_index)
        if not self.device.set_param(block_index, sync_index, bool(enabled)):
            raise ControlError("pedal rejected the tempo sync change")
        if note_index is not None and note_value is not None:
            if not self.device.set_param(block_index, note_index, note_value):
                raise ControlError("pedal rejected the note division")
        return {
            "ok": True,
            "slot": slot_index,
            "tap_tempo": bool(enabled),
            "note": note,
        }

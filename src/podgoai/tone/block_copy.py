"""Copy the blocks that differ between two saved presets.

The destination preset is not replaced, and this module does not save it.
Adding or removing a block is reported and refused: that can save the slot.
"""

from __future__ import annotations

from podgoai.preset import catalog
from podgoai.preset.editor import PresetEditor, uses_fixed_block_import
from podgoai.tone.common import ControlError, parse_setlist, parse_slot, slot_label


def _near(left, right) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return bool(left) == bool(right)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-3
    return left == right


def blocks_from_editor(editor: PresetEditor) -> list[dict]:
    """One dict per chain slot, including empty slots and snapshot bypasses."""
    views = []
    for slot, block in enumerate(editor.preset.chain):
        if block is None:
            views.append({"slot": slot, "empty": True})
            continue
        names = editor._block_param_names(slot)
        info = catalog.lookup(block.model_id)
        views.append(
            {
                "slot": slot,
                "empty": False,
                "model_id": block.model_id,
                "model": None if info is None else info.name,
                "params": dict(zip(names, block.params)),
                "snapshots": [
                    {
                        "index": index,
                        "valid": bool(snap.valid),
                        "enabled": bool(editor.snapshot_block_enabled(index, slot)),
                    }
                    for index, snap in enumerate(editor.preset.snapshots)
                ],
            }
        )
    return views


def diff_blocks(source: list[dict], dest: list[dict]) -> list[dict]:
    """Blocks whose model, knobs, or valid-snapshot bypass differ.

    `source` is the preset being copied from. Values in the result are the
    source values. A slot that is empty on only one side is `presence`.
    """
    changes = []
    for src, dst in zip(source, dest):
        slot = src["slot"]
        if src.get("empty") and dst.get("empty"):
            continue
        item: dict = {"slot": slot}
        changed = False
        if bool(src.get("empty")) != bool(dst.get("empty")):
            item["presence"] = "empty" if src.get("empty") else "occupied"
            changes.append(item)
            continue
        if src.get("model_id") != dst.get("model_id"):
            item["model_id"] = src.get("model_id")
            item["model"] = src.get("model")
            item["params"] = dict(src.get("params") or {})
            changed = True
        else:
            params = {
                name: value
                for name, value in (src.get("params") or {}).items()
                if not _near(value, (dst.get("params") or {}).get(name))
            }
            if params:
                item["params"] = params
                changed = True
        enables = []
        for src_snap, dst_snap in zip(src.get("snapshots") or [], dst.get("snapshots") or []):
            if not src_snap.get("valid") and not dst_snap.get("valid"):
                continue
            if src_snap.get("valid") != dst_snap.get("valid") or src_snap.get("enabled") != dst_snap.get("enabled"):
                enables.append(
                    {
                        "index": src_snap["index"],
                        "valid": bool(src_snap.get("valid")),
                        "enabled": bool(src_snap.get("enabled")),
                    }
                )
        if enables:
            item["snapshots"] = enables
            changed = True
        if changed:
            changes.append(item)
    return changes


def _refuse_structural(editor: PresetEditor, changes: list[dict]) -> None:
    for change in changes:
        slot = change["slot"]
        if "presence" in change:
            raise ControlError(
                f"slot {slot} would add or remove a block; this copy leaves the chain row as it is"
            )
        if "model" not in change:
            continue
        if not change.get("model"):
            raise ControlError(f"slot {slot} model has no catalog name")
        block = editor.preset.chain[slot]
        if uses_fixed_block_import(block, change.get("model")):
            raise ControlError(
                f"slot {slot} model change would save the preset; this copy does not save"
            )


def apply_block_changes(pedal, changes: list[dict]) -> list[dict]:
    """Write `changes` onto the active preset. Does not save.

    A snapshot that is empty on the source is left as reported and not written.
    """
    editor = PresetEditor(pedal.device.active_preset())
    _refuse_structural(editor, changes)
    skipped = []
    for change in changes:
        slot = change["slot"]
        if change.get("model"):
            pedal.set_model(slot, change["model"])
        for name, value in (change.get("params") or {}).items():
            pedal.set_param(slot, name, value)
        for snap in change.get("snapshots") or []:
            if not snap.get("valid"):
                skipped.append({"slot": slot, "snapshot": snap["index"]})
                continue
            pedal.set_snapshot_valid(snap["index"])
            pedal.set_snapshot_block_enabled(slot, snap["index"], snap["enabled"])
    return skipped


def copy_changed_blocks(pedal, source: str, dest: str, apply: bool, setlist: str = "user") -> dict:
    """Read two saved presets and, when apply is true, write the difference onto dest."""
    names = pedal.device.list_setlists() or ["Factory", "User"]
    setlist_index = parse_setlist(setlist, names)
    source_slot = parse_slot(source)
    dest_slot = parse_slot(dest)
    if source_slot == dest_slot:
        raise ControlError("choose two different preset slots")
    pedal.recall(setlist_index, source_slot)
    source_blocks = blocks_from_editor(PresetEditor(pedal.device.active_preset()))
    source_name = pedal.device.active_state().name
    pedal.recall(setlist_index, dest_slot)
    dest_editor = PresetEditor(pedal.device.active_preset())
    dest_name = pedal.device.active_state().name
    changes = diff_blocks(source_blocks, blocks_from_editor(dest_editor))
    result = {
        "ok": True,
        "apply": bool(apply),
        "saved": False,
        "setlist": setlist_index,
        "source": {"slot": source_slot, "slot_label": slot_label(source_slot), "name": source_name},
        "dest": {"slot": dest_slot, "slot_label": slot_label(dest_slot), "name": dest_name},
        "changes": changes,
    }
    if not apply or not changes:
        return result
    _refuse_structural(dest_editor, changes)
    backup = pedal.backup_preset()
    result["skipped"] = apply_block_changes(pedal, changes)
    result["backup"] = backup.get("path")
    return result

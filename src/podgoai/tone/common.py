"""Shared parsers and preset views for the tone API."""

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
    CTLD_MAX,
    CTLD_MIN,
    CTLD_NUM,
    CTRL_SOURCE_LABELS,
    FS_COLOR_NAMES,
    FS_MOMENTARY,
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


class ControlError(Exception):
    """The pedal rejected a command or the request was invalid."""


def slot_label(position: int) -> str:
    """01A-style label used by POD Go Edit (banks of four, A-D)."""
    return f"{position // 4 + 1:02d}{'ABCD'[position % 4]}"


def parse_chain_slot(text: str | int) -> int:
    """Block position in the current preset. 0 is the first block."""
    raw = str(text).strip()
    if not raw.isdigit():
        raise ControlError(
            f"chain slot must be a number starting at 0, got {text!r}. "
            "Preset labels such as 04A select a preset, not a block."
        )
    return int(raw)


def parse_slot(text: str | int) -> int:
    """Accept a 0-127 index or a label such as ``04A``."""
    if isinstance(text, int):
        slot = text
    else:
        raw = str(text).strip().upper()
        if raw.isdigit():
            slot = int(raw)
        else:
            if len(raw) < 2 or raw[-1] not in "ABCD":
                raise ControlError(f"slot must be 0-127 or a label like 04A, got {text!r}")
            bank = int(raw[:-1])
            slot = (bank - 1) * 4 + "ABCD".index(raw[-1])
    if not 0 <= slot <= 127:
        raise ControlError(f"slot out of range 0-127: {slot}")
    return slot


def parse_setlist(text: str | int, names: list[str] | None = None) -> int:
    """Accept 0/1, ``factory`` / ``user``, or a setlist name."""
    if isinstance(text, int):
        return text
    raw = str(text).strip().lower()
    if raw.isdigit():
        return int(raw)
    if raw in ("factory", "f"):
        return 0
    if raw in ("user", "u"):
        return 1
    if names:
        for index, name in enumerate(names):
            if name.lower() == raw:
                return index
    raise ControlError(f"unknown setlist {text!r} (use 0, 1, factory, or user)")


def parse_value(text: str | int | float | bool):
    """CLI/MCP value: numbers stay numeric, on/off become bool."""
    if isinstance(text, bool) or isinstance(text, (int, float)):
        return text
    raw = str(text).strip()
    low = raw.lower()
    if low in ("true", "on", "yes"):
        return True
    if low in ("false", "off", "no"):
        return False
    try:
        if any(ch in low for ch in ".e"):
            return float(raw)
        return int(raw)
    except ValueError as exc:
        raise ControlError(f"not a number or on/off: {text!r}") from exc


def _json_value(value):
    if isinstance(value, bool) or isinstance(value, (int, float, str)) or value is None:
        return value
    return str(value)


def _same(sent, readback) -> bool:
    if isinstance(sent, bool) or isinstance(readback, bool):
        return bool(sent) == bool(readback)
    try:
        return abs(float(sent) - float(readback)) <= 1e-3
    except (TypeError, ValueError):
        return sent == readback


def _param_index(names: tuple[str, ...] | list[str], param: str) -> int:
    want = param.lstrip("@").lower()
    for index, name in enumerate(names):
        if name.lstrip("@").lower() == want:
            return index
    have = [name.lstrip("@") for name in names]
    raise ControlError(f"unknown parameter {param!r}; this block has {have}")


def _chain_param_names(editor: PresetEditor, slot: int) -> list[str]:
    block = editor.preset.chain[slot]
    if block is None:
        raise ControlError(f"slot {slot} is empty")
    found = catalog.lookup(block.model_id)
    if found is None:
        raise ControlError(f"slot {slot} model is not in the catalog")
    return list(found.params)


def _sync_note_value(note: str) -> int:
    spec = catalog.control_spec("sync_note")
    labels = list(spec.labels) if spec is not None and spec.labels else []
    want = note.strip().lower()
    for index, label in enumerate(labels):
        if label.lower() == want:
            return index + 1
    raise ControlError(f"unknown note {note!r}; use one of {labels}")


def parse_color(value: str | int) -> int:
    """LED color as a palette index or a name such as Red or Auto."""
    if isinstance(value, int) and not isinstance(value, bool):
        index = value
    else:
        raw = str(value).strip()
        if raw.isdigit():
            index = int(raw)
        else:
            index = next(
                (
                    i
                    for i, name in enumerate(FS_COLOR_NAMES)
                    if name.lower() == raw.lower()
                ),
                None,
            )
            if index is None:
                raise ControlError(
                    f"unknown LED color {value!r}; use 0-{len(FS_COLOR_NAMES) - 1} "
                    f"or one of {list(FS_COLOR_NAMES)}"
                )
    if not 0 <= index < len(FS_COLOR_NAMES):
        raise ControlError(
            f"LED color {index} is outside 0-{len(FS_COLOR_NAMES) - 1}"
        )
    return index


def _json_settings(settings: dict) -> dict:
    return {str(key): value for key, value in settings.items()}


def _settings_from_json(settings: dict) -> dict:
    parsed = {}
    for key, value in settings.items():
        try:
            parsed[int(key)] = value
        except (TypeError, ValueError) as exc:
            raise ControlError(f"snapshot setting key {key!r} is not an integer") from exc
    return parsed


def describe_preset(preset: Preset, setlist: int, slot: int, name: str) -> dict:
    """JSON view of selected-snapshot settings. Does not touch USB or its input."""
    import copy
    editor = PresetEditor(copy.deepcopy(preset))
    # Object 22 retains base DSP values. The selected snapshot's bypass and
    # controller rows define its effective settings; do not mistake the base
    # values for the active snapshot or use them as a render-cache identity.
    current=preset.current_snapshot
    if 0 <= current < len(preset.snapshots) and preset.snapshots[current].valid:
        editor.recall_snapshot_locally(current)
    effective=editor.preset
    chain = []
    for index, block in enumerate(effective.chain):
        chain.append(_block_view(index, block, editor=editor))
    return {
        "ok": True,
        "setlist": setlist,
        "slot": slot,
        "slot_label": slot_label(slot),
        "name": name,
        "firmware": preset.firmware,
        "product": preset.product,
        "tempo": preset.tempo,
        "snapshot": preset.current_snapshot,
        "snapshots": [
            _snapshot_view(editor, index, snap)
            for index, snap in enumerate(preset.snapshots)
        ],
        "footswitches": _footswitches_view(editor),
        "input": _io_view(editor, "input"),
        "output": _io_view(editor, "output"),
        "chain": chain,
    }


def _snapshot_view(editor: PresetEditor, index: int, snap) -> dict:
    color = editor.snapshot_color(index)
    if 0 <= color < len(FS_COLOR_NAMES):
        color_name = FS_COLOR_NAMES[color]
    else:
        color_name = str(color)
    return {
        "index": index,
        "name": snap.name,
        "valid": snap.valid,
        "tempo": snap.tempo,
        "color": color,
        "color_name": color_name,
    }


def _block_view(slot: int, block, *, editor: PresetEditor | None = None) -> dict:
    if block is None:
        return {"slot": slot, "empty": True}
    found = catalog.lookup(block.model_id)
    info = catalog.model_info(found.name) if found else None
    params = {}
    for index, value in enumerate(block.params):
        if found and index < len(found.params):
            name = found.params[index]
        else:
            name = f"param{index}"
        params[name] = _json_value(value)
    view = {
        "slot": slot,
        "empty": False,
        "enabled": bool(block.enabled),
        "model": found.name if found else None,
        "model_id": block.model_id,
        "display_name": model_names.label(found.name) if found else None,
        "podgo_name": info.display_name if info else None,
        "based_on": model_names.based_on(found.name) if found else None,
        "category": info.category if info else None,
        "params": params,
    }
    if editor is not None:
        view["bypass"] = editor.bypass_target(slot)
    return view


def _block_display_name(chain, slot: int) -> str:
    if not (0 <= slot < len(chain) and chain[slot] is not None):
        return f"#{slot}"
    found = catalog.lookup(chain[slot].model_id)
    info = catalog.model_info(found.name) if found else None
    return (
        (info.display_name if info and info.display_name else None)
        or (found.name if found else f"#{slot}")
    )


def _footswitches_view(editor: PresetEditor) -> list[dict]:
    """FS1–FS8 + EXP Toe: labels, LED colors, bypass/controller assignments.

    ``assignments`` is the Monitor-oriented view:
    - bypass: ``off``/``on`` are block-enabled states under the standard
      LED-equals-enabled stomp convention (not an inverted-polarity field).
    - parameter: exposes controller ``min``/``max`` endpoints only —
      they are **not** claimed as FS Off/On values until mapping is verified.
    """
    chain = editor.preset.chain
    rows: list[dict] = []
    for target in BYPASS_TARGETS:
        slots = editor.bypass_blocks_on(target)
        color_index = editor.footswitch_color_index_for(target) if slots else 0
        if not 0 <= color_index < len(FS_COLOR_NAMES):
            color_index = 0
        names = [_block_display_name(chain, s) for s in slots]
        gi = BYPASS_TARGETS.index(target)
        groups = editor._fs_groups()
        group = groups[gi] if gi < len(groups) else None
        momentary = bool(
            group and any(bool(e.get(FS_MOMENTARY, False)) for e in group)
        )

        assignments: list[dict] = []
        for s, name in zip(slots, names):
            # Standard stomp: FS Off → block bypassed; FS On → block enabled.
            assignments.append(
                {
                    "slot": s,
                    "kind": "bypass",
                    "name": name,
                    "off": False,
                    "on": True,
                    "mapping": "led_equals_enabled",
                    "momentary": momentary,
                }
            )

        controls: list[dict] = []
        for s, pidx, ctl_def in editor._controllers_in_order():
            source = CTRL_SOURCE_LABELS.get(ctl_def[CTLD_NUM])
            if source != target:
                continue
            param_name = f"param{pidx}"
            if 0 <= s < len(chain) and chain[s] is not None:
                found = catalog.lookup(chain[s].model_id)
                if found and pidx < len(found.params):
                    param_name = found.params[pidx]
            block_name = _block_display_name(chain, s)
            lo = float(ctl_def[CTLD_MIN])
            hi = float(ctl_def[CTLD_MAX])
            controls.append(
                {
                    "slot": s,
                    "block": block_name,
                    "param": param_name,
                    "param_index": pidx,
                    "min": lo,
                    "max": hi,
                }
            )
            assignments.append(
                {
                    "slot": s,
                    "kind": "parameter",
                    "name": block_name,
                    "param": param_name,
                    "param_index": pidx,
                    "min": lo,
                    "max": hi,
                    "mapping": "controller_endpoints",
                }
            )

        has_assign = bool(slots) or bool(controls)
        custom = editor.footswitch_label_for(target) if has_assign else None
        if not has_assign:
            color_index = 0
        rows.append(
            {
                "id": target,
                "label": custom or target,
                "color": color_index,
                "color_name": FS_COLOR_NAMES[color_index],
                "bypass_slots": slots,
                "bypass_names": names,
                "controls": controls,
                "assignments": assignments,
                "momentary": momentary,
            }
        )
    return rows


def _io_view(editor: PresetEditor, io: str) -> dict:
    values = editor.io_values(io)
    params = {}
    for index, (symbol, label, _spec) in enumerate(catalog.io_param_meta(io)):
        if index < len(values):
            params[symbol] = {"label": label, "value": _json_value(values[index])}
    if io == "input":
        value = editor.input_source()
        params["@input"] = {
            "label": "Input From",
            "value": value,
            "source": catalog.input_source_name(value),
        }
    return params


def resolve_model(query: str) -> catalog.ModelInfo:
    """Match a catalog symbol or a display name. Ambiguous names raise."""
    text = query.strip()
    exact = catalog.model_info(text)
    if exact is not None:
        return exact
    catalog_models = list(catalog._full_catalog().values())
    by_display = [
        model for model in catalog_models
        if (model.display_name or "").lower() == text.lower()
    ]
    if len(by_display) == 1:
        return by_display[0]
    if len(by_display) > 1:
        symbols = ", ".join(model.name for model in by_display[:8])
        raise ControlError(f"{query!r} matches several models; use the symbol: {symbols}")
    by_gear = [
        model for model in catalog_models
        if (model_names.based_on(model.name) or "").lower() == text.lower()
    ]
    if len(by_gear) == 1:
        return by_gear[0]
    if len(by_gear) > 1:
        symbols = ", ".join(model.name for model in by_gear[:8])
        raise ControlError(f"{query!r} matches several models; use the symbol: {symbols}")
    needle = text.lower()
    partial = [
        model for model in catalog_models
        if needle in model.name.lower()
        or needle in (model.display_name or "").lower()
        or needle in (model_names.based_on(model.name) or "").lower()
    ]
    if len(partial) == 1:
        return partial[0]
    if not partial:
        raise ControlError(f"unknown model {query!r}")
    symbols = ", ".join(
        f"{model.display_name} ({model.name})" for model in partial[:8]
    )
    raise ControlError(f"{query!r} is ambiguous: {symbols}")


def search_models(query: str, limit: int = 20) -> list[dict]:
    needle = query.strip().lower()
    hits = []
    for model in catalog._full_catalog().values():
        gear = model_names.based_on(model.name) or ""
        hay = f"{model.name} {model.display_name or ''} {gear} {model.category or ''}".lower()
        if needle in hay:
            hits.append({
                "model": model.name,
                "display_name": model_names.label(model.name),
                "podgo_name": model.display_name,
                "based_on": gear or None,
                "category": model.category,
                "wire_id": model.wire_id,
            })
        if len(hits) >= limit:
            break
    return hits

def chain_model_ids(preset: Preset) -> list[int | None]:
    """Model id per chain slot. An empty slot is None."""
    return [None if block is None else block.model_id for block in preset.chain]


def _wait_slot(device, setlist: int, slot: int):
    state = None
    for _ in range(RECALL_RETRIES):
        time.sleep(RECALL_SETTLE_S)
        state = device.active_state()
        if state.setlist == setlist and state.slot == slot:
            return state
    return None


def _recall_for_import(device, midi, setlist: int, slot: int) -> None:
    """Make `slot` the active preset so the import edits that buffer."""
    try:
        device.change_preset(setlist, slot)
    except Exception as exc:
        log.warning("change_preset before import failed: %s", exc)
    if _wait_slot(device, setlist, slot) is not None:
        return
    if midi is not None:
        midi.recall(setlist, slot)
        if _wait_slot(device, setlist, slot) is not None:
            return
    raise ControlError(
        f"preset did not load (setlist {setlist}, slot {slot_label(slot)})"
    )


def apply_imported_pgp(device, midi, pgp: dict, setlist: int, slot: int) -> dict:
    """Write a .pgp chain onto one slot and save it there.

    Recalls the slot first, so the DSP and fixed-block checks compare the
    file with the preset being replaced. The slot is saved only after the
    pedal reads the file's models back. `preset` in the result is the
    readback; callers that emit JSON should drop it.
    """
    from podgoai.preset.editor import require_importable_models
    try:
        require_importable_models(pgp)
    except ValueError as exc:
        raise ControlError(str(exc)) from exc
    editor, warnings = PresetEditor.from_pgp(pgp)
    meta = pgp.get("data", {}).get("meta", {})
    name = meta.get("name") or "Imported"
    state = device.active_state()
    from podgoai.tone.clone import validate_new_preset_name
    validate_new_preset_name(name,state.name)
    if state.setlist != setlist or state.slot != slot:
        _recall_for_import(device, midi, setlist, slot)
    dsp.assert_safe_edit(device.active_preset(), editor.preset)
    if not device.write_chain_blob(editor.to_blob()):
        raise ControlError("pedal rejected the imported chain")
    readback = device.active_preset()
    if chain_model_ids(readback) != chain_model_ids(editor.preset):
        try:
            _recall_for_import(device, midi, setlist, slot)
        except ControlError:
            log.warning("could not recall slot %s after a bad import readback", slot)
        raise ControlError(
            "the pedal did not keep the imported chain, so the slot was not saved"
        )
    if not device.save_preset(setlist, slot, name):
        raise ControlError("pedal rejected saving the imported preset")
    return {
        "ok": True,
        "name": name,
        "setlist": setlist,
        "slot": slot,
        "slot_label": slot_label(slot),
        "saved": True,
        "warnings": warnings,
        "preset": readback,
    }

__all__ = [name for name in globals() if not name.startswith("__")]

"""Conservative DSP budget estimates from a local optional table.

The estimate is not a device meter and must not override the independent
supported-write limits below. When a model or its local load value is
unknown, the write path treats its estimated load as over budget and refuses
to introduce a model that has no load entry.
"""

from __future__ import annotations

import json
from functools import lru_cache

from . import catalog
from .local_data import device_data_path

DISPLAY_SCALE = 1.7
#: Exclusive ceiling. ``raw * DISPLAY_SCALE`` must stay below this.
DISPLAY_LIMIT = 101.0
# Supported write envelope, independent of the estimated DSP budget.
# v2.01 live probes: four light Tube Drives load; adding a fifth can clear
# the chain even at an estimated 51%. Removing Amp/Cab is not extra FX capacity.
EFFECT_BLOCK_LIMIT = 4
#: Raw load reserved for the amp (reference: HD2_PreampDelSol300).
AMP_BASELINE = 4.5

@lru_cache(maxsize=1)
def loads() -> dict[str, float]:
    """Locally supplied raw DSP load keyed by symbolic model id."""
    path = device_data_path("dsp_load.json")
    if not path.is_file():
        return {}
    return {
        name: float(value)
        for name, value in json.loads(path.read_text(encoding="utf-8")).items()
    }


def over_budget(raw: float) -> bool:
    """True when POD Go Edit would gray the model out."""
    return raw * DISPLAY_SCALE >= DISPLAY_LIMIT


def _stock_cab(name: str, info: catalog.ModelInfo) -> bool:
    if info.category != "Cab":
        return False
    if name.startswith("HD2_CabMicIr") or name.startswith("HD2_ImpulseResponse"):
        return False
    return info.subcategory != "Impulse Response"


def variable_load(model_name: str | None) -> float:
    """Load that counts against the selectable-model budget.

    Reserved blocks contribute 0. An unknown model contributes more than the
    ceiling so it cannot be added by accident.
    """
    if not model_name:
        return 0.0
    info = catalog.model_info(model_name)
    if info is None:
        return DISPLAY_LIMIT
    raw = loads().get(model_name)
    if raw is None:
        return DISPLAY_LIMIT
    if info.category in {"Wah", "Vol", "Send/Return"}:
        return 0.0
    if catalog.eq_kind(model_name) == "preset":
        return 0.0
    if _stock_cab(model_name, info):
        return 0.0
    if info.category == "Amp":
        return max(0.0, raw - AMP_BASELINE)
    return raw


def load_unknown(model_name: str | None) -> bool:
    """True when no local DSP estimate exists for this model."""
    return bool(model_name) and (
        catalog.model_info(model_name) is None or loads().get(model_name) is None
    )


def _model_name(block) -> str | None:
    if block is None:
        return None
    found = catalog.lookup(block.model_id)
    return found.name if found else None


def preset_variable_load(preset) -> float:
    """Variable DSP of a preset. Bypassed blocks are included."""
    return sum(variable_load(_model_name(block)) for block in preset.chain)


def _replaced_load(preset, slot: int, model_name: str | None) -> float:
    total = 0.0
    for index, block in enumerate(preset.chain):
        name = model_name if index == slot else _model_name(block)
        total += variable_load(name)
    return total


def _is_effect(model_name: str | None) -> bool:
    return bool(model_name and catalog.display_category(model_name) in catalog.swap_group(None)
                and catalog.eq_kind(model_name) != "preset")


def effect_count(preset) -> int:
    """User effects, excluding the dedicated Amp/Cab/EQ/Wah/Vol/Loop blocks."""
    return sum(_is_effect(_model_name(block)) for block in preset.chain)


def _proposed_effect_count(preset, slot: int, model_name: str | None) -> int:
    return (effect_count(preset) - int(_is_effect(_model_name(preset.chain[slot])))
            + int(_is_effect(model_name)))


def _require_effect_capacity(count: int) -> None:
    if count > EFFECT_BLOCK_LIMIT:
        raise ValueError(
            f"This write path supports at most {EFFECT_BLOCK_LIMIT} effects blocks; "
            f"the proposed chain has {count}. Removing Amp/Cab does not make "
            "additional effects slots safe, even when the estimated DSP fits."
        )


def fixed_replacement_blocked(preset, slot: int, model_name: str) -> bool:
    """True when this model cannot replace the block in the slot.

    A same-category change uses the normal ceiling. Putting a different
    block in the amp or cab slot is judged after that amp or cab is gone.
    """
    if slot < 0 or slot >= len(preset.chain):
        return True
    if _proposed_effect_count(preset, slot, model_name) > EFFECT_BLOCK_LIMIT:
        return True
    current = _model_name(preset.chain[slot])
    if (
        not current
        or not catalog.is_trick_block(current)
        or catalog.is_normal_swap(current, model_name)
    ):
        return model_blocked(preset, slot, model_name)
    if load_unknown(model_name):
        return True
    removed = preset_variable_load(preset) - variable_load(current)
    projected = removed + variable_load(model_name)
    return over_budget(projected) and projected > removed


def model_blocked(preset, slot: int, model_name: str) -> bool:
    """True when choosing this model would go past the editor's ceiling."""
    if slot < 0 or slot >= len(preset.chain):
        return True
    if _proposed_effect_count(preset, slot, model_name) > EFFECT_BLOCK_LIMIT:
        return True
    current = _model_name(preset.chain[slot])
    if current == model_name:
        return False
    if load_unknown(model_name):
        return True
    new_load = _replaced_load(preset, slot, model_name)
    old_load = preset_variable_load(preset)
    return over_budget(new_load) and new_load > old_load


def require_model(preset, slot: int, model_name: str) -> None:
    """Raise when POD Go Edit would leave this model unavailable."""
    if 0 <= slot < len(preset.chain):
        _require_effect_capacity(_proposed_effect_count(preset, slot, model_name))
        if load_unknown(model_name) and _model_name(preset.chain[slot]) != model_name:
            raise ValueError(
                f"No DSP estimate for {model_name} in the local dsp_load.json."
            )
    if model_blocked(preset, slot, model_name):
        info = catalog.model_info(model_name)
        label = (info.display_name if info and info.display_name else model_name)
        raise ValueError(
            f"Not enough DSP for {label}. "
            "POD Go Edit leaves this model unavailable."
        )


def _tags(preset) -> list[str]:
    tags: list[str] = []
    for block in preset.chain:
        if block is None:
            continue
        name = _model_name(block)
        if name is None:
            tags.append(f"unknown:{block.model_id}")
            continue
        if catalog.eq_kind(name) == "preset":
            tags.append("preset-eq")
            continue
        tags.append(catalog.display_category(name) or f"unknown:{name}")
    return tags


def _tally(tags: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tag in tags:
        counts[tag] = counts.get(tag, 0) + 1
    return counts


def assert_safe_edit(current, proposed) -> None:
    """Refuse a chain edit the pedal must not receive.

    The row stays 10 slots. Amp, cab, wah, volume, send/return, and the
    preset EQ may be removed, and there is still only one of each. Anything
    added on top has to stay inside the same DSP ceiling as POD Go Edit.
    """
    if len(proposed.chain) != len(current.chain) or len(proposed.chain) != 10:
        raise ValueError(
            "The preset has to keep its 10 slots. "
            f"This edit has {len(proposed.chain)}."
        )
    _require_effect_capacity(effect_count(proposed))
    current_counts = _tally(_tags(current))
    proposed_counts = _tally(_tags(proposed))
    for key in set(current_counts) | set(proposed_counts):
        if key in {"Amp", "Cab", "Wah", "Vol", "Send/Return", "preset-eq"}:
            if proposed_counts.get(key, 0) > 1:
                label = "preset EQ" if key == "preset-eq" else {
                    "Vol": "volume",
                    "Send/Return": "send/return",
                }.get(key, key.lower())
                raise ValueError(f"A preset can only have one {label}.")
            continue
        if key in catalog.swap_group(None):
            continue
        if proposed_counts.get(key, 0) != current_counts.get(key, 0):
            raise ValueError(
                "This edit changes a block that has to stay put. "
                f"The {key} block changed."
            )
    present = _tally([n for n in map(_model_name, current.chain) if n])
    for name, count in _tally([n for n in map(_model_name, proposed.chain) if n]).items():
        if count > present.get(name, 0) and load_unknown(name):
            raise ValueError(f"No DSP estimate for {name} in the local dsp_load.json.")
    new_load = preset_variable_load(proposed)
    old_load = preset_variable_load(current)
    if over_budget(new_load) and new_load > old_load:
        raise ValueError(
            "This edit goes past the DSP limit POD Go Edit enforces."
        )

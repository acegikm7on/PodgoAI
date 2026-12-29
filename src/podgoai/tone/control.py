"""Headless control of a connected POD Go.

``PodGoControl`` is the tone facade. Connection, presets, the chain,
snapshots, and global settings are the sibling modules. The GUI, the CLI,
and the MCP server all call this class.
"""

from podgoai.tone.chain import ChainOps
from podgoai.tone.common import (
    ControlError,
    _block_view,
    _sync_note_value,
    apply_imported_pgp,
    chain_model_ids,
    describe_preset,
    parse_chain_slot,
    parse_color,
    parse_setlist,
    parse_slot,
    parse_value,
    resolve_model,
    search_models,
    slot_label,
)
from podgoai.tone.globals import GlobalOps
from podgoai.tone.presets import PresetOps
from podgoai.tone.session import ToneSession
from podgoai.tone.snapshot import SnapshotOps

__all__ = [
    "ControlError",
    "PodGoControl",
    "apply_imported_pgp",
    "chain_model_ids",
    "describe_preset",
    "parse_chain_slot",
    "parse_color",
    "parse_setlist",
    "parse_slot",
    "parse_value",
    "resolve_model",
    "search_models",
    "slot_label",
]


class PodGoControl(PresetOps, ChainOps, SnapshotOps, GlobalOps, ToneSession):
    """One USB session. Close it before opening POD Go Edit."""

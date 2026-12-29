"""Global EQ, tempo, and the impulse-response library."""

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
from podgoai.pedal.usb_transport import TransportError

log = logging.getLogger(__name__)

RECALL_SETTLE_S = 0.3
RECALL_RETRIES = 4
from podgoai.tone.common import *  # noqa: F401,F403

class GlobalOps:
    def set_global_eq(
        self,
        enabled: bool | None = None,
        low_peak_gain: float | None = None,
        reset: bool = False,
        *,
        low_peak_freq: float | None = None,
        low_peak_q: float | None = None,
        mid_gain: float | None = None,
        low_cut_freq: float | None = None,
        high_cut_freq: float | None = None,
    ) -> dict:
        """Global EQ. Confirmed parameters only.

        reset sends opcode 77 and returns the flat array the pedal reports.
        """
        fields = (
            ("enabled", enabled, GLOBAL_EQ_ENABLE, "Global EQ enable"),
            ("low_peak_freq", low_peak_freq, GLOBAL_EQ_LOW_PEAK_FREQ, "Low Peak frequency"),
            ("low_peak_q", low_peak_q, GLOBAL_EQ_LOW_PEAK_Q, "Low Peak Q"),
            ("low_peak_gain", low_peak_gain, GLOBAL_EQ_LOW_PEAK_GAIN, "Low Peak gain"),
            ("mid_gain", mid_gain, GLOBAL_EQ_MID_GAIN, "Mid gain"),
            ("low_cut_freq", low_cut_freq, GLOBAL_EQ_LOW_CUT_FREQ, "Low Cut frequency"),
            ("high_cut_freq", high_cut_freq, GLOBAL_EQ_HIGH_CUT_FREQ, "High Cut frequency"),
        )
        result: dict = {"ok": True}
        if reset:
            state = self.device.reset_global_eq()
            if state is None:
                raise ControlError("pedal rejected the Global EQ reset")
            result["reset"] = state
        sent = False
        for key, value, param_id, label in fields:
            if value is None:
                continue
            sent = True
            wire = bool(value) if key == "enabled" else float(value)
            if not self.device.set_global_eq_param(param_id, wire):
                raise ControlError(f"pedal rejected the {label}")
            result[key] = wire
        if not reset and not sent:
            raise ControlError("pass a Global EQ value or --reset")
        return result
    def set_tempo(self, bpm: float) -> dict:
        """Set the tempo in BPM. Opcode 25, parameter 16."""
        if not self.device.set_tempo(float(bpm)):
            raise ControlError("pedal rejected the tempo")
        return {"ok": True, "bpm": float(bpm)}
    def list_irs(self) -> dict:
        """Read the IR library. slot is the 1-based librarian number."""
        rows = self.device.list_irs()
        if rows is None:
            raise ControlError("pedal rejected the IR list")
        return {"ok": True, "irs": rows}
    def clear_ir(self, slot: int) -> dict:
        """Delete the IR in librarian slot 1-128. Slot 1 is index 0 on the wire."""
        if not self.device.clear_ir(int(slot)):
            raise ControlError("pedal rejected the IR clear")
        return {"ok": True, "slot": int(slot)}

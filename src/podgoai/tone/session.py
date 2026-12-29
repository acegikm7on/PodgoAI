"""USB session open, close, and the reads the other tone areas share."""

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

class ToneSession:
    def __init__(self) -> None:
        self.device = PodGo()
        self.midi: MidiOut | None = None
        self._snapshot_clip: dict | None = None
    @property
    def connected(self) -> bool:
        return self.device.connected
    def open(self, bus: int | None = None, address: int | None = None) -> dict:
        info = self.device.connect(bus, address)
        self.device.write_connect()
        try:
            self.midi = MidiOut()
        except MidiError as exc:
            self.midi = None
            log.warning("MIDI unavailable: %s", exc)
        log.info("Opened %s", info)
        return {
            "ok": True,
            "device": str(info),
            "midi": self.midi.port if self.midi else None,
        }
    def close(self) -> None:
        if self.midi is not None:
            self.midi.close()
            self.midi = None
        self.device.disconnect()
    def __enter__(self) -> "PodGoControl":
        self.open()
        return self
    def __exit__(self, *exc) -> None:
        self.close()
    def status(self) -> dict:
        state = self.device.active_state()
        preset = self.device.active_preset()
        view = describe_preset(preset, state.setlist, state.slot, state.name)
        view["device"] = str(self.device.info) if self.device.info else None
        view["midi"] = self.midi.port if self.midi else None
        return view
    def _editor_for_active(self) -> PresetEditor:
        return PresetEditor(self.device.active_preset())
    def _write_editor(self, editor: PresetEditor) -> Preset:
        if not self.device.write_chain_blob(editor.to_blob()):
            raise ControlError("pedal rejected the chain write")
        return self.device.active_preset()
    def _require_midi(self) -> MidiOut:
        if self.midi is None:
            raise ControlError("POD Go MIDI port is not available")
        return self.midi
    def _wait_for_slot(self, setlist: int, slot: int):
        state = None
        for _ in range(RECALL_RETRIES):
            time.sleep(RECALL_SETTLE_S)
            state = self.device.active_state()
            if state.setlist == setlist and state.slot == slot:
                return state
        return None
    def _read_param(self, where: str | int, index: int):
        preset = self.device.active_preset()
        editor = PresetEditor(preset)
        if isinstance(where, str):
            return editor.io_values(where)[index]
        return preset.chain[where].params[index]
    def midi_footswitch(self, fs: int, on: bool = True) -> dict:
        self._require_midi().footswitch(fs, on=on)
        return {"ok": True, "footswitch": fs, "on": on}
    def midi_tap(self) -> dict:
        self._require_midi().tap_tempo()
        return {"ok": True, "tap": True}
    def midi_cc(self, cc: int, value: int) -> dict:
        if not 0 <= cc <= 127 or not 0 <= value <= 127:
            raise ControlError("CC number and value must be 0-127")
        self._require_midi().control_change(cc, value)
        return {"ok": True, "cc": cc, "value": value}

"""High-level API for communicating with the POD Go.

Encapsulates transport + session + preset operations into a simple
interface for the UI and scripts. Designed to grow toward full preset
content reading and writing (Phases 3-4).
"""

from __future__ import annotations

import logging
import os
import time
import zlib

from podgoai.diagnostics import event, operation
from podgoai.preset import l6helix
from . import packets
from podgoai.preset import preset
from podgoai.preset.preset import PresetEntry
from .session import EventSession, Session, SessionError, WriteSession
from .usb_transport import DeviceInfo, TransportError, UsbTransport, failure_kind

log = logging.getLogger(__name__)

#: Is the object 14 checksum formula CONFIRMED live?
#:
#: Object 14 carries a u32 per slot (the stored content "seal"). To
#: detect edited we compare that seal with the active blob's (object 22).
#: The problem is that we DON'T know what algorithm/region the pedal uses
#: for that u32: offline, `zlib.crc32` over the object 22 blob (raw,
#: body-only, reconstructed with build_blob) does NOT match ANY of the 120
#: non-empty slots in a development capture. In other words, crc32-over-blob is RULED OUT as the object 14
#: formula.
#:
#: While this is False, `active_preset_is_edited` does NOT risk a false
#: positive: it returns False (never shows a spurious "●") and logs that
#: detection is pending RE on live. The day the pedal capture reveals the
#: real formula (algorithm/seed/region), `_blob_crc_for_obj14` is adjusted
#: and this constant is set to True to enable the comparison.
_OBJ14_CRC_CONFIRMED = False

_tx_counter = 1000


#: Global EQ parameter ids confirmed by a live write (opcode 25).
GLOBAL_EQ_LOW_PEAK_FREQ = 190
GLOBAL_EQ_LOW_PEAK_Q = 191
GLOBAL_EQ_LOW_PEAK_GAIN = 192
GLOBAL_EQ_MID_GAIN = 195
GLOBAL_EQ_LOW_CUT_FREQ = 199
GLOBAL_EQ_HIGH_CUT_FREQ = 200
GLOBAL_EQ_ENABLE = 203
#: Tempo in BPM. Same opcode as Global EQ, different parameter.
TEMPO_BPM = 16


def _write_tx_id() -> int:
    global _tx_counter
    _tx_counter += 1
    return _tx_counter


def _cstr(value) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return str(value).split("\x00", 1)[0]


def parse_ir_entries(body: dict) -> list[dict]:
    """IR rows from an opcode 13 ACK. Field 104 inside each row is the hash."""
    raw = body.get(104) or []
    if not isinstance(raw, list):
        return []
    entries = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        index = int(item.get(112, 0))
        entries.append({
            "index": index,
            "slot": index + 1,
            "name": _cstr(item.get(109, "")),
            "hash": _cstr(item.get(104, "")),
        })
    return entries


def _write_ok(resp: bytes) -> bool:
    body = packets.decode_open_body(resp)
    if isinstance(body, dict):
        return body.get(103) == 0
    return False


def _blob_crc_for_obj14(active_blob: bytes) -> int:
    """Active blob seal in the object 14 format (HYPOTHESIS, not confirmed).

    Currently implements ``zlib.crc32`` over the raw object 22 blob.
    WARNING: this formula is RULED OUT offline (does not match
    any slot in a development capture); kept as the single point to
    fix when the live pedal capture reveals the real algorithm/seed/region.
    Only used when `_OBJ14_CRC_CONFIRMED` is True.
    """
    return zlib.crc32(active_blob) & 0xFFFFFFFF


def _crc_says_edited(active_blob: bytes, stored_crc: int) -> bool:
    """PURE comparison helper: does the active blob seal differ from the stored one?

    Isolated from USB so it can be tested directly. Only reliable when
    `_OBJ14_CRC_CONFIRMED` is True (see `_blob_crc_for_obj14`).
    """
    return _blob_crc_for_obj14(active_blob) != stored_crc


def _chain_write_ok(resp: bytes) -> bool:
    """Chain write status (op 21).

    Unlike set_param/save (echo ``103: 0``), the chain dump the pedal
    applies responds ``{102: tx, 103: 1, 104: None}`` (validated against
    change-pedal-order-from-app.pcapng and live: the reorder applies and
    the echo carries ``103: 1``). We accept 0 or 1 as applied; anything
    else is a failure.
    """
    body = packets.decode_open_body(resp)
    if isinstance(body, dict):
        return body.get(103) in (0, 1)
    return False


class PodGo:
    """Connected POD Go device with application session open."""

    def __init__(self) -> None:
        self._transport = UsbTransport()
        self._session: Session | None = None
        self._write_session: WriteSession | None = None
        self._event_session: EventSession | None = None
        self._info: DeviceInfo | None = None
        self._read_since_write = False
        self._write_reason = "first_write"

    def _require_fresh_write(self, reason: str = "after_read") -> None:
        self._read_since_write = True
        self._write_reason = reason

    @property
    def info(self) -> DeviceInfo | None:
        return self._info

    @property
    def connected(self) -> bool:
        return self._session is not None and self._session.is_open

    def connect(
        self, bus: int | None = None, address: int | None = None
    ) -> DeviceInfo:
        """Open USB and execute the handshake. Returns the pedal identity.

        bus and address select one pedal when more than one is plugged in.
        """
        if self.connected:
            self.disconnect()
        self._info = None
        try:
            self._info = self._transport.open(bus=bus, address=address)
            self._session = Session(self._transport)
            try:
                self._session.handshake()
            except Exception:
                try:
                    self.disconnect()
                except Exception:
                    log.exception("USB cleanup failed after session handshake error")
                raise
        except (TransportError, SessionError, OSError) as exc:
            log.error(
                "USB connect failed pid=%s kind=%s: %s",
                os.getpid(), failure_kind(exc), exc,
            )
            from podgoai.pedal.reconnect_prompt import offer_replug
            offer_replug(exc)
            raise
        log.info("Connected to %s", self._info)
        return self._info

    def list_setlists(self) -> list[str]:
        """Names of the pedal setlists (e.g. ["Factory", "User"])."""
        self._require_session()
        self._require_fresh_write()
        return preset.read_setlists(self._session)

    def list_presets(self, setlist: int = 0) -> list[PresetEntry]:
        """Read and return the 128 presets of the given setlist (0=Factory, 1=User)."""
        self._require_session()
        self._require_fresh_write()
        stream = preset.stream_presets(self._session, setlist=setlist)
        return preset.parse_preset_list(stream.raw)

    def active_state(self) -> preset.ActiveState:
        """Setlist/slot/name of the active preset (object 23)."""
        self._require_session()
        self._require_fresh_write()
        return preset.read_active_state(self._session)

    def active_preset(self) -> l6helix.Preset:
        """Full content of the active preset (object 22, l6-helix)."""
        self._require_session()
        self._require_fresh_write()
        with operation("active_preset", channel="read"):
            result = preset.read_active_preset(self._session)
            snapshot = getattr(result, "current_snapshot", None)
            if type(snapshot) is int:
                event("preset_read", snapshot=snapshot)
            return result

    def active_preset_is_edited(self) -> bool:
        """Is the active preset edited-unsaved (the pedal's "●")?

        DETECTION BY COMPARISON, encapsulated here to avoid leaking logic to
        the UI (spec 06, Task 1). The architecturally correct path is object
        14 (per-slot fingerprint): compare the stored seal of the active slot
        with the active blob's seal (object 22). We CANNOT compare blob vs
        stored blob because there is no vendor object that reads the complete
        blob of a STORED slot without recall (recall would reset the "●"
        state). That's why
        object 14 is the comparison path, not `l6helix.blobs_equal_normalized`
        (that stays as a primitive prepared for the day a slot read exists).

        BEING HONEST — the object 14 formula is NOT confirmed:
        `zlib.crc32` over the object 22 blob does not match any slot in the
        captures. While
        `_OBJ14_CRC_CONFIRMED` is False this method does NOT risk a false
        positive: it always returns False (never shows a spurious "●") and
        logs a message. The crc-vs-object-14 comparison is implemented but
        GATED behind that constant; the day the live capture reveals the
        algorithm, `_blob_crc_for_obj14` is adjusted and the constant set
        to True.

        Does not change the pedal's active preset (does NOT call change_preset).
        Same pattern as specs 03/05: API ready, wiring marked pending.
        """
        session = self._require_session()
        self._require_fresh_write()
        if not _OBJ14_CRC_CONFIRMED:
            # Without the confirmed object 14 formula, any crc comparison
            # would yield confidently wrong false positives (Finding A).
            # Conservative: treat as NOT edited (never a spurious "●") without
            # spending USB reads.
            log.info(
                "active_preset_is_edited: detection pending live RE of the "
                "object 14 formula (Finding A); returning conservative False"
            )
            return False
        state = preset.read_active_state(session)
        checksums = preset.read_slot_checksums(session, setlist=state.setlist)
        active_blob = l6helix.extract_blob(
            preset.read_object(session, preset.OBJ_ACTIVE_PRESET)
        )
        stored = checksums.get(state.slot)
        if stored is None:
            # Slot without seal in the table: cannot compare (and there is no
            # stored blob read without recall). Conservative: not edited.
            log.info(
                "active_preset_is_edited: slot %d has no seal in object 14; "
                "returning conservative False",
                state.slot,
            )
            return False
        return _crc_says_edited(active_blob, stored)

    def disconnect(self) -> None:
        self._write_session = None
        self._event_session = None
        try:
            self._transport.close()
        finally:
            self._session = None
            self._info = None
            self._read_since_write = False
            self._write_reason = "first_write"

    def open_event_channel(self) -> None:
        """Open the pedal event channel (Spec 04 live sync).

        After this, `poll_event()` receives notifications the pedal emits
        when the user touches it. Best-effort: if it fails, live sync is
        disabled but the rest of the app keeps working.
        """
        self._require_session()
        session = EventSession(self._transport)
        session.handshake()
        self._event_session = session

    notification_revision = 0

    def poll_event(self) -> list[bytes]:
        """Poll the event channel once (used by NotificationReader).

        Acquires the transport lock non-blocking to avoid stepping on a
        Worker in progress; returns the raw frames of pending events
        (empty list if none, lock busy, or channel closed).
        """
        session = self._event_session
        if session is None:
            return []
        lock = self._transport.lock
        if not lock.acquire(blocking=False):
            return []
        try:
            frames = session.poll()
            if frames:
                self.notification_revision += 1
            return frames
        finally:
            lock.release()

    def _require_session(self) -> Session:
        if not self.connected:
            raise RuntimeError("Not connected; call connect() first")
        return self._session  # type: ignore[return-value]

    def write_connect(self) -> None:
        """Open the write channel (src=0x1080, dst=0x03ED) with its handshake."""
        self._require_session()
        self._write_session = WriteSession(self._transport)
        self._write_session.init_reason = self._write_reason
        try:
            self._write_session.handshake()
        except (TransportError, SessionError, OSError) as exc:
            log.error(
                "USB write channel failed pid=%s kind=%s: %s",
                os.getpid(), failure_kind(exc), exc,
            )
            from podgoai.pedal.reconnect_prompt import offer_replug
            offer_replug(exc)
            raise
        self._read_since_write = False
        self._write_reason = "explicit_reconnect"
        log.info("Write channel opened (src=0x1080, dst=0x03ED)")

    def change_preset(self, setlist: int, slot: int) -> bool:
        """Switch to another preset. Uses the read channel (src=0x1001→0x03EF).

        A timed-out request has an uncertain outcome. Read the active slot
        before retrying; never repeat a recall when the first request applied.
        """
        last_exc: Exception | None = None
        for attempt in range(2):
            session = self._require_session()
            seq = session.advance_seq()
            pkt = packets.build_vendor_open(
                packets.OPEN_PRESETS,
                {102: _write_tx_id(), 100: 1, 101: {107: setlist, 101: slot}},
                seq=seq,
            )
            try:
                session.transport.request(pkt)
                return True
            except (TransportError, OSError) as exc:
                last_exc = exc
                log.warning(
                    "change_preset: error (setlist=%d slot=%d attempt=%d): %s",
                    setlist, slot, attempt + 1, exc,
                )
                try:
                    observed = self.active_state()
                except (TransportError, SessionError, OSError) as read_exc:
                    raise TransportError(
                        "preset recall outcome uncertain; active-state readback "
                        f"failed, so no USB retry was sent: {read_exc}"
                    ) from read_exc
                if observed.setlist == setlist and observed.slot == slot:
                    log.info(
                        "change_preset: target verified after timed-out request "
                        "(setlist=%d slot=%d)",
                        setlist, slot,
                    )
                    return True
                if attempt == 1:
                    log.warning(
                        "change_preset: target not active after %d attempts "
                        "(observed setlist=%d slot=%d)",
                        attempt + 1, observed.setlist, observed.slot,
                    )
                    return False
                log.info(
                    "change_preset: readback confirms target is not active; "
                    "one retry is safe (observed setlist=%d slot=%d)",
                    observed.setlist, observed.slot,
                )
        log.warning("change_preset gave up after USB retries: %s", last_exc)
        return False

    def set_snapshot(self, idx: int) -> bool:
        """Select a snapshot and refresh the buffer, as captured from POD Go Edit."""
        with operation("set_snapshot", snapshot=idx if type(idx) is int else None):
            return self._set_snapshot(idx)

    def _set_snapshot(self, idx: int) -> bool:
        self.last_write_outcome = None
        stage = "selection"
        txn = None
        try:
            ws = self._require_write_session()
            txn = _write_tx_id()
            resp = ws.send_write({102: txn, 100: 88, 101: {92: idx}})
            if not _write_ok(resp):
                event("rejected", stage=stage, txn=txn, opcode=88)
                return False
            stage = "buffer_refresh"
            txn = _write_tx_id()
            refreshed = ws.send_write({102: txn, 100: 22, 101: None})
            if not _write_ok(refreshed):
                raise TransportError("snapshot selected, but buffer refresh was not acknowledged")
        except TransportError as exc:
            # Never resend a selection whose outcome is unknown. Read raw device
            # state, not a locally projected selected-snapshot view.
            if stage == "selection" and "outcome uncertain" not in str(exc):
                raise
            with operation("snapshot_readback", stage=stage, txn=txn,
                           opcode=88 if stage == "selection" else 22):
                try:
                    verified = self.active_preset().current_snapshot == idx
                except Exception:
                    verified = False
                    event("readback_failed")
                else:
                    event("verified" if verified else "mismatch")
            self.last_write_outcome = {"operation": "set_snapshot", "stage": stage,
                "readback_verified": verified, "refresh_acknowledged": False,
                "error": str(exc)}
            log.warning("snapshot recovery: %s", self.last_write_outcome)
            if not verified:
                raise
        return True

    def set_input_source(self, value: int, block_index: int = 0) -> bool:
        """Select the input block source.

        Opcode 42, ``{101: {98: block, 51: value}}``. Guitar is 1 and
        USB 3/4 is 4 (podgo-input.pcap). The write session supplies the
        sequence, cursor, and transaction id; the captured 40-byte frame
        is not replayed.
        """
        for attempt in range(2):
            ws = self._require_write_session()
            resp = ws.send_write(
                {102: _write_tx_id(), 100: 42,
                 101: {98: block_index, 51: int(value)}}
            )
            ok = _write_ok(resp)
            if ok:
                log.info("set_input_source(blk=%d, value=%d) → True", block_index, value)
                return True
            log.warning(
                "set_input_source(blk=%d, value=%d) → attempt %d failed",
                block_index, value, attempt + 1,
            )
            self._require_fresh_write("retry")
        log.info("set_input_source(blk=%d, value=%d) → False", block_index, value)
        return False

    def set_param_once(self, block_index: int, param_idx: int, value: float | int | bool) -> bool:
        """Single scalar ACK for a locked live session; caller owns final readback.

        No replay on uncertainty. Symbols/indices must be resolved from a fresh
        preset by the owning controller; assigned snapshot knobs use normal API.
        """
        ws=self._require_write_session()
        response=ws.send_write({102:_write_tx_id(),100:30,
            101:{98:block_index,29:True,26:0,28:param_idx,119:value}})
        return _write_ok(response)

    def set_param(self, block_index: int, param_idx: int, value: float | int | bool) -> bool:
        """Set a parameter (continuous float, discrete int, or bool).

        block_index is the on-wire index (k101.98) = RAW index in DSP_CHAIN
        (input=0); see editor.block_index. param_idx travels in key 28 (key 26
        is constant 0): verified against the pedal — putting param_idx in key 26
        makes the device ACK with status 255 and NOT apply anything except
        param 0 (where both keys are 0 and the error goes unnoticed).

        If it fails, reconnects the write session and retries once.
        """
        for attempt in range(2):
            try:
                ws = self._require_write_session()
                resp = ws.send_write(
                    {102: _write_tx_id(), 100: 30,
                     101: {98: block_index, 29: True, 26: 0, 28: param_idx, 119: value}}
                )
                ok = _write_ok(resp)
                if ok:
                    log.info("set_param(blk=%d, idx=%d, val=%r) → True", block_index, param_idx, value)
                    return True
                log.warning("set_param(blk=%d, idx=%d, val=%r) → attempt %d failed",
                            block_index, param_idx, value, attempt + 1)
            except TransportError as exc:
                log.warning("set_param(blk=%d, idx=%d, val=%r) → transport error %s on attempt %d",
                            block_index, param_idx, value, exc, attempt + 1)
                try:
                    self._transport.drain(20)
                except Exception:
                    pass
            self._require_fresh_write("retry")
        log.info("set_param(blk=%d, idx=%d, val=%r) → False (after retry)", block_index, param_idx, value)
        return False

    def _send_write(self, opcode: int, inner: dict) -> dict | None:
        """Send one write-channel command. Returns the ACK body on status 0."""
        for attempt in range(2):
            try:
                ws = self._require_write_session()
                resp = ws.send_write(
                    {102: _write_tx_id(), 100: opcode, 101: inner}
                )
                body = packets.decode_open_body(resp)
                if isinstance(body, dict) and body.get(103) == 0:
                    return body
                log.warning("write op %s attempt %d failed", opcode, attempt + 1)
            except TransportError as exc:
                log.warning("write op %s transport error %s on attempt %d", opcode, exc, attempt + 1)
                try:
                    self._transport.drain(20)
                except Exception:
                    pass
            self._require_fresh_write("retry")
        return None

    def set_block_enabled(self, block_index: int, enabled: bool) -> bool:
        """Turn one block on or bypass it. Opcode 41, field 59 is absolute."""
        body = self._send_write(41, {98: block_index, 59: bool(enabled)})
        log.info(
            "set_block_enabled(blk=%d, enabled=%s) → %s",
            block_index, enabled, body is not None,
        )
        return body is not None

    def set_block_enabled_once(self, block_index: int, enabled: bool) -> bool:
        """One absolute opcode 41 attempt for batch operations; never resend.

        Caller reads actual state after a rejected/uncertain result before deciding
        what to do next. The ordinary single-block API retains its legacy policy.
        """
        ws = self._require_write_session()
        resp = ws.send_write({102: _write_tx_id(), 100: 41,
                              101: {98: block_index, 59: bool(enabled)}})
        ok = _write_ok(resp)
        log.info("set_block_enabled_once(blk=%d, enabled=%s) acknowledged=%s",
                 block_index, enabled, ok)
        return ok

    def set_snapshot_bypass_mode(self, block_index: int, follows: bool) -> bool:
        """Set Snapshot Bypass using native op 102, never a chain dump.

        POD Go Edit EQ capture: false/true in field 59, ACK 103=0,
        then event 51 with the same block index and boolean.
        """
        if type(follows) is not bool:
            raise ValueError("follows must be a boolean")
        return self._send_write(102, {98: block_index, 59: follows}) is not None

    def set_controller_assign(
        self, block_index: int, param_idx: int, controller: int
    ) -> bool:
        """Assign a knob controller. Opcode 37.

        ``controller`` is 0 to clear, 1 EXP 1, 2 EXP 2, 3–10 FS1–FS8,
        11 Snapshots. The same number on another parameter stacks.
        """
        if not 0 <= int(controller) <= 11:
            raise ValueError(f"controller number out of range: {controller}")
        body = self._send_write(37, {
            98: block_index,
            29: True,
            26: 0,
            28: param_idx,
            74: int(controller),
            71: 0,
        })
        log.info(
            "set_controller_assign(blk=%d, param=%d, ctl=%d) → %s",
            block_index, param_idx, controller, body is not None,
        )
        return body is not None

    def set_controller_min(
        self, block_index: int, param_idx: int, value: float
    ) -> bool:
        """Controller minimum, opcode 65. ``value`` is a fraction from 0 to 1."""
        return self._send_controller_limit(65, block_index, param_idx, value)

    def set_controller_max(
        self, block_index: int, param_idx: int, value: float
    ) -> bool:
        """Controller maximum, opcode 66. ``value`` is a fraction from 0 to 1."""
        return self._send_controller_limit(66, block_index, param_idx, value)

    def _send_controller_limit(
        self, opcode: int, block_index: int, param_idx: int, value: float
    ) -> bool:
        body = self._send_write(opcode, {
            98: block_index,
            29: True,
            26: 0,
            28: param_idx,
            119: float(value),
        })
        return body is not None

    def set_global_eq_param(self, param_id: int, value) -> bool:
        """Set one Global EQ parameter. Opcode 25, fields 118 and 119.

        Confirmed ids: 190 Low Peak frequency (Hz), 191 Low Peak Q,
        192 Low Peak gain (dB), 195 Mid gain (dB), 199 Low Cut frequency,
        200 High Cut frequency, 203 enable (bool).
        """
        body = self._send_write(25, {118: int(param_id), 119: value})
        return body is not None

    def set_tempo(self, bpm: float) -> bool:
        """Set the tempo. Opcode 25, parameter 16, value in BPM."""
        if bpm <= 0:
            raise ValueError(f"tempo must be positive, got {bpm}")
        body = self._send_write(25, {118: TEMPO_BPM, 119: float(bpm)})
        return body is not None

    def set_bypass_target(self, block_index: int, target: int) -> bool:
        """Assign a block's bypass switch. Opcode 56.

        ``target`` is the group index: 0-7 are FS1-FS8 and 8 is EXP Toe.
        EXP Toe was captured on a volume block.
        """
        if not 0 <= int(target) <= 8:
            raise ValueError(f"bypass target out of range: {target}")
        body = self._send_write(56, {98: block_index, 102: int(target)})
        return body is not None

    def clear_bypass_target(self, block_index: int, target: int) -> bool:
        """Remove a block's bypass switch. Opcode 57, same target field as 56."""
        if not 0 <= int(target) <= 8:
            raise ValueError(f"bypass target out of range: {target}")
        body = self._send_write(57, {98: block_index, 102: int(target)})
        return body is not None

    def reorder_presets(self, setlist: int, src: int, dest: int) -> bool:
        """Insert User preset ``src`` at ``dest`` and shift the slots between.

        Opcode 2 on the read channel rewrites the 128-slot directory. Stable
        ids move with their presets. Every slot in the setlist is eligible.
        """
        if int(setlist) != 1:
            raise ValueError("preset order is changed on the User setlist")
        if src == dest:
            return True
        entries = self.list_presets(setlist)
        ordered = preset.move_preset_entries(entries, int(src), int(dest))
        session = self._require_session()
        session.handshake()
        payload = preset.preset_directory_message(setlist, ordered, _write_tx_id())
        try:
            resp = session.send_open_chunked(payload)
        except (RuntimeError, OSError) as exc:
            log.warning("reorder_presets(%s -> %s) failed: %s", src, dest, exc)
            return False
        ok = _chain_write_ok(resp)
        log.info("reorder_presets(%s -> %s) → %s", src, dest, ok)
        return ok

    def reset_global_eq(self) -> dict | None:
        """Reset Global EQ. Opcode 77 returns the flat state.

        ``values`` is the 13-number array the pedal sends back. Only enable
        (key 63) and Low Peak gain (param 192) are confirmed field by field.
        """
        body = self._send_write(77, {})
        if body is None:
            return None
        result = body.get(104) or {}
        if not isinstance(result, dict):
            return {"enabled": True, "values": []}
        values = result.get(55) or []
        return {"enabled": bool(result.get(63, True)), "values": list(values)}

    def _read_vendor(self, opcode: int, inner: dict) -> dict | None:
        """One command on the read channel (src 0x1001, dst 0x03EF)."""
        session = self._require_session()
        seq = session.advance_seq()
        pkt = packets.build_vendor_open(
            packets.OPEN_PRESETS,
            {102: _write_tx_id(), 100: opcode, 101: inner},
            seq=seq,
        )
        try:
            resp = session.transport.request(pkt)
        except Exception as exc:
            log.warning("read-channel op %s failed: %s", opcode, exc)
            return None
        body = packets.decode_open_body(resp)
        return body if isinstance(body, dict) else None

    def list_irs(self) -> list[dict] | None:
        """IR library. Opcode 13 on the read channel, bracketed by 255 and 254.

        Each entry's ``slot`` is the 1-based librarian number. ``index`` is
        the wire field 112.
        """
        if self._read_vendor(255, {}) is None:
            return None
        body = self._read_vendor(13, {101: 2})
        self._read_vendor(254, {})
        if not isinstance(body, dict) or body.get(103) not in (0, None):
            return None
        return parse_ir_entries(body)

    def clear_ir(self, slot: int) -> bool:
        """Delete one IR. ``slot`` is 1-based, matching the librarian.

        Opcode 15, field 112 is the 0-based index. Slot 1 is left alone when
        the caller passes 2.
        """
        index = int(slot) - 1
        if not 0 <= index <= 127:
            raise ValueError(f"IR slot out of range: {slot}")
        if self._read_vendor(255, {}) is None:
            return False
        body = self._read_vendor(15, {112: index})
        self._read_vendor(254, {})
        return isinstance(body, dict) and body.get(103) == 0

    def set_model(
        self, block_index: int, wire_id: int, no_snapshot_bypass: bool = False
    ) -> bool:
        """Change the model of the block at `block_index` to `wire_id` (#3).

        Vendor packet (op 40), RE from change-pedal-from-app.pcapng:
        ``{100: 40, 101: {98: block_index, 100: {23: no_snapshot_bypass,
        25: wire_id, 26: -1}}}``. The pedal loads the model with its defaults
        and notifies the change (op 49/31 with 79=True) via the event channel.

        Field 23 is always false. True is the flag that clears every slot
        when a chain dump carries it, so this opcode does not send it.

        Retries once with forced reconnect if the ACK fails.
        """
        if no_snapshot_bypass:
            raise ValueError(
                "model field 23 true is not sent; that flag clears the chain"
            )
        self._require_model_change(block_index, wire_id)
        for attempt in range(2):
            ws = self._require_write_session()
            resp = ws.send_write(
                {102: _write_tx_id(), 100: 40,
                 101: {98: block_index,
                       100: {23: False, 25: wire_id, 26: -1}}}
            )
            ok = _write_ok(resp)
            if ok:
                log.info("set_model(blk=%d, wire_id=%d) → True", block_index, wire_id)
                return True
            log.warning("set_model(blk=%d, wire_id=%d) → attempt %d failed",
                        block_index, wire_id, attempt + 1)
            self._require_fresh_write("retry")
        log.warning("set_model(blk=%d, wire_id=%d) → False (after retry)",
                    block_index, wire_id)
        return False

    def _require_model_change(self, block_index: int, wire_id: int) -> None:
        """Refuse a model the editor would gray out, before any USB write."""
        from podgoai.preset.catalog import lookup
        from podgoai.preset.editor import PresetEditor

        preset = self.active_preset()
        editor = PresetEditor(preset)
        slot = editor.slot_from_block_index(block_index)
        info = lookup(wire_id)
        if info is None:
            raise ValueError(f"unknown model id {wire_id}")
        editor.ensure_swap_allowed(slot, info.name)

    def _require_safe_chain(self, blob: bytes) -> None:
        """Refuse a chain dump that breaks the slot row or the DSP ceiling.

        Compared against the preset on the pedal right now, before any
        write. Amp, cab, wah, volume, send/return, and the preset EQ may
        be removed. Adding a model has to stay inside the same budget
        POD Go Edit uses when it dims the list.
        """
        from podgoai.preset.dsp import assert_safe_edit

        assert_safe_edit(self.active_preset(), l6helix.parse_blob(blob))

    @staticmethod
    def _model_ids(preset: l6helix.Preset) -> list[int | None]:
        return [None if block is None else block.model_id for block in preset.chain]

    def _confirm_written_chain(self, blob: bytes) -> bool:
        """The ten model slots on the pedal must match the blob just sent.

        A dump can ACK and still leave every slot empty. Recalling the
        active slot drops that edit buffer and reloads the saved preset.
        """
        try:
            intended = l6helix.parse_blob(blob)
        except Exception:
            log.warning("chain dump could not be parsed for readback")
            return False
        readback = self.active_preset()
        if self._model_ids(readback) == self._model_ids(intended):
            return True
        state = self.active_state()
        log.warning(
            "chain readback lost models; recalling setlist %s slot %s",
            state.setlist,
            state.slot,
        )
        self.change_preset(state.setlist, state.slot)
        for _ in range(4):
            time.sleep(0.3)
            now = self.active_state()
            if now.setlist == state.setlist and now.slot == state.slot:
                break
        return False

    def write_chain_blob(self, blob: bytes, block_index: int | None = None) -> bool:
        """Dump the full chain to the pedal (op 21) — structural editing.

        Rejects the dump, and sends nothing, when the slot count changes,
        a second copy of a fixed block appears, or the result is past the
        DSP ceiling. Moving a block or swapping a model inside a slot is
        allowed when that ceiling still holds.

        Re-serializes the entire preset (``editor.to_blob()``) and pushes it
        fragmented via the write channel, ``{102: tx, 100: 21, 101: {110: blob}}``.
        RE from change-pedal-order-from-app.pcapng. The pedal applies the blob
        and notifies the new state via the event channel.

        The write session CANNOT be reused between dumps: after a chunked
        write the cursor/flow-control is desynced and the device ignores
        the next one without a re-handshake (the first attempt fails and
        only the retry, which reconnects, applies it). That's why we force
        a fresh session before each dump and get it right on the first try.

        Retries once with forced reconnect if the ACK fails anyway.
        """
        self._require_safe_chain(blob)
        self._require_fresh_write("chain_dump")
        for attempt in range(2):
            ws = self._require_write_session()
            self.last_write_outcome = None
            try:
                resp = ws.send_write_chunked(
                    {102: _write_tx_id(), 100: 21, 101: {110: blob}}
                )
            except TransportError as exc:
                if "outcome uncertain" in str(exc) and self._verify_uncertain_blob(blob, exc):
                    return True
                raise
            ok = _chain_write_ok(resp)
            if ok:
                try:
                    self._apply_edit(ws, block_index)
                except TransportError as exc:
                    if self._verify_uncertain_blob(blob, exc):
                        return True
                    raise
                if not self._confirm_written_chain(blob):
                    log.warning("write_chain_blob(%d B) → readback mismatch", len(blob))
                    return False
                log.info("write_chain_blob(%d B) → True", len(blob))
                return True
            log.warning("write_chain_blob(%d B) → attempt %d failed", len(blob), attempt + 1)
            self._require_fresh_write("retry")
        log.warning("write_chain_blob(%d B) → False (after retry)", len(blob))
        return False

    def _verify_uncertain_blob(self, blob: bytes, exc: BaseException) -> bool:
        """Only a complete native-body match can resolve an uncertain import."""
        try:
            verified = self.active_preset().body == l6helix.parse_blob(blob).body
        except Exception:
            verified = False
        self.last_write_outcome = {"operation": "write_chain_blob",
            "readback_verified": verified, "refresh_acknowledged": False, "error": str(exc)}
        log.warning("chain recovery: %s", self.last_write_outcome)
        return verified

    def save_preset(self, setlist: int, slot: int, name: str) -> bool:
        """Send one save command. An uncertain result never triggers another write."""
        self.last_write_outcome = None
        ws = self._require_write_session()
        outcome = {"operation": "save_preset", "setlist": setlist, "slot": slot,
                   "name": name, "acknowledged": False, "storage_verified": False}
        self.last_write_outcome = outcome
        try:
            resp = ws.send_write(
                {102: _write_tx_id(), 100: 71,
                 101: {107: setlist, 108: slot, 109: name + "\x00"}}
            )
            outcome["acknowledged"] = _write_ok(resp)
            return outcome["acknowledged"]
        finally:
            if not outcome["acknowledged"]:
                self._require_fresh_write("save_unacknowledged")

    def _apply_edit(self, ws: WriteSession, block_index: int | None = None) -> None:
        """Post-edit "apply/refresh" that POD Go Edit sends after an edit.

        RE from change-pedal-from-app.pcapng: after set_model (op 40), the
        official app sends op 33 ``{101: {102: block}}`` (refresh the edited
        block), op 23 ``{101: None}`` and op 22 ``{101: None}`` (commit +
        refresh of the buffer). Without this the pedal applies the data but
        does NOT refresh the footswitch/LED until the switch is toggled.
        Best-effort: if these fail, the write is not aborted.
        """
        if block_index is not None:
            try:
                ws.send_write(
                    {102: _write_tx_id(), 100: 33, 101: {102: block_index}}
                )
            except (RuntimeError, OSError) as exc:
                log.warning("_apply_edit op 33 failed: %s", exc)
        for op in (23, 22):
            try:
                ws.send_write({102: _write_tx_id(), 100: op, 101: None})
            except (RuntimeError, OSError) as exc:
                log.warning("_apply_edit op %d failed: %s", op, exc)

    def _require_write_session(self) -> WriteSession:
        if self._write_session is None or self._read_since_write:
            self.write_connect()
        return self._write_session  # type: ignore[return-value]

    def __enter__(self) -> "PodGo":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()

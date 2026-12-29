"""Offline write API tests: verifies packet construction
without needing a pedal."""

import pytest

from podgoai.pedal import packets


def test_change_preset_builds_correct_packet():
    # Read channel: build_vendor_open(OPEN_PRESETS), cmd=1, slot key=101
    pkt = packets.build_vendor_open(
        packets.OPEN_PRESETS,
        {102: 1014, 100: 1, 101: {107: 1, 101: 7}},
        seq=0xab,
    )
    body = packets.decode_open_body(pkt)
    assert body is not None
    assert body[100] == 1
    assert body[101] == {107: 1, 101: 7}
    assert pkt[4] == 0x01 and pkt[5] == 0x10  # src=0x1001


def test_set_snapshot_builds_correct_packet():
    pkt = packets.build_vendor_write(
        {102: 1018, 100: 88, 101: {92: 2}},
        seq=0xe6, cmd=0x04,
    )
    body = packets.decode_open_body(pkt)
    assert body is not None
    assert body[100] == 88
    assert body[101][92] == 2


def test_set_param_builds_correct_packet():
    # param_idx travels in key 28 (verified against pedal); key 26
    # is constant 0. The capture only showed param 0 (both at 0), ambiguous.
    pkt = packets.build_vendor_write(
        {102: 1010, 100: 30, 101: {98: 3, 29: True, 26: 0, 28: 2, 119: 0.47}},
        seq=0x64, cmd=0x04,
    )
    body = packets.decode_open_body(pkt)
    assert body is not None
    assert body[100] == 30
    assert body[101][28] == 2
    assert body[101][119] == pytest.approx(0.47, abs=1e-6)


def test_save_preset_builds_correct_packet():
    pkt = packets.build_vendor_write(
        {102: 1013, 100: 71, 101: {107: 1, 108: 9, 109: "Synthetic Preset\x00"}},
        seq=0x88, cmd=0x04,
    )
    body = packets.decode_open_body(pkt)
    assert body is not None
    assert body[100] == 71
    assert body[101][109] == "Synthetic Preset\x00"


def test_set_model_builds_correct_packet():
    # RE of change-pedal-from-app.pcapng: op 40, payload {98: block_index,
    # 100: model node {23: no_snapshot_bypass, 25: wire_id, 26: -1}}.
    pkt = packets.build_vendor_write(
        {102: 1013, 100: 40, 101: {98: 5, 100: {23: False, 25: 433, 26: -1}}},
        seq=0x70, cmd=0x04,
    )
    body = packets.decode_open_body(pkt)
    assert body is not None
    assert body[100] == 40
    assert body[101][98] == 5
    assert body[101][100] == {23: False, 25: 433, 26: -1}


def test_confirmed_write_opcodes():
    """Packets for bypass, controller assign/min/max, and Global EQ."""
    cases = [
        (41, {98: 5, 59: False}),
        (37, {98: 6, 29: True, 26: 0, 28: 4, 74: 11, 71: 0}),
        (37, {98: 6, 29: True, 26: 0, 28: 4, 74: 0, 71: 0}),
        (65, {98: 6, 29: True, 26: 0, 28: 4, 119: 0.44}),
        (66, {98: 6, 29: True, 26: 0, 28: 4, 119: 0.44}),
        (25, {118: 203, 119: True}),
        (25, {118: 192, 119: 10.8}),
        (77, {}),
    ]
    for opcode, inner in cases:
        pkt = packets.build_vendor_write(
            {102: 1100, 100: opcode, 101: inner},
            seq=0x20,
        )
        body = packets.decode_open_body(pkt)
        assert body[100] == opcode
        assert _msgpack_same(body[101], inner)


def _msgpack_same(left, right) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _msgpack_same(left[key], right[key]) for key in left
        )
    if isinstance(left, float) or isinstance(right, float):
        return left == pytest.approx(right)
    return left == right


def test_tempo_and_bypass_target_opcodes():
    tempo = packets.build_vendor_write(
        {102: 1132, 100: 25, 101: {118: 16, 119: 52.4}},
        seq=0x21,
    )
    assign = packets.build_vendor_write(
        {102: 1129, 100: 56, 101: {98: 1, 102: 8}},
        seq=0x22,
    )
    clear = packets.build_vendor_write(
        {102: 1128, 100: 57, 101: {98: 1, 102: 8}},
        seq=0x23,
    )
    assert packets.decode_open_body(tempo)[101][118] == 16
    assert packets.decode_open_body(assign)[100] == 56
    assert packets.decode_open_body(assign)[101][102] == 8
    assert packets.decode_open_body(clear)[100] == 57


def test_global_eq_confirmed_params():
    from podgoai.pedal.device import (
        GLOBAL_EQ_HIGH_CUT_FREQ,
        GLOBAL_EQ_LOW_CUT_FREQ,
        GLOBAL_EQ_LOW_PEAK_FREQ,
        GLOBAL_EQ_LOW_PEAK_Q,
        GLOBAL_EQ_MID_GAIN,
    )

    ids = {
        GLOBAL_EQ_LOW_PEAK_FREQ: 310.0,
        GLOBAL_EQ_LOW_PEAK_Q: 3.4,
        GLOBAL_EQ_MID_GAIN: 3.6,
        GLOBAL_EQ_LOW_CUT_FREQ: 270.0,
        GLOBAL_EQ_HIGH_CUT_FREQ: 13100.0,
    }
    for param_id, value in ids.items():
        pkt = packets.build_vendor_write(
            {102: 1, 100: 25, 101: {118: param_id, 119: value}},
            seq=0x24,
        )
        inner = packets.decode_open_body(pkt)[101]
        assert inner[118] == param_id
        assert inner[119] == pytest.approx(value)


def test_preset_move_shifts_any_slot_the_same_way():
    from podgoai.preset.preset import PresetEntry, move_preset_entries

    entries = [
        PresetEntry(index=128 + i, name=f"P{i}", slot=i) for i in range(128)
    ]
    entries[2].index = 131
    entries[3].index = 130
    entries[4].index = 133
    entries[5].index = 132
    moved = move_preset_entries(entries, 23, 4)
    assert [item.index for item in moved[:8]] == [128, 129, 131, 130, 151, 133, 132, 134]
    assert moved[23].index == 150
    assert moved[24].index == 152
    into_first = move_preset_entries(entries, 2, 0)
    assert [item.index for item in into_first[:4]] == [131, 128, 129, 130]


def test_preset_directory_write_uses_the_read_channel():
    import msgpack

    from podgoai.preset.preset import PresetEntry, move_preset_entries, preset_directory_message

    entries = [PresetEntry(index=128 + i, name="New Preset", slot=i) for i in range(128)]
    entries[0].name = "Example Preset"
    ordered = move_preset_entries(entries, 23, 4)
    message = preset_directory_message(1, ordered, 1048)
    frames = packets.build_vendor_open_chunked(message, seq=0xD8, cursor=0x6FD6)
    assert frames[0][4:8] == bytes((0x01, 0x10, 0xEF, 0x03))
    assert frames[0][16:20] == bytes((0x01, 0x00, 0x02, 0x00))
    declared = int.from_bytes(frames[0][20:24], "little")
    body = bytearray(frames[0][24:])
    for frame in frames[1:]:
        body += frame[16:]
    unpacked = msgpack.unpackb(bytes(body[:declared]), strict_map_key=False, raw=True)
    assert unpacked[100] == 2
    catalog = msgpack.unpackb(unpacked[101][110], strict_map_key=False, raw=False)
    assert list(catalog[0]) == [128]
    assert list(catalog[4]) == [151]
    assert catalog[0][128][109].rstrip("\x00") == "Example Preset"
    assert unpacked[101][107] == 1
    assert unpacked[101][101] == 2


def test_parse_ir_entries_uses_inner_hash():
    from podgoai.pedal.device import parse_ir_entries

    rows = parse_ir_entries({
        103: 0,
        104: [{
            112: 1,
            109: "Synthetic IR\x00",
            104: "synthetic-ir-content-hash\x00",
        }],
    })
    assert rows == [{
        "index": 1,
        "slot": 2,
        "name": "Synthetic IR",
        "hash": "synthetic-ir-content-hash",
    }]


def test_ir_commands_use_the_read_channel():
    listed = packets.build_vendor_open(
        packets.OPEN_PRESETS,
        {102: 1039, 100: 13, 101: {101: 2}},
        seq=0x10,
    )
    cleared = packets.build_vendor_open(
        packets.OPEN_PRESETS,
        {102: 1042, 100: 15, 101: {112: 1}},
        seq=0x11,
    )
    assert listed[4:8] == bytes((0x01, 0x10, 0xEF, 0x03))
    assert packets.decode_open_body(listed)[100] == 13
    assert packets.decode_open_body(cleared)[101] == {112: 1}
    from podgoai.pedal.device import _write_tx_id
    a = _write_tx_id()
    b = _write_tx_id()
    assert b == a + 1


def test_send_write_chunked_emits_op21(monkeypatch):
    """send_write_chunked fragments an op 21 with the blob in key 110."""
    import msgpack
    from podgoai.pedal.session import WriteSession
    from podgoai.pedal.usb_transport import TransportError

    blob = b"l6-helix\x00" + bytes(range(256)) * 12  # ~3 KB → varios frames
    sent: list[bytes] = []

    class FakeTransport:
        def write(self, pkt):
            sent.append(pkt)

        def read(self, timeout_ms=None):
            raise TransportError("empty")  # no responses to drain

    ws = WriteSession(FakeTransport())
    ws._seq, ws._cursor, ws._open = 0x06, 0x2040, True
    import pytest
    with pytest.raises(TransportError, match="outcome uncertain"):
        ws.send_write_chunked({102: 1, 100: 21, 101: {110: blob}})

    assert len(sent) > 1  # it fragmented
    body = b""
    for i, f in enumerate(sent):
        body += f[24:] if i == 0 else f[16:]
    total = int.from_bytes(sent[0][20:24], "little")
    obj = msgpack.unpackb(body[:total], raw=True, strict_map_key=False)
    assert obj[100] == 21
    assert obj[101][110] == blob


def _framed_echo(body_dict: dict) -> bytes:
    """Framed response from the write channel with the given body."""
    import msgpack

    body = msgpack.packb(body_dict)
    pkt = bytearray(24)
    pkt[16:20] = bytes((0x00, 0x00, 0x06, 0x00))
    pkt[20:22] = len(body).to_bytes(2, "little")
    return bytes(pkt) + body


def test_write_chain_blob_fresh_handshake(monkeypatch):
    """Each blob dump (op 21) re-handshakes the write channel.

    The write session desyncs after a chunked write (its flow-control/cursor
    model is approximate), so reusing it causes the first attempt to fail and
    triggers reconnect+retry (~1 s lost per write). To succeed on the first
    attempt, write_chain_blob forces a fresh session.
    """
    from podgoai.pedal.device import PodGo

    pod = PodGo()
    connects: list[bool] = []
    writes: list[int] = []

    class FakeWS:
        def send_write_chunked(self, payload, cmd=0x04):
            return _framed_echo({102: 1, 103: 1, 104: None})

        def send_write(self, payload, cmd=0x04):
            writes.append(payload[100])
            return b""

    def fake_write_connect():
        connects.append(True)
        pod._write_session = FakeWS()
        pod._read_since_write = False

    monkeypatch.setattr(pod, "write_connect", fake_write_connect)
    monkeypatch.setattr(pod, "_require_safe_chain", lambda _blob: None)
    monkeypatch.setattr(pod, "_confirm_written_chain", lambda _blob: True)
    # Write session already open and NOT marked for reconnect: reusable.
    pod._write_session = FakeWS()
    pod._read_since_write = False

    assert pod.write_chain_blob(b"l6-helix\x00data") is True
    assert connects == [True]  # re-handshaked despite having "reusable" session
    # After the dump it sends the "apply/refresh" close (op 23 + op 22) so
    # the pedal refreshes without needing to toggle the footswitch.
    assert writes == [23, 22]


def test_chain_write_recalls_when_the_models_disappear(monkeypatch):
    from pathlib import Path

    from podgoai.preset import l6helix
    from podgoai.pedal.device import PodGo
    from podgoai.preset.preset import ActiveState

    blob = l6helix.extract_blob(
        (Path(__file__).parent / "fixtures" / "spec02_knob.bin").read_bytes()
    )
    original = l6helix.parse_blob(blob)
    wiped = l6helix.parse_blob(blob)
    wiped.chain = [None] * len(wiped.chain)
    reads = {"n": 0}

    def active_preset():
        reads["n"] += 1
        return original if reads["n"] == 1 else wiped

    pod = PodGo()
    recalled = []
    monkeypatch.setattr(pod, "active_preset", active_preset)
    monkeypatch.setattr(
        pod,
        "active_state",
        lambda: ActiveState(setlist=1, slot=2, name="WIP", edited=None),
    )
    monkeypatch.setattr(pod, "change_preset", lambda setlist, slot: recalled.append((setlist, slot)) or True)
    monkeypatch.setattr(pod, "write_connect", lambda: None)
    monkeypatch.setattr("podgoai.pedal.device.time.sleep", lambda _seconds: None)
    pod._write_session = type("WS", (), {
        "send_write_chunked": lambda self, payload, cmd=0x04: _framed_echo({103: 1}),
        "send_write": lambda self, payload, cmd=0x04: b"",
    })()
    pod._read_since_write = False

    assert pod.write_chain_blob(blob) is False
    assert recalled == [(1, 2)]


def test_chain_write_refuses_a_shorter_chain(monkeypatch):
    """A chain dump that drops a slot is not sent."""
    from pathlib import Path

    from podgoai.preset import l6helix
    from podgoai.pedal.device import PodGo
    from podgoai.preset.editor import PresetEditor

    blob = l6helix.extract_blob(
        (Path(__file__).parent / "fixtures" / "spec02_knob.bin").read_bytes()
    )
    editor = PresetEditor(l6helix.parse_blob(blob))
    original = l6helix.parse_blob(blob)
    chain = editor.body[l6helix.BODY_DSP0][l6helix.DSP_CHAIN]
    chain.pop(2)
    pod = PodGo()
    monkeypatch.setattr(pod, "active_preset", lambda: original)

    def fail_if_sent():
        raise AssertionError("chain write was sent")

    monkeypatch.setattr(pod, "write_connect", fail_if_sent)
    with pytest.raises(ValueError, match="10 slots"):
        pod.write_chain_blob(editor.to_blob())


def test_chain_census_counts_slots_and_occupied_blocks():
    from pathlib import Path

    from podgoai.preset import l6helix
    from podgoai.preset.editor import PresetEditor

    blob = l6helix.extract_blob(
        (Path(__file__).parent / "fixtures" / "spec02_knob.bin").read_bytes()
    )
    preset = l6helix.parse_blob(blob)
    slots, occupied = l6helix.chain_census(preset)
    assert slots == len(preset.chain)
    assert occupied == sum(block is not None for block in preset.chain)
    editor = PresetEditor(preset)
    effect = next(
        index for index, block in enumerate(preset.chain)
        if block is not None and block.model_id == 366
    )
    editor.clear_slot(effect)
    assert l6helix.chain_census(editor.preset) == (slots, occupied - 1)


def test_chain_write_ok_accepts_103_one():
    """op 21 applied responds {103: 1} (≠ set_param, which is 103: 0).

    Validated against change-pedal-order-from-app.pcapng ({102:1017,103:1,104:None})
    and live: the reorder applies and the echo carries 103:1. Before, _write_ok
    required 103==0 → false failure → retry → double application (slowness).
    """
    from podgoai.pedal.device import _chain_write_ok, _write_ok

    applied = _framed_echo({102: 1017, 103: 1, 104: None})
    assert _chain_write_ok(applied) is True       # op 21: 103:1 = applied
    assert _write_ok(applied) is False            # old check rejected it
    assert _chain_write_ok(_framed_echo({103: 0})) is True
    assert _chain_write_ok(_framed_echo({103: 7})) is False  # other value = failure
    assert _chain_write_ok(b"\x00" * 16) is False            # raw ack, no status


@pytest.mark.parametrize("timeout", [True, False])
def test_save_command_is_never_reissued_on_failure(monkeypatch, timeout):
    from types import SimpleNamespace

    from podgoai.pedal.device import PodGo
    from podgoai.pedal.usb_transport import TransportError

    calls = []
    device = object.__new__(PodGo)

    def send(payload):
        calls.append(payload)
        if timeout:
            raise TransportError("save response missing")
        return b""

    monkeypatch.setattr(device, "_require_write_session", lambda: SimpleNamespace(send_write=send))
    if timeout:
        with pytest.raises(TransportError):
            device.save_preset(1, 3, "Test")
    else:
        assert device.save_preset(1, 3, "Test") is False
    assert len(calls) == 1 and calls[0][100] == 71
    wire = packets.build_vendor_write(calls[0], seq=0x70, cmd=0x04)
    assert packets.decode_open_body(wire)[101][109] == "Test\x00"
    assert not device.last_write_outcome["storage_verified"]

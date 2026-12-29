"""Offline protocol diagnostics: use the real context and summary builder."""

from types import SimpleNamespace

import pytest

from podgoai import diagnostics
from podgoai.pedal import device, session
from podgoai.pedal.usb_transport import TransportError
from test_usb_response_completion import framed
from test_usb_transport import READ_REQ, READ_RESP, WRITE_KEEPALIVE, _make_transport


@pytest.fixture
def trace(monkeypatch):
    rows = []
    monkeypatch.setattr(diagnostics, "_publish", rows.append)
    return rows


@pytest.mark.parametrize("cls,channel,reason,size", [
    (session.Session, "read", "connect", 5),
    (session.WriteSession, "write", "first_write", 4),
    (session.EventSession, "event", "open_event_channel", 3),
])
def test_one_handshake_span_per_generation(trace, monkeypatch, cls, channel, reason, size):
    calls = []
    waits = []

    def request(packet, **options):
        calls.append(options)
        if len(calls) == 1:
            raise TransportError("timeout private-device-description")
        return bytes(16)

    monkeypatch.setattr(session.time, "sleep", waits.append)
    client = cls(SimpleNamespace(drain=lambda: 2, request=request))
    client.handshake()
    client.handshake()
    first, second = [r for r in trace if r["op"] == "handshake"]
    assert first["channel"] == second["channel"] == channel
    assert first["reason"] == reason
    assert first["generation"] < second["generation"] == client.generation
    assert [first["counts"]["attempt"], second["counts"]["attempt"]] == [2, 1]
    # Earlier details can roll out of the bounded tail, counts must not.
    assert [e["attempt"] for e in first["recent"] if e["event"] == "attempt"][-1] == 2
    assert first["counts"]["packet"] == size + 1
    assert first["counts"]["drain"] == 2
    assert first["counts"]["backoff"] == 1
    assert {"packet", "drain", "backoff"} <= first["timings_ms"].keys()
    # A read re-initialization starts with a reset probe instead of the settle.
    assert waits == ([.05, .3] if channel == "read" else [.3])
    if channel == "read":
        assert second["counts"]["probe_answered"] == 1
        assert second["counts"]["packet"] == size - 1
    assert "private-device-description" not in repr(trace)


class ProbeTransport:
    """Read channel where the first HANDSHAKE after an open session goes unanswered."""

    def __init__(self, ignored=1, fail_after_probe=0):
        self.sent, self.drains, self.ignored, self.fail_after_probe = [], 0, ignored, fail_after_probe
        self.opened = False

    def drain(self):
        self.drains += 1
        return 0

    def request(self, packet, timeout_ms=2000):
        self.sent.append((packet, timeout_ms))
        if self.opened and packet == session.packets.HANDSHAKE and self.ignored:
            self.ignored -= 1
            raise TransportError("bulk read failure: [Errno 10060] Operation timed out")
        if self.opened and self.ignored == 0 and self.fail_after_probe:
            self.fail_after_probe -= 1
            raise TransportError("bulk read failure: [Errno 10060] Operation timed out")
        return bytes(16)


def _reopened(transport, monkeypatch, waits):
    monkeypatch.setattr(session.time, "sleep", waits.append)
    client = session.Session(transport)
    client.handshake()
    transport.opened = True
    transport.sent.clear()
    waits.clear()
    return client


def test_reinitialize_sends_a_short_reset_probe_then_the_sequence_without_backoff(trace, monkeypatch):
    waits = []
    transport = ProbeTransport()
    client = _reopened(transport, monkeypatch, waits)
    drains = transport.drains
    client.handshake()
    packets = session.packets
    assert transport.sent[0] == (packets.HANDSHAKE, session.Session.RESET_PROBE_MS)
    assert [p for p, _ in transport.sent[1:]] == list(packets.HANDSHAKE_SEQUENCE)
    assert waits == [] and transport.drains == drains + 2
    span = [r for r in trace if r["op"] == "handshake"][-1]
    assert span["counts"]["attempt"] == 1 and span["counts"]["probe_ignored"] == 1
    assert span["counts"]["reset_probe"] == 1 and not span["failed"]


def test_answered_reset_probe_continues_from_the_second_packet(monkeypatch):
    waits = []
    transport = ProbeTransport(ignored=0)
    client = _reopened(transport, monkeypatch, waits)
    client.handshake()
    assert [p for p, _ in transport.sent] == list(session.packets.HANDSHAKE_SEQUENCE)
    assert transport.sent[0][1] == session.Session.RESET_PROBE_MS and waits == []


def test_failed_sequence_after_probe_falls_back_to_backoff_retry(trace, monkeypatch):
    waits = []
    transport = ProbeTransport(fail_after_probe=1)
    client = _reopened(transport, monkeypatch, waits)
    client.handshake()
    assert waits == [.3]
    sent = [p for p, _ in transport.sent]
    assert sent[:2] == [session.packets.HANDSHAKE] * 2
    assert sent[-5:] == list(session.packets.HANDSHAKE_SEQUENCE)
    span = [r for r in trace if r["op"] == "handshake"][-1]
    assert span["counts"]["attempt"] == 2 and span["counts"]["reset_probe"] == 1


def test_first_connection_settles_without_a_probe(monkeypatch):
    waits = []
    monkeypatch.setattr(session.time, "sleep", waits.append)
    transport = ProbeTransport()
    session.Session(transport).handshake()
    assert waits == [.05]
    assert [p for p, _ in transport.sent] == list(session.packets.HANDSHAKE_SEQUENCE)


def test_request_counts_interference_and_times_bulk_io(trace):
    transport, dev = _make_transport([b"private", WRITE_KEEPALIVE, READ_RESP])
    assert transport.request(READ_REQ) == READ_RESP
    assert dev.written == [READ_REQ]
    request, = [r for r in trace if r["op"] == "request"]
    assert request["counts"]["partial"] == request["counts"]["mismatch"] == 1
    assert request["counts"]["send"] == 1
    assert request["counts"]["recv"] == 3
    assert {"send", "recv"} <= request["timings_ms"].keys()
    assert all(r["ms"] >= 0 for r in trace)
    assert "private" not in repr(trace)


class Clock:
    now = 0.

    def monotonic(self):
        return self.now

    perf_counter = monotonic


@pytest.mark.parametrize("missing,verified", [(None, None), (88, True), (22, True), (22, False)])
def test_snapshot_stage_and_uncertain_readback(trace, monkeypatch, missing, verified):
    clock = Clock()
    monkeypatch.setattr(session, "time", clock)
    monkeypatch.setattr(device, "_tx_counter", 40)
    outgoing = []
    incoming = []
    reads = []

    def write(packet):
        outgoing.append(packet)
        if len(outgoing) == 1:
            incoming.extend([None, READ_RESP, WRITE_KEEPALIVE, framed(40), framed(41)[:25]])
            if missing != 88:
                incoming.append(framed(41))
        elif missing != 22:
            incoming.append(framed(42))

    def read(timeout):
        frame = incoming.pop(0) if incoming else None
        if frame is None:
            clock.now += timeout / 1000
            raise TransportError("read timed out private-description")
        return frame

    def readback():
        reads.append(True)
        return SimpleNamespace(current_snapshot=2 if verified else 1)

    pedal = device.PodGo()
    pedal._write_session = session.WriteSession(SimpleNamespace(write=write, read=read))
    monkeypatch.setattr(pedal, "active_preset", readback)
    if verified is False:
        with pytest.raises(TransportError, match="uncertain"):
            pedal.set_snapshot(2)
    else:
        assert pedal.set_snapshot(2)

    commands = [r for r in trace if r["op"] == "write_command"]
    expected = [(88, 41, 2000)] if missing == 88 else [(88, 41, 2000), (22, 42, 4000)]
    assert [(c["opcode"], c["txn"], c["timeout_ms"]) for c in commands] == expected
    assert len(outgoing) == len(expected)
    assert all(commands[0]["counts"][k] == 1 for k in ("partial", "mismatch", "stale"))
    if missing != 88:
        assert [e["ack_ms"] for e in commands[0]["recent"] if e["event"] == "ack"] == [250]
    for c in commands:
        assert c["counts"]["ack_timeout" if missing == c["opcode"] else "ack"] == 1
    recoveries = [r for r in trace if r["op"] == "snapshot_readback"]
    if missing:
        recovery, = recoveries
        assert reads == [True]
        assert recovery["opcode"] == missing and recovery["txn"] == expected[-1][1]
        assert recovery["counts"]["verified" if verified else "mismatch"] == 1
    else:
        assert not reads and not recoveries
    assert "private-description" not in repr(trace)

import msgpack
import pytest
from podgoai.pedal import packets, session
from podgoai.pedal.session import WriteSession
from podgoai.pedal.usb_transport import TransportError
from test_usb_transport import _make_transport, READ_REQ, READ_RESP


def framed(tx, status=0):
    packet=bytearray(packets.build_vendor_write({102:tx,103:status,104:{}},seq=7,cursor=0x2000))
    packet[4:8]=packet[6:8]+packet[4:6]
    packet[16:20]=b"\x00\x00\x06\x00"
    return bytes(packet)


class Transport:
    def __init__(self,rows): self.rows=list(rows); self.writes=[]
    def write(self,p): self.writes.append(p)
    def read(self,timeout):
        item=self.rows.pop(0) if self.rows else TransportError("read timed out")
        if isinstance(item,Exception): raise item
        return item


def test_write_waits_through_gap_and_rejects_stale_partial_and_other_channel(monkeypatch):
    valid=framed(123)
    wrong=bytearray(valid); wrong[4:8]=b"bad!"
    t=Transport([TransportError("read timed out"),b"short",bytes(wrong),framed(122),valid[:-2],valid])
    ws=WriteSession(t); ws._open=True
    assert ws.send_write({102:123,100:88,101:{92:1}})==valid
    assert len(t.writes)==1


def test_write_missing_response_has_bounded_timeout_and_no_resend(monkeypatch):
    tick=[0.]
    def clock(): tick[0]+=.1; return tick[0]
    monkeypatch.setattr(session.time,"monotonic",clock)
    t=Transport([framed(122)])
    ws=WriteSession(t); ws._open=True
    with pytest.raises(TransportError,match="outcome uncertain"):
        ws.send_write({102:123,100:88,101:{92:1}})
    assert not ws.is_open and len(t.writes)==1


def test_write_rejection_status_is_returned_not_retried():
    valid=framed(123,255);t=Transport([valid]);ws=WriteSession(t)
    assert ws.send_write({102:123,100:88,101:{92:1}})==valid
    assert packets.decode_open_body(valid)[103]==255
    assert len(t.writes)==1


def test_request_skips_short_and_same_channel_keepalive():
    keep=bytearray(READ_RESP);keep[11]=0x10
    t,dev=_make_transport([b"short",bytes(keep),READ_RESP])
    assert t.request(READ_REQ)==READ_RESP
    assert len(dev.written)==1


def test_object_read_retries_only_incomplete_read(monkeypatch):
    from podgoai.preset import preset
    complete=msgpack.packb({102:1002,103:0,104:b"data"})
    calls=[]
    def read(*args):
        calls.append(True)
        return complete[:-2] if len(calls)==1 else complete
    monkeypatch.setattr(preset,"_read_object_once",read)
    assert preset.read_object(None,22)==complete
    assert len(calls)==2


def test_object_read_never_returns_truncated_payload(monkeypatch):
    from podgoai.preset import preset
    monkeypatch.setattr(preset,"_read_object_once",lambda *args:b"\x83")
    with pytest.raises(TransportError,match="object 22"):
        preset.read_object(None,22)


def test_chunked_write_ignores_stale_echo_and_records_real_completion():
    from podgoai.pedal.command_trace import OBSERVER
    t=Transport([framed(122),framed(123)])
    ws=WriteSession(t);ws._open=True
    events=[];token=OBSERVER.set(events.append)
    try:
        assert ws.send_write_chunked({102:123,100:21,101:{110:b'blob'}})==framed(123)
    finally:OBSERVER.reset(token)
    assert [e['stage'] for e in events]==['sent','acknowledged']
    assert events[-1]['transaction']==123


def test_chunked_missing_echo_is_uncertain_without_resending():
    from podgoai.pedal.command_trace import OBSERVER
    t=Transport([]);ws=WriteSession(t);ws._open=True
    events=[];token=OBSERVER.set(events.append)
    try:
        with pytest.raises(TransportError,match='outcome uncertain'):
            ws.send_write_chunked({102:123,100:21,101:{110:b'blob'}})
    finally:OBSERVER.reset(token)
    assert len(t.writes)==1 and not ws.is_open
    assert [e['stage'] for e in events]==['sent']

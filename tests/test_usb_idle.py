"""USB closes 3 minutes after pedal work ends and opens on the next pedal tool."""

import pytest

import podgoai.mcp as mcp


class _Pedal:
    def __init__(self):
        self.connected = True
        self.closed = 0

    def close(self):
        self.closed += 1
        self.connected = False

    def status(self):
        return {"ok": True, "snapshot": 0}


class _Control:
    def __init__(self):
        self.connected = False
        self.closed = 0

    def open(self, bus=None, address=None):
        self.connected = True
        return {"ok": True}

    def close(self):
        self.closed += 1
        self.connected = False

    def status(self):
        return {"ok": True, "snapshot": 0}


@pytest.fixture
def idle():
    saved = (mcp._pedal, mcp._optimize_running, mcp._pedal_work_ended)
    yield
    mcp._pedal, mcp._optimize_running, mcp._pedal_work_ended = saved


def test_two_minutes_fifty_nine_seconds_keeps_usb(idle):
    pedal = _Pedal()
    mcp._pedal = pedal
    mcp._optimize_running = False
    mcp._pedal_work_ended = 0
    assert mcp.release_idle_pedal(now=mcp.IDLE_SECONDS - 1) is False
    assert pedal.closed == 0
    assert mcp._pedal is pedal


def test_three_minutes_closes_usb(idle):
    pedal = _Pedal()
    mcp._pedal = pedal
    mcp._optimize_running = False
    mcp._pedal_work_ended = 0
    assert mcp.release_idle_pedal(now=mcp.IDLE_SECONDS) is True
    assert pedal.closed == 1
    assert mcp._pedal is None


def test_an_optimization_job_keeps_usb(idle):
    pedal = _Pedal()
    mcp._pedal = pedal
    mcp._optimize_running = True
    mcp._pedal_work_ended = 0
    assert mcp.release_idle_pedal(now=mcp.IDLE_SECONDS + 30) is False
    assert pedal.closed == 0


def test_a_held_lock_keeps_usb(idle):
    pedal = _Pedal()
    mcp._pedal = pedal
    mcp._optimize_running = False
    mcp._pedal_work_ended = 0
    mcp._lock.acquire()
    try:
        assert mcp.watch_idle_once(now=mcp.IDLE_SECONDS) is False
        assert pedal.closed == 0
    finally:
        mcp._lock.release()


def test_the_next_call_opens_after_an_idle_close(idle, monkeypatch):
    opened = []

    class Control(_Control):
        def open(self, bus=None, address=None):
            opened.append(self)
            return super().open(bus, address)

    monkeypatch.setattr(mcp, "PodGoControl", Control)
    mcp._pedal = None
    mcp._optimize_running = False
    first = mcp._call(lambda pedal: pedal.status())
    assert first["ok"] is True
    mcp._pedal_work_ended = 0
    assert mcp.release_idle_pedal(now=mcp.IDLE_SECONDS) is True
    assert opened[0].closed == 1
    second = mcp._call(lambda pedal: pedal.status())
    assert second["ok"] is True
    assert len(opened) == 2


def test_job_status_leaves_the_idle_clock(idle, monkeypatch, tmp_path):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    from podgoai.record.optimize import write_job

    write_job("job1", {"ok": True, "state": "running", "passed": False})
    mcp._pedal_work_ended = 12.5
    payload = mcp.read_optimize_status("job1")
    assert payload["state"] == "running"
    assert mcp._pedal_work_ended == 12.5


def test_a_failed_handshake_releases_the_pedal(idle, monkeypatch):
    from podgoai.pedal.session import SessionError

    closed = []

    class Control:
        def __init__(self):
            self.connected = False

        def open(self, bus=None, address=None):
            raise SessionError("Handshake failed after 5 attempts")

        def close(self):
            closed.append("close")

    monkeypatch.setattr(mcp, "PodGoControl", Control)
    mcp._pedal = None
    mcp._optimize_running = False
    result = mcp._call(lambda pedal: pedal.status())
    assert result["ok"] is False
    assert "Handshake" in result["error"]
    assert closed == ["close"]
    assert mcp._pedal is None


def test_connect_closes_usb_when_the_handshake_fails(monkeypatch):
    from podgoai.pedal.device import PodGo
    from podgoai.pedal.session import SessionError

    closed = []

    class Transport:
        def open(self, bus=None, address=None):
            return "info"

        def close(self):
            closed.append("close")

    prompts = []
    monkeypatch.setattr(
        "podgoai.pedal.reconnect_prompt.offer_replug",
        lambda exc: prompts.append(str(exc)) or True,
    )
    pod = PodGo()
    pod._transport = Transport()

    def boom(self):
        raise SessionError("Handshake failed")

    monkeypatch.setattr("podgoai.pedal.session.Session.handshake", boom)
    try:
        pod.connect()
    except SessionError as exc:
        assert "Handshake" in str(exc)
    else:
        raise AssertionError("expected SessionError")
    assert closed == ["close"]
    assert pod.connected is False
    assert prompts == ["Handshake failed"]


def test_failure_kind_names_the_three_usb_causes():
    from podgoai.pedal.usb_transport import TransportError, failure_kind

    assert failure_kind(TransportError("No Line 6 device with a vendor interface found")) == "not found"
    assert failure_kind(OSError(13, "Access denied (insufficient permissions)")) == "interface held"
    assert failure_kind(TimeoutError("bulk read failure: [Errno 10060] Operation timed out")) == "no answer"


def test_replug_message_asks_to_unplug_and_plug_again():
    from podgoai.pedal.reconnect_prompt import replug_message
    from podgoai.pedal.usb_transport import TransportError

    text = replug_message(TransportError("bulk read failure: Operation timed out"))
    assert "unplug and replug" in text
    assert "not responding" in text


def test_the_replug_dialog_is_skipped_during_tests(monkeypatch):
    from podgoai.pedal.reconnect_prompt import offer_replug
    from podgoai.pedal.usb_transport import TransportError

    called = []
    monkeypatch.setattr(
        "podgoai.win_notice.show_notice",
        lambda *args, **kwargs: called.append((args, kwargs)) or True,
    )
    assert offer_replug(TransportError("Operation timed out")) is False
    assert called == []


def test_replug_dialog_asks_to_unplug_when_not_under_pytest(monkeypatch):
    from podgoai.pedal import reconnect_prompt
    from podgoai.pedal.usb_transport import TransportError

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("PODGOAI_NO_USB_POPUP", raising=False)
    reconnect_prompt._last_prompt = 0.0
    shown = []

    def notice(message, title="POD Go", **kwargs):
        shown.append((message, title, kwargs))
        return True

    monkeypatch.setattr("podgoai.win_notice.show_notice", notice)
    assert reconnect_prompt.offer_replug(TransportError("Operation timed out")) is True
    import time
    deadline = time.monotonic() + 1
    while not shown and time.monotonic() < deadline:
        time.sleep(.001)
    assert len(shown) == 1
    assert "unplug and replug" in shown[0][0]
    assert shown[0][1] == "POD Go USB"


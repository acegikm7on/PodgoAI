"""Offline tests for MonitorState cache (no USB)."""

from __future__ import annotations

from podgoai import monitor_state as ms


def setup_function(_fn=None):
    ms.reset_for_tests()


def _status_chain(mix: float = 0.32):
    return {
        "ok": True,
        "device": "POD Go",
        "setlist": 1,
        "slot": 0,
        "slot_label": "01A",
        "name": "Demo",
        "snapshot": 1,
        "chain": [
            {
                "slot": 5,
                "empty": False,
                "enabled": True,
                "model": "HD2_Delay",
                "display_name": "Delay",
                "params": {"Mix": mix, "Feedback": 0.4},
            },
            {
                "slot": 2,
                "empty": False,
                "enabled": True,
                "model": "HD2_DistScream808Mono",
                "display_name": "Scream 808",
                "params": {"Gain": 0.2, "Tone": 0.5, "Level": 0.4},
            },
        ],
    }


def test_status_hydrate_has_no_change_events():
    snap = ms.publish_from_status(_status_chain(), stash_dirty=False)
    assert snap["changes"] == []
    assert snap["focus"] == {"editing_slot": None, "editing_params": []}
    assert "selected_slot" not in snap["focus"]
    assert "inspector_slot" not in snap["focus"]
    assert snap["chain"][0]["params"]["Mix"] == 0.32
    assert snap["persistence"]["freshness"] == "device_applied"


def test_successful_write_emits_change_with_from_cache():
    ms.publish_from_status(_status_chain(0.32))
    ms.note_write(
        tool="podgo_set_param",
        slot=5,
        param="Mix",
        before=None,
        after=0.24,
        result={"ok": True, "slot": 5, "param": "Mix", "value": 0.24},
    )
    snap = ms.snapshot()
    assert snap["focus"]["editing_slot"] == 5
    assert snap["focus"]["editing_params"][0] == "Mix"
    assert snap["chain"][0]["params"]["Mix"] == 0.24
    ev = snap["changes"][0]
    assert ev["revision"] == 1
    assert ev["slot"] == 5
    assert ev["param"] == "Mix"
    assert ev["from"] == 0.32
    assert ev["to"] == 0.24
    assert ev["source"] == "mcp"
    assert "timestamp" in ev


def test_failed_write_emits_nothing():
    ms.publish_from_status(_status_chain())
    ms.note_write(
        tool="podgo_set_param",
        slot=5,
        param="Mix",
        after=0.1,
        result={"ok": False, "error": "rejected"},
    )
    assert ms.snapshot()["changes"] == []
    assert ms.snapshot()["chain"][0]["params"]["Mix"] == 0.32


def test_missing_ok_does_not_emit():
    ms.publish_from_status(_status_chain())
    ms.note_write(
        tool="podgo_set_param",
        slot=5,
        param="Mix",
        after=0.1,
        result={"slot": 5, "param": "Mix", "value": 0.1},
    )
    assert ms.snapshot()["changes"] == []


def test_param_write_is_not_saved_badge():
    ms.publish_from_status(_status_chain())
    ms.note_write(
        tool="podgo_set_param",
        slot=5,
        param="Mix",
        after=0.2,
        result={"ok": True, "value": 0.2},
        stash_dirty=True,
    )
    p = ms.snapshot()["persistence"]
    assert p["device_applied"] is True
    assert p["stash_dirty"] is True
    assert p["storage_verified"] is False


def test_save_ack_without_storage_verified():
    ms.record_save(ack_ok=True, storage_verified=False)
    p = ms.snapshot()["persistence"]
    assert p["storage_verified"] is False
    assert p["device_applied"] is True
    assert p["stash_dirty"] is False
    ms.record_save(ack_ok=True, storage_verified=True)
    assert ms.snapshot()["persistence"]["storage_verified"] is True


def test_job_busy_blocks_soft_refresh():
    ms.mark_job_busy(True)
    assert ms.should_soft_refresh() is False
    ms.mark_job_busy(False)
    ms.publish_from_status(_status_chain())
    assert ms.should_soft_refresh() is False


def test_monitor_payload_while_busy_returns_cached(monkeypatch):
    from podgoai import mcp as mcp_mod

    ms.publish_from_status(_status_chain())
    monkeypatch.setattr(mcp_mod, "_optimize_running", True)

    def boom(*_a, **_k):
        raise AssertionError("USB must not be opened while job busy")

    monkeypatch.setattr(mcp_mod, "_call", boom)
    monkeypatch.setattr(ms, "should_soft_refresh", lambda now=None: True)
    payload = mcp_mod._monitor_payload(allow_refresh=True)
    assert payload["job_busy"] is True


def test_chain_keeps_params_for_non_editing_slots():
    ms.publish_from_status(_status_chain())
    ms.note_write(
        tool="podgo_set_param",
        slot=5,
        param="Mix",
        after=0.2,
        result={"ok": True, "value": 0.2},
    )
    snap = ms.snapshot()
    # Slot 2 still has full params for GUI selection.
    other = next(b for b in snap["chain"] if b["slot"] == 2)
    assert other["params"]["Gain"] == 0.2


def test_one_refresh_miss_keeps_connection_and_chain():
    ms.publish_from_status(_status_chain())
    ms.mark_refresh_failed("timeout")
    snap = ms.snapshot()
    assert snap["device"]["connected"] is True
    assert snap["chain"]
    assert snap["persistence"]["freshness"] == "cached"
    ms.mark_refresh_failed("timeout")
    assert ms.snapshot()["device"]["connected"] is True
    ms.mark_refresh_failed("timeout")
    assert ms.snapshot()["device"]["connected"] is False
    assert ms.snapshot()["chain"]


def test_failed_refreshes_back_off_until_a_status_read_succeeds():
    ms.note_refresh_attempt(now=1000.0)
    assert ms.should_soft_refresh(now=1002.0) is True
    for _ in range(3):
        ms.mark_refresh_failed("timeout")
    assert ms.refresh_interval() == 16.0
    assert ms.should_soft_refresh(now=1015.0) is False
    assert ms.should_soft_refresh(now=1016.0) is True
    for _ in range(10):
        ms.mark_refresh_failed("timeout")
    assert ms.refresh_interval() == ms.REFRESH_MAX_S
    ms.publish_from_status(_status_chain())
    assert ms.refresh_interval() == ms.REFRESH_MIN_S


def test_monitor_poll_does_not_read_usb_on_the_request_thread(monkeypatch):
    from podgoai import mcp as mcp_mod

    ms.publish_from_status(_status_chain())
    monkeypatch.setattr(mcp_mod, "_optimize_running", False)
    monkeypatch.setattr(ms, "should_soft_refresh", lambda now=None: True)
    called = []
    monkeypatch.setattr(mcp_mod, "_schedule_monitor_refresh", lambda: called.append("scheduled"))
    monkeypatch.setattr(mcp_mod, "_call", lambda *a, **k: (_ for _ in ()).throw(AssertionError("USB on poll thread")))
    payload = mcp_mod._monitor_payload(allow_refresh=True)
    assert called == ["scheduled"]
    assert payload["device"]["connected"] is True

"""Status costs at locked output-job boundaries, using the offline pedal."""
import uuid

import pytest

from podgoai import diagnostics
from podgoai.record import performance
from test_output_measurement import create, setup  # noqa: F401


@pytest.fixture
def prepared(setup, monkeypatch):
    monkeypatch.delenv("PODGOAI_STATUS_BASELINE", raising=False)
    job, adapter = create(setup, isolate=True)
    adapter.prepare({}, setup.store.snapshot(job))
    adapter.current_task = "configure"
    pedal = setup.pedal
    monkeypatch.setattr(pedal, "read_input_source", lambda: {"source": "USB 3/4"})
    status = pedal.status
    enabled = {str(b["slot"]): b["enabled"] for b in status()["chain"] if b.get("model")}
    assert len(enabled) > 1
    adapter.d["enabled"] = enabled
    reads = []

    def counted():
        state = status()
        reads.append(state)
        return state

    monkeypatch.setattr(pedal, "status", counted)
    return adapter, reads


def test_unchanged_slots_share_read_and_command_ids_join(prepared, monkeypatch):
    adapter, reads = prepared
    trace = performance.PerformanceTrace()
    events = []
    monkeypatch.setattr(diagnostics, "_publish", events.append)
    token = performance.CURRENT.set(trace)
    try:
        with diagnostics.operation("job", job_id=adapter.job_id, run_id=trace.run_id):
            assert adapter.configure({}, {})["readback_verified"]
    finally:
        performance.CURRENT.reset(token)
    assert len(reads) == 3
    commands = [s for s in trace.spans if s["category"] == "device.command"]
    assert [s["reason"] for s in commands if s["command"] == "status"] == [
        "configure.verify_owner", "configure.verify_settings", "configure.verify_render_state"]
    assert len({s["command_id"] for s in commands}) == len(commands) == 4
    for span in commands:
        ident = span["command_id"]
        assert uuid.UUID(hex=ident).version == 4
        receipt = adapter.receipt("command:" + ident)
        event = next(e for e in events if e.get("command_id") == ident)
        assert event["op"] == "command" and event["run"] == trace.run_id
        assert event["job"] == diagnostics.job_key(adapter.job_id)
        assert span["phase"] == "configure"
        for key in ("command_id", "command", "phase", "reason"):
            assert span[key] == event[key] == receipt[key]


def test_instrumented_baseline_reads_each_decision(prepared, monkeypatch):
    adapter, reads = prepared
    monkeypatch.setenv("PODGOAI_STATUS_BASELINE", "1")
    assert adapter.configure({}, {})["readback_verified"]
    assert len(reads) == 3 + len(adapter.d["enabled"])


def test_notification_invalidates_decision_read(prepared, monkeypatch):
    adapter, reads = prepared
    verify = adapter.assert_owner
    def notify(reason):
        result = verify(reason)
        if reason == "configure.verify_owner":
            monkeypatch.setattr(adapter.pedal.device, "notification_revision", 1, raising=False)
        return result
    monkeypatch.setattr(adapter, "assert_owner", notify)
    assert adapter.configure({}, {})["readback_verified"]
    assert len(reads) == 4


def test_bypass_write_invalidates_decision_read(prepared):
    adapter, reads = prepared
    enabled = adapter.d["enabled"]
    first = next(iter(enabled))
    enabled[first] = not enabled[first]
    assert adapter.configure({}, {})["actual"]["enabled"] == enabled
    # Entry, pre-write ownership, write readback, next decision, settings, final.
    assert len(reads) == 6
    assert [r["chain"][int(first)]["enabled"] for r in reads] == (
        [not enabled[first]] * 2 + [enabled[first]] * 4)


def test_drift_during_unchanged_comparisons_is_not_adopted(prepared, monkeypatch):
    adapter, reads = prepared
    status = adapter.pedal.status
    first = int(next(iter(adapter.d["enabled"])))

    def drift():
        state = status()
        if len(reads) >= 2:
            block = state["chain"][first]
            block["enabled"] = not block["enabled"]
        return state

    monkeypatch.setattr(adapter.pedal, "status", drift)
    with pytest.raises(RuntimeError, match="expectation mismatch"):
        adapter.configure({}, {})
    assert adapter.receipt("render-state") is None


def test_owner_is_fresh_after_input_check_and_across_tasks(prepared, monkeypatch):
    adapter, reads = prepared
    pedal = adapter.pedal
    slot = pedal.slot

    def switch_slot():
        pedal.slot = slot + 1
        return {"source": "USB 3/4"}

    monkeypatch.setattr(pedal, "read_input_source", switch_slot)
    with pytest.raises(RuntimeError, match="unrecognized edit buffer"):
        adapter.configure({}, {})
    assert len(reads) == 3
    assert adapter.receipt("render-state") is None
    pedal.slot = slot
    adapter.current_task = "capture-0"
    assert adapter.check_expected()["readback_verified"]
    pedal.slot += 1
    with pytest.raises(RuntimeError, match="unrecognized edit buffer"):
        adapter.check_expected()
    assert len(reads) == 5

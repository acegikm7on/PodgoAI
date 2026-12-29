import pytest
from podgoai.record.jobs import JobStore, JobRunner


def tasks():
    return [{"id": "a", "phase": "baseline", "kind": "measure"},
            {"id": "b", "phase": "exploring", "kind": "measure"}]


def test_restart_skips_done_and_requires_reconciliation(tmp_path):
    path = tmp_path / "jobs.sqlite"
    s = JobStore(path)
    s.create("job", {"tc": 1}, tasks())
    s.claim("job")
    s.finish("job", "a", {"render": "cached"}, cursor={"next": "b"})
    s.claim("job")
    s.close()
    s = JobStore(path)
    s.recover()
    calls = []
    runner = JobRunner(s, {"measure": lambda t,j: calls.append(t['id']) or {"result": {}}})
    assert runner.run("job")["state"] == "interrupted"
    assert calls == []
    s.reconcile("job","b",confirmed_done=False)
    s.control("job","ready")
    assert runner.run("job")["state"] == "completed"
    assert calls == ["b"]
    assert s.snapshot("job")["cursor"] == {"next": "b"}
    s.close()


def test_dynamic_plan_and_listening_gate(tmp_path):
    s = JobStore(tmp_path / "jobs.sqlite")
    s.create("job", {}, tasks()[:1])
    calls = []
    def measure(t,j):
        calls.append(t['id'])
        return {"result": {}, "next_tasks": [{"id": "listen", "phase": "validating", "kind": "listen"}]}
    runner = JobRunner(s, {"measure": measure, "listen": lambda t,j: {"result": {}, "wait_for_listen": True}})
    assert runner.run("job")["state"] == "awaiting_listen"
    assert calls == ["a"]
    runner.run("job")
    assert calls == ["a"]
    s.control("job","ready")
    assert runner.run("job")["state"] == "completed"
    s.close()


def test_definition_change_and_duplicate_start_do_not_reset_progress(tmp_path):
    s = JobStore(tmp_path / "jobs.sqlite")
    assert s.create("job", {"gain": .2}, tasks())
    s.claim("job"); s.finish("job","a",{})
    assert not s.create("job", {"gain": .2}, tasks())
    assert s.snapshot("job")["tasks"][0]["state"] == "completed"
    with pytest.raises(ValueError):
        s.create("job", {"gain": .1}, tasks())
    s.close()


def test_confirmed_save_is_not_issued_twice_and_pause_blocks_work(tmp_path):
    s = JobStore(tmp_path / "jobs.sqlite")
    s.create("job", {}, [{"id": "save", "phase": "validating", "kind": "save"}])
    s.control("job","paused")
    assert s.claim("job") is None
    s.control("job","ready")
    s.claim("job")
    s.recover()
    s.reconcile("job","save",confirmed_done=True,result={"readback_digest":"expected"})
    def forbidden(*a):
        pytest.fail("confirmed save must not repeat")
    assert JobRunner(s,{"save":forbidden}).run("job")["state"] == "completed"
    s.close()

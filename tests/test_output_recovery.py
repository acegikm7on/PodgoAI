"""Recovery approval and resource ownership, without Windows actions."""
import threading
from types import SimpleNamespace

import pytest
from test_output_measurement import setup, create, inventory
from podgoai.record import output_recovery as recovery, audio_resources
from podgoai.record.jobs import JobStore


@pytest.fixture
def service(setup,monkeypatch):
    job,adapter=create(setup)
    db=setup.store.db.execute("PRAGMA database_list").fetchone()[2]
    busy=[False]
    def set_busy(value):
        if value and busy[0]: return False
        busy[0]=value;return True
    pedal=setup.pedal
    pedal.close=lambda:None
    pedal.open=lambda **k:None
    svc=SimpleNamespace(status=lambda jid:setup.store.snapshot(jid),gate=threading.Lock(),
        lock=threading.Lock(),set_busy=set_busy,store=lambda:JobStore(db),note_work=lambda:None,
        output_session_guard=lambda:None,output_session=lambda b:pedal,session=lambda:pedal,
        output_disconnect=lambda b:None)
    restarted=[]
    from podgoai.record import devices
    monkeypatch.setattr(devices,'refresh_input_devices',lambda: [])
    monkeypatch.setattr(recovery,"instance_state",lambda i:{"InstanceId":i,"Status":"OK"})
    monkeypatch.setattr(recovery,"restart_instance",lambda i:restarted.append(i) or {"device_present":True})
    yield svc,job,adapter,restarted,busy


def staged(service):
    svc,job,*_=service
    assert recovery.recover(svc,job,"release_audio")["ok"]
    assert recovery.recover(svc,job,"refresh_inventory")["ok"]
    assert recovery.recover(svc,job,"reopen_control")["ok"]


def test_restart_waits_for_separate_scoped_approval(service):
    staged(service)
    svc,job,adapter,calls,busy=service
    result=recovery.recover(svc,job,"restart_device",instance_id=r"USB\VID_0E41&PID_4247\SERIAL1",
        physical_pair_confirmed=True)
    assert result["state"]=="approval_pending" and not calls and not busy[0]
    token=result["token"]
    denied=recovery.recover(svc,job,"restart_device",approval_token=token,approved=False)
    assert denied["state"]=="approval_denied" and not calls
    result=recovery.recover(svc,job,"restart_device",approval_token=token,approved=True)
    assert result["state"]=="restart_verified" and len(calls)==1
    assert result["measurement_resumed"] is False
    with pytest.raises(ValueError,match="unconsumed"):
        recovery.recover(svc,job,"restart_device",approval_token=token,approved=True)
    assert len(calls)==1


def test_timeout_stays_uncertain_and_never_automatically_repeats(service,monkeypatch):
    staged(service)
    svc,job,adapter,calls,busy=service
    request=recovery.recover(svc,job,"restart_device",instance_id=r"USB\VID_0E41&PID_4247\SERIAL1",
        physical_pair_confirmed=True)
    def fail(instance): calls.append(instance);raise TimeoutError("UAC/command timed out")
    monkeypatch.setattr(recovery,"restart_instance",fail)
    result=recovery.recover(svc,job,"restart_device",approval_token=request["token"],approved=True)
    assert result["state"]=="outcome_uncertain" and not busy[0]
    with pytest.raises(ValueError):
        recovery.recover(svc,job,"restart_device",approval_token=request["token"],approved=True)
    assert len(calls)==1


@pytest.mark.parametrize("instance",["USBROOT",r"USB\VID_0E41&PID_4247\*",
    r"USB\VID_0E41&PID_0000\SERIAL",r"USB\VID_FFFF&PID_4247\SERIAL",'bad;command'])
def test_restart_rejects_hubs_wrong_devices_and_patterns(service,instance):
    staged(service)
    svc,job,adapter,calls,busy=service
    with pytest.raises(ValueError):
        recovery.recover(svc,job,"restart_device",instance_id=instance,physical_pair_confirmed=True)
    assert not calls and not busy[0]


def test_recovery_requires_prior_stages(service):
    svc,job,adapter,calls,busy=service
    with pytest.raises(ValueError,match="release"):
        recovery.recover(svc,job,"reopen_control")
    assert not busy[0]


def test_failed_control_attempt_is_reported_and_allows_request_not_execution(service):
    svc,job,adapter,calls,busy=service
    recovery.recover(svc,job,"release_audio")
    recovery.recover(svc,job,"refresh_inventory")
    svc.output_session=lambda b: (_ for _ in ()).throw(RuntimeError("control unavailable"))
    assert not recovery.recover(svc,job,"reopen_control")["ok"]
    request=recovery.recover(svc,job,"restart_device",instance_id=r"USB\VID_0E41&PID_4247\SERIAL1",
        physical_pair_confirmed=True)
    assert request["state"]=="approval_pending" and not calls


def test_resources_release_only_the_owning_job():
    calls=[]
    a=SimpleNamespace(active=True,abort=lambda:calls.append("abort-a"),close=lambda:calls.append("close-a"))
    b=SimpleNamespace(active=True,abort=lambda:calls.append("abort-b"),close=lambda:calls.append("close-b"))
    token=audio_resources.JOB.set("a")
    try: audio_resources.register(a)
    finally: audio_resources.JOB.reset(token)
    token=audio_resources.JOB.set("b")
    try: audio_resources.register(b)
    finally: audio_resources.JOB.reset(token)
    try:
        result=audio_resources.release("a")
        assert result["all_registered_released"] and calls==["abort-a","close-a"]
        assert result["device_recovered"] is False
    finally: audio_resources.unregister(b)


def test_inventory_rescan_refuses_other_registered_streams(monkeypatch):
    from podgoai.record import devices
    monkeypatch.setattr(devices,'refresh_input_devices',lambda:pytest.fail('unsafe rescan'))
    stream=SimpleNamespace(active=True)
    token=audio_resources.JOB.set('other-job')
    try:audio_resources.register(stream)
    finally:audio_resources.JOB.reset(token)
    try:
        with pytest.raises(RuntimeError,match='another job'):
            recovery.refresh_audio_inventory()
    finally:audio_resources.unregister(stream)


def test_paused_untracked_stream_also_blocks_portaudio_reset(monkeypatch):
    import sounddevice as sd
    from podgoai.record import devices
    monkeypatch.setattr(sd,'_last_callback',SimpleNamespace(stream=SimpleNamespace(active=False,closed=False)))
    monkeypatch.setattr(devices,'refresh_input_devices',lambda:pytest.fail('paused stream must be preserved'))
    with pytest.raises(RuntimeError,match='still open'):
        recovery.refresh_audio_inventory()


def test_instance_state_empty_output_reports_clear_failure(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(recovery,'ps',lambda *a:SimpleNamespace(returncode=0,stdout=None,stderr=None))
    with pytest.raises(RuntimeError,match='ambiguous Windows device instance'):
        recovery.instance_state(r'USB\VID_0E41&PID_4247\SERIAL1')


def test_restart_process_failure_without_stderr_is_not_a_type_error(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(recovery,'ps',lambda *a:SimpleNamespace(returncode=1,stdout=None,stderr=None))
    with pytest.raises(RuntimeError,match='administrator restart was denied or failed'):
        recovery.restart_instance(r'USB\VID_0E41&PID_4247\SERIAL1')

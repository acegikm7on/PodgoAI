"""No hardware, no Windows processes, no audio streams."""
import threading
from types import SimpleNamespace
import pytest
from podgoai.record.usb_recovery import USBRecovery
from podgoai.record import output_recovery, audio_resources, audio_sessions


@pytest.fixture
def rig(tmp_path, monkeypatch):
    calls=[]; busy=[False]; now=[1000.0]; scheduled=[]
    control=dict(bus=1,address=2,product_id=0x4247,vendor_id=0x0e41,interface=0)
    def set_busy(v):
        if v and busy[0]: return False
        busy[0]=v; return True
    svc=USBRecovery(gate=threading.Lock(),lock=threading.Lock(),set_busy=set_busy,
        guard=lambda:None,disconnect=lambda:calls.append('close'),
        connect=lambda c:calls.append(('open',c['address'])) or {'ok':True,'name':'Original'},
        enumerate_devices=lambda:[control],note_work=lambda:None,directory=tmp_path,
        clock=lambda:now[0], schedule=lambda delay, callback:scheduled.append((delay,callback)))
    monkeypatch.setattr(audio_resources,'has_registered_handles',lambda:False)
    monkeypatch.setattr(audio_sessions,'require_idle',lambda:None)
    monkeypatch.setattr(output_recovery,'instance_state',lambda i:{'InstanceId':i,'Status':'OK'})
    monkeypatch.setattr(output_recovery,'restart_instance',lambda i:calls.append('restart') or {'device_present':True})
    return SimpleNamespace(svc=svc,calls=calls,busy=busy,now=now,control=control,scheduled=scheduled)


def fail(rig):
    def timeout(c): rig.calls.append('failed_open'); raise TimeoutError('handshake timeout')
    rig.svc.connect=timeout
    return rig.svc.run()


def test_no_job_required_one_scoped_reconnect_and_readback(rig):
    r=rig.svc.run()
    assert r['ok'] and r['state']=='control_verified'
    assert rig.calls==['close',('open',2)]
    assert not r['stream_verified'] and not r['measurement_resumed']
    assert r['observed_status']['name']=='Original'
    assert not rig.busy[0]
    assert rig.svc.run(stage='status',recovery_id=r['recovery_id'])==r
    assert len(rig.calls)==2


def test_absent_or_multiple_never_guess(rig):
    rig.svc.enumerate_devices=lambda:[]
    assert rig.svc.run()['state']=='disconnected'
    rig.svc.enumerate_devices=lambda:[rig.control,{**rig.control,'address':3}]
    assert rig.svc.run()['state']=='selection_pending'
    assert rig.calls==[]
    assert rig.svc.run(bus=1,address=3)['ok']
    assert rig.calls[-1]==('open',3)


def test_unsaved_edits_and_foreign_audio_block_before_closing(rig,monkeypatch):
    def dirty(): raise RuntimeError('unsaved edits')
    rig.svc.guard=dirty
    assert rig.svc.run()['state']=='blocked'
    assert not rig.calls and not rig.busy[0]
    rig.svc.guard=lambda:None
    monkeypatch.setattr(audio_resources,'has_registered_handles',lambda:True)
    assert rig.svc.run()['state']=='blocked'
    assert not rig.calls


def test_busy_never_waits_or_touches_device(rig):
    rig.busy[0]=True
    assert rig.svc.run()['state']=='busy'
    assert not rig.calls


def test_failed_reconnect_is_bounded_cooldown_survives_more_requests(rig):
    result=fail(rig)
    assert result['state']=='reconnect_failed'
    assert rig.calls==['close','failed_open','close']
    assert rig.svc.run()['state']=='cooldown'
    assert rig.svc.recent_failure()['error']=='handshake timeout'
    assert rig.calls==['close','failed_open','close']
    rig.now[0]+=31
    assert rig.svc.recent_failure() is None


def test_disconnect_failure_never_opens_or_claims_success(rig):
    def broken(): raise RuntimeError('close failed')
    rig.svc.disconnect=broken
    r=rig.svc.run()
    assert r['state']=='blocked' and 'close failed' in r['error']
    assert not rig.calls and not rig.busy[0]


def approval(rig):
    r=fail(rig)
    return rig.svc.run(stage='restart_device',recovery_id=r['recovery_id'],
        instance_id=r'USB\VID_0E41&PID_4247\SERIAL',physical_pair_confirmed=True)


def test_restart_requires_separate_exact_token_and_is_once_only(rig):
    r=approval(rig)
    assert r['restart']['state']=='approval_pending' and 'restart' not in rig.calls
    # A bad request must not destroy a still-valid approval.
    bad=rig.svc.run(stage='restart_device',recovery_id=r['recovery_id'],approval_token='wrong',approved=True)
    assert 'request_error' in bad and bad['restart']['state']=='approval_pending'
    r=rig.svc.run(stage='restart_device',recovery_id=r['recovery_id'],approval_token=r['restart']['token'],approved=True)
    assert r['state']=='restart_verified' and rig.calls.count('restart')==1
    assert not r['control_verified'] and not r['stream_verified']
    rig.svc.run(stage='restart_device',recovery_id=r['recovery_id'],approval_token=r['restart']['token'],approved=True)
    assert rig.calls.count('restart')==1


def test_uac_timeout_persists_uncertainty_across_service_reload(rig,monkeypatch):
    r=approval(rig)
    def timeout(i): rig.calls.append('restart'); raise TimeoutError('UAC timeout')
    monkeypatch.setattr(output_recovery,'restart_instance',timeout)
    r=rig.svc.run(stage='restart_device',recovery_id=r['recovery_id'],approval_token=r['restart']['token'],approved=True)
    assert r['state']=='restart_outcome_uncertain'
    rig.svc.run(stage='auto',recovery_id=r['recovery_id'])
    assert rig.calls.count('restart')==1
    assert r['restart']['state']=='outcome_uncertain'


@pytest.mark.parametrize('instance',[r'USB\ROOT_HUB\ABC',r'USB\VID_0E41&PID_4247\*',r'USB\VID_0E41&PID_0000\ABC'])
def test_restart_rejects_hubs_wildcards_wrong_product(rig,instance):
    r=fail(rig)
    r=rig.svc.run(stage='restart_device',recovery_id=r['recovery_id'],instance_id=instance,physical_pair_confirmed=True)
    assert 'request_error' in r and 'restart' not in rig.calls


def test_expired_token_does_not_restart(rig):
    r=approval(rig)
    rig.now[0]+=901
    r=rig.svc.run(stage='restart_device',recovery_id=r['recovery_id'],approval_token=r['restart']['token'],approved=True)
    assert 'request_error' in r and 'restart' not in rig.calls


def test_no_record_path_injection(rig):
    with pytest.raises(ValueError): rig.svc.run(stage='status',recovery_id='../other')


def test_mcp_status_soft_recovers_only_read_transport_failure(tmp_path, monkeypatch):
    from podgoai import mcp
    import mcp.server.mcpserver as sdk
    from podgoai.record.experiment_service import ExperimentService
    from podgoai.record.usb_recovery import USBRecovery
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    registered={}
    class Server:
        def __init__(self,*a,**k): pass
        def tool(self):
            def register(f): registered[f.__name__]=f; return f
            return register
        def run(self,**k): pass
    monkeypatch.setattr(sdk,'MCPServer',Server)
    for name in ('configure_logging','ensure_startup_shortcut','ensure_monitor_process','start_idle_watch'):
        monkeypatch.setattr(mcp,name,lambda:None)
    monkeypatch.setattr(mcp,'_run_mcp_with_monitor',lambda server:None)
    monkeypatch.setattr(mcp,'claim_server_slot',lambda:True)
    monkeypatch.setattr(ExperimentService,'recover',lambda self:None)
    monkeypatch.setattr(mcp,'list_devices',lambda:(_ for _ in ()).throw(AssertionError('no hardware')))
    mcp.main()
    assert 'podgo_usb_recover' in registered
    calls=[]
    monkeypatch.setattr(mcp,'_call',lambda fn: {'ok':False,'error':'handshake timeout','connection_recovery_available':True})
    monkeypatch.setattr(USBRecovery,'recent_failure',lambda self:None)
    monkeypatch.setattr(USBRecovery,'run',lambda self,**kw:calls.append(kw) or {
        'control_verified':True,'observed_status':{'ok':True,'name':'Original'},'recovery_id':'test'})
    assert registered['podgo_status']()['name']=='Original'
    assert len(calls)==1
    assert not registered['podgo_status'](auto_recover=False)['ok']
    assert len(calls)==1
    # An ordinary action error must not trigger reconnect or replay.
    monkeypatch.setattr(mcp,'_call',lambda fn:{'ok':False,'error':'invalid preset'})
    assert not registered['podgo_status']()['ok']
    assert len(calls)==1
    # Cooldown is checked before another initial handshake.
    monkeypatch.setattr(USBRecovery,'recent_failure',lambda self:{'error':'timeout','retry_after_s':20})
    monkeypatch.setattr(mcp,'_call',lambda fn:(_ for _ in ()).throw(AssertionError('no new handshake')))
    assert registered['podgo_status']()['usb_recovery']['retry_after_s']==20


def test_selection_question_then_deadline_fallback_without_client_poll(rig):
    rig.svc.enumerate_devices=lambda:[{**rig.control,'address':3},rig.control]
    r=rig.svc.run()
    assert r['state']=='selection_pending' and r['selection']['deadline']==1030
    assert rig.calls==[] and rig.scheduled[0][0]==30
    rig.now[0]+=30
    rig.scheduled[0][1]()
    result=rig.svc.run(stage='status',recovery_id=r['recovery_id'])
    assert result['state']=='control_verified'
    assert rig.calls==['close',('open',2)]
    assert result['selection_result']['basis']=='timeout_heuristic'
    assert result['selection_result']['confidence']=='tie_stable_bus_address'


def test_user_choice_before_deadline_wins_over_timer(rig):
    rig.svc.enumerate_devices=lambda:[rig.control,{**rig.control,'address':3}]
    r=rig.svc.run()
    r=rig.svc.run(recovery_id=r['recovery_id'],bus=1,address=3)
    assert r['control']['address']==3
    rig.now[0]+=30
    rig.scheduled[0][1]()
    assert rig.calls==['close',('open',3)]
    assert r['selection_result']['basis']=='user_choice'


def test_cancel_prevents_delayed_fallback(rig):
    rig.svc.enumerate_devices=lambda:[rig.control,{**rig.control,'address':3}]
    r=rig.svc.run()
    rig.svc.run(stage='cancel',recovery_id=r['recovery_id'])
    rig.now[0]+=31;rig.scheduled[0][1]()
    assert not rig.calls


def test_inventory_change_restarts_question_not_old_guess(rig):
    rig.svc.enumerate_devices=lambda:[rig.control,{**rig.control,'address':3}]
    r=rig.svc.run()
    rig.now[0]+=31
    rig.svc.enumerate_devices=lambda:[{**rig.control,'address':4}]
    rig.scheduled[0][1]()
    result=rig.svc.run(stage='status',recovery_id=r['recovery_id'])
    assert result['state']=='selection_pending' and result['selection']['deadline']==1061
    assert not rig.calls


def test_heuristic_prefers_current_device_over_order(rig):
    preferred={**rig.control,'address':8}
    rig.svc.enumerate_devices=lambda:[rig.control,preferred]
    rig.svc.device_hint=lambda:preferred
    r=rig.svc.run();rig.now[0]+=30;rig.scheduled[0][1]()
    r=rig.svc.run(stage='status',recovery_id=r['recovery_id'])
    assert r['control']['address']==8
    assert 'current_control' in r['selection_result']['reasons']


def dirty_rig(rig):
    state={'dirty':True,'revision':1,'preset':[1,0],'entries':[{'kind':'bypass','slot':1}]}
    def guard():raise RuntimeError('unsaved edits')
    rig.svc.guard=guard
    rig.svc.edit_state=lambda:dict(state)
    rig.svc.device_hint=lambda:rig.control
    return state


def test_unsaved_edits_require_explicit_approval_and_are_retained(rig):
    state=dirty_rig(rig)
    r=rig.svc.run()
    assert r['state']=='edits_approval_pending' and not rig.calls
    token=r['edits_approval']['token']
    rig.now[0]+=31
    r=rig.svc.run(recovery_id=r['recovery_id'])
    assert r['state']=='edits_approval_pending' and not rig.calls
    r=rig.svc.run(recovery_id=r['recovery_id'],edits_approval_token=token,edits_approved=True)
    assert r['state']=='control_verified' and r['session_history_retained']
    assert state['dirty'] and state['entries']==[{'kind':'bypass','slot':1}]
    assert r['edits_approval']['state']=='consumed'


def test_further_edit_invalidates_approval(rig):
    state=dirty_rig(rig);r=rig.svc.run();token=r['edits_approval']['token']
    state['revision']+=1
    r=rig.svc.run(recovery_id=r['recovery_id'],edits_approval_token=token,edits_approved=True)
    assert r['state']=='edits_approval_pending' and r['edits_approval']['token']!=token
    assert not rig.calls


def test_declined_edits_do_not_use_selection_timeout(rig):
    dirty_rig(rig);r=rig.svc.run()
    r=rig.svc.run(recovery_id=r['recovery_id'],edits_approval_token=r['edits_approval']['token'],edits_approved=False)
    assert r['state']=='edits_approval_denied'
    rig.now[0]+=31
    assert rig.svc.run(recovery_id=r['recovery_id'])['state']=='edits_approval_denied'
    assert not rig.calls and not rig.scheduled


def test_same_parameter_edit_advances_stash_revision():
    from podgoai.tone.stash import SessionStash
    stash=SessionStash();stash.remember('gain',{'value':1});before=stash.revision
    stash.remember('gain',{'value':2})
    assert stash.revision>before
    assert stash.entries()==[{'value':1}]


def test_denied_edit_approval_can_be_changed_by_explicit_answer(rig):
    dirty_rig(rig);r=rig.svc.run();token=r['edits_approval']['token']
    rig.svc.run(recovery_id=r['recovery_id'],edits_approval_token=token,edits_approved=False)
    r=rig.svc.run(recovery_id=r['recovery_id'],edits_approval_token=token,edits_approved=True)
    assert r['state']=='control_verified' and r['session_history_retained']
    assert not r['edit_buffer_preservation_verified']


def test_explicit_invalid_device_never_falls_back(rig):
    r=rig.svc.run(bus=1,address=999)
    assert r['state']=='selection_required' and not rig.calls and not rig.scheduled


def test_edit_approval_is_not_permission_for_another_device(rig):
    dirty_rig(rig);r=rig.svc.run();token=r['edits_approval']['token']
    rig.svc.enumerate_devices=lambda:[rig.control,{**rig.control,'address':3}]
    r=rig.svc.run(recovery_id=r['recovery_id'],bus=1,address=3,
                  edits_approval_token=token,edits_approved=True)
    assert r['state']=='edits_device_selection_required' and not rig.calls


def test_edit_approval_expires_without_side_effects(rig):
    dirty_rig(rig);r=rig.svc.run();token=r['edits_approval']['token']
    rig.now[0]+=901
    r=rig.svc.run(recovery_id=r['recovery_id'],edits_approval_token=token,edits_approved=True)
    assert r['state']=='edits_approval_pending' and r['edits_approval']['token']!=token
    assert not rig.calls

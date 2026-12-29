"""Single-output lifecycle and recovery tests. No USB, audio, or UAC calls."""
import copy
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from podgoai.record import output_job as out, device_binding as binding, output_levels as levels
from podgoai.record.jobs import JobStore
from podgoai.preset import editor, l6helix


def inventory(audio_route="wdm-ks"):
    if audio_route == "asio":
        return {"controls":[{"bus":1,"address":2,"product_id":0x4247}],
            "inputs":[{"index":7,"name":"POD Go ASIO","host":"ASIO","hostapi":1,"inputs":4}],
            "outputs":[{"index":7,"name":"POD Go ASIO","host":"ASIO","hostapi":1,"outputs":4}],
            "inventory_id":"stable-asio", "stream_opened":False}
    return {"controls":[{"bus":1,"address":2,"product_id":0x4247}],
        "inputs":[{"index":4,"name":"POD Go","host":"WDM-KS","hostapi":2,"inputs":4}],
        "outputs":[{"index":5,"name":"POD Go","host":"WDM-KS","hostapi":2,"outputs":4}],
        "inventory_id":"stable", "stream_opened":False}


class Pedal:
    def __init__(self):
        fixture = Path(__file__).parent/"fixtures/spec02_knob.bin"
        self.raw = l6helix.parse_blob(l6helix.extract_blob(fixture.read_bytes()))
        self.slot, self.name = 0,"Original"
        from podgoai.preset.preset import load_pgp
        from podgoai.preset.local_data import default_preset_path
        blank,_=editor.PresetEditor.from_pgp(load_pgp(default_preset_path()))
        self.saved = {0:("Original",copy.deepcopy(self.raw)),4:("New Preset",blank.preset)}
        self.calls=[]
        self.device=self
        self.info=SimpleNamespace(bus=1,address=2,product_id=0x4247)
        self.last_write_outcome=None
        self.cleanup_failure=False
    def active_preset(self): return copy.deepcopy(self.raw)
    def status(self):
        from podgoai.tone.common import describe_preset
        return describe_preset(self.active_preset(),1,self.slot,self.name)
    def read_input_source(self):
        from podgoai.preset.catalog import input_source_name
        value=editor.PresetEditor(self.active_preset()).input_source()
        return {"source":input_source_name(value),"value":value}
    def set_input_source(self, source):
        from podgoai.preset.catalog import input_source_value
        self.calls.append(("input",source))
        ed=editor.PresetEditor(self.active_preset());ed.set_input_source(input_source_value(source));self.raw=ed.preset
        return {"ok":True}
    def set_snapshot(self,n):
        self.calls.append(("snapshot",n))
        ed=editor.PresetEditor(self.active_preset());ed.recall_snapshot_locally(n);self.raw=ed.preset
        return {"ok":True}
    def set_bypass(self,slot,on):
        self.calls.append(("bypass",slot,on))
        ed=editor.PresetEditor(self.active_preset());ed.set_bypass(slot,on);self.raw=ed.preset
        return {"ok":True}
    def list_presets(self,*a):
        return {"ok":True,"presets":[{"slot":0,"name":"Original"},{"slot":4,"name":self.saved.get(4,("New Preset",))[0]}]}
    def save_preset(self,name=None,setlist=None,slot=None):
        slot=self.slot if slot is None else slot
        self.calls.append(("save",slot,name))
        self.saved[slot]=(name or self.name,copy.deepcopy(self.raw))
        return {"ok":True,"saved":True}
    def recall(self,setlist,slot):
        self.calls.append(("recall",slot))
        self.name,self.raw=copy.deepcopy(self.saved[slot]);self.slot=slot
        return {"ok":True}
    def import_pgp(self,path,setlist,slot):
        from podgoai.preset.preset import load_pgp
        self.calls.append(("import",slot))
        ed,_=editor.PresetEditor.from_pgp(load_pgp(Path(path)))
        self.raw,self.name=ed.preset,"New Preset"
        self.saved[slot]=(self.name,copy.deepcopy(self.raw))
        if self.cleanup_failure: raise RuntimeError("cleanup outcome uncertain")
        return {"ok":True,"saved":True}


def seed_takes(tmp_path, names=("one","two","three"), slot_label="01A", slot=0):
    from podgoai.record import takes as take_store
    rows=[]
    for index,name in enumerate(names):
        rows.append({
            "id": name,
            "created": f"2026-01-01T00:00:{index:02d}+00:00",
            "path": str(tmp_path/f"{name}.wav"),
            "presets": [{"setlist":"user","slot":slot,"slot_label":slot_label,"name":"Original"}],
        })
    (tmp_path/"takes.json").write_text(json.dumps({"takes":rows}),encoding="utf-8")
    return rows


@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES",str(tmp_path))
    monkeypatch.setattr(binding,"inventory",inventory)
    from podgoai.record import ab_capture,reamp,audio_sessions
    takes={"one":np.sin(np.arange(4800)*.03).astype("float32")*.1,
           "two":np.sin(np.arange(9600)*.04).astype("float32")*.2,
           "three":np.sin(np.arange(14400)*.02).astype("float32")*.15}
    seed_takes(tmp_path)
    monkeypatch.setattr(ab_capture,"load_di",lambda take: ({},takes[take],48000))
    monkeypatch.setattr(audio_sessions,"require_idle",lambda: {"query_complete":True})
    calls=[]
    def render(di,rate,i,o,timings):
        calls.append((len(di),i,o))
        timings.update(actual_stream_rate=48000,stream_opened=True,stream_closed=True)
        return np.concatenate([di*.8,np.zeros(round(rate*1.5),dtype="float32")])
    monkeypatch.setattr(reamp,"reamp_di",render)
    store=JobStore(tmp_path/"queue.sqlite")
    yield SimpleNamespace(store=store,pedal=Pedal(),renders=calls,takes=takes,render=render,path=tmp_path)
    store.close()


def create(setup,job_id="job123456789",**kw):
    d=out.validate({"kind":"measure_output","takes":["one","two","three"],
        "external_token":"fixed-tonex","preflight":False,**kw})
    setup.store.create(job_id,d,out.plan(d))
    adapter=out.OutputAdapter(setup.pedal,setup.store,job_id,d)
    return job_id,adapter


def test_input_restored_even_when_foreign_edit_prevents_full_restore(setup, monkeypatch):
    from podgoai.record import reamp

    original_input = setup.pedal.read_input_source()["source"]

    def render(*args, **kwargs):
        audio = setup.render(*args, **kwargs)
        setup.pedal.raw.body[7][987] = True
        return audio

    monkeypatch.setattr(reamp, "reamp_di", render)
    job, adapter = create(setup, preflight=False)
    result = out.run(setup.store, job, adapter)
    assert result["state"] == "recovery_required"
    assert setup.pedal.read_input_source()["source"] == original_input, adapter.receipt("recovery")
    assert setup.pedal.raw.body[7][987]
    assert adapter.receipt("input-source-restore")["readback_verified"]
    capture = adapter.receipt("unverified-capture:capture-0")
    assert Path(capture["cache"]).is_file()
    assert not capture["state"]["readback_verified"]


def test_sync_markers_detect_delay_and_reject_disagreement():
    from podgoai.record.reamp import marker_alignment, sync_markers

    rate = 48000
    played, _, positions, markers = sync_markers(np.zeros(rate, dtype=np.float32), rate)
    delay = 1776
    recorded = np.pad(played, (delay, rate // 4))
    result = marker_alignment(recorded, rate, positions, markers)
    assert result["verified"] and result["lag_samples"] == delay
    cut = positions[1]
    drifted = np.r_[recorded[:cut], np.zeros(96), recorded[cut:]]
    assert not marker_alignment(drifted, rate, positions, markers)["verified"]


def test_multiple_inputs_one_output_each_and_original_restored(setup):
    job,adapter=create(setup)
    original=out.native_id(setup.pedal.raw)
    result=out.run(setup.store,job,adapter)
    assert result["state"]=="completed", [(t["id"],t["error"]) for t in result["tasks"] if t["error"]]
    assert len(setup.renders)==3
    assert setup.pedal.slot==0 and out.native_id(setup.pedal.raw)==original
    report=out.summary(result,setup.store)
    assert report["measurement"]["di_input"]["files"]==3
    assert report["measurement"]["final_output"]["mode_10ms"]["valid"]
    assert report["recovery"]["output_restore"]["readback_verified"]
    assert report["source_preset_saved"] is False
    assert not any(c[0] in ("snapshot","save","import") for c in setup.pedal.calls)


def test_compatible_output_cache_does_not_replay(setup):
    job,a=create(setup)
    assert out.run(setup.store,job,a)["state"]=="completed"
    job,a=create(setup,"secondjob")
    result=out.run(setup.store,job,a)
    assert result["state"]=="completed" and len(setup.renders)==3
    assert all(t["result"]["reused_output"] for t in result["tasks"] if t["kind"]=="output_capture")
    assert a.receipt("readiness")["stream_verified"] is False


def test_wip_configuration_is_scoped_and_cleanup_returns_original(setup):
    job,a=create(setup,enabled={"1":False},source_slot="01A")
    original=out.native_id(setup.pedal.raw)
    result=out.run(setup.store,job,a)
    assert result["state"]=="completed"
    assert setup.pedal.slot==0 and out.native_id(setup.pedal.raw)==original
    assert a.receipt("work")["released"]
    assert len(a.receipt("work")["name"].encode())<=16
    assert not any(c[0]=="save" and c[1]==0 for c in setup.pedal.calls)
    assert setup.pedal.saved[4][0]=="New Preset"


def test_cleanup_ack_loss_is_verified_by_storage_readback_without_replay(setup):
    setup.pedal.cleanup_failure=True
    job,a=create(setup,enabled={"1":False})
    result=out.run(setup.store,job,a)
    assert result["state"]=="completed" and setup.pedal.slot==0
    assert a.receipt("recovery")["output_restore"]["readback_verified"]
    assert a.receipt("recovery")["output_cleanup"]["readback_verified"]
    renders=len(setup.renders)
    a.persist("abort",{"reason":"resume_recovery"})
    setup.pedal.cleanup_failure=False
    result=out.run(setup.store,job,a)
    assert setup.pedal.slot==0 and len(setup.renders)==renders
    assert a.receipt("work")["released"]
    assert len([c for c in setup.pedal.calls if c[0]=="import"])==1


def test_stream_error_is_not_retried_and_recovery_is_independent(setup,monkeypatch):
    from podgoai.record import reamp
    count=[]
    def fail(*args): count.append(1);raise RuntimeError("Error opening Stream -9996")
    monkeypatch.setattr(reamp,"reamp_di",fail)
    job,a=create(setup)
    result=out.run(setup.store,job,a)
    assert result["state"]=="blocked_device" and len(count)==1
    assert a.receipt("recovery")["output_restore"]["readback_verified"]
    assert a.receipt("readiness")["stream_verified"] is False
    a.persist("abort",{"reason":"resume"})
    out.run(setup.store,job,a)
    assert len(count)==1


def test_communication_warning_stops_before_audio(setup,monkeypatch):
    original=setup.pedal.set_input_source
    def unstable(source):
        result=original(source)
        setup.pedal.last_write_outcome={"readback_verified":True,"refresh_acknowledged":False}
        return result
    monkeypatch.setattr(setup.pedal,"set_input_source",unstable)
    job,a=create(setup)
    result=out.run(setup.store,job,a)
    assert result["state"]=="blocked_device" and not setup.renders
    assert a.receipt("communication")["unstable"]
    assert a.receipt("recovery")["output_restore"]["readback_verified"]


def test_abort_refuses_to_discard_unrecognized_edit_buffer(setup):
    job,a=create(setup,enabled={"1":False})
    state=setup.store.snapshot(job)
    a.prepare({},state);a.configure({},state)
    setup.pedal.raw.body[99]="user change"
    a.persist("abort",{"reason":"user_abort"})
    result=out.run(setup.store,job,a)
    assert result["state"]=="recovery_required"
    assert setup.pedal.slot==4 and setup.pedal.raw.body[99]=="user change"
    assert not any(c[0]=="import" for c in setup.pedal.calls)


def test_render_budget_reserved_before_stream_open(setup):
    job,a=create(setup,max_render_attempts=1)
    result=out.run(setup.store,job,a)
    assert result["state"]=="blocked_device" and len(setup.renders)==1
    assert a.receipt("attempts")["reserved"]==1


def test_preflight_is_separate_from_three_full_measurements(setup):
    job,a=create(setup,preflight=True)
    assert out.run(setup.store,job,a)["state"]=="completed"
    assert len(setup.renders)==4
    assert a.receipt("attempts")["phases"]=={"preflight":1,"measurement":3}


def test_invalid_audio_never_becomes_valid_levels(setup,monkeypatch):
    from podgoai.record import reamp
    monkeypatch.setattr(reamp,"reamp_di",lambda *a: np.zeros(10))
    job,a=create(setup)
    result=out.run(setup.store,job,a)
    assert result["state"]=="blocked_device"
    assert out.summary(result,setup.store)["measurement"] is None


def test_input_change_rejects_resume(setup):
    job,a=create(setup)
    a.prepare({},setup.store.snapshot(job))
    setup.takes["one"][0]+=.01
    with pytest.raises(RuntimeError,match="input contents changed"):
        a.prepare({},setup.store.snapshot(job))


def test_pooled_levels_are_sample_weighted_not_mean_db():
    a=levels.levels(np.full(480,.1),48000)
    b=levels.levels(np.full(1440,.2),48000)
    pooled=levels.pooled([a,b])
    assert pooled["rms_dbfs"]==pytest.approx(10*np.log10((.01+3*.04)/4))
    assert pooled["mode_10ms"]["dbfs"]==pytest.approx(20*np.log10(.2))
    silent=levels.pooled([levels.levels(np.zeros(480),48000)])
    assert silent["valid"] is False and silent["rms_dbfs"] is None


def test_unrelated_audio_endpoint_keeps_inventory_and_is_not_selectable(monkeypatch):
    from podgoai.pedal import usb_transport
    from podgoai.record import devices

    control = usb_transport.DeviceInfo(0x0E41, 0x4247, "POD Go", 0, 1, 129, bus=1, address=3)
    pedal = {"name": "ASIO POD Go", "host": "ASIO", "hostapi": 0, "index": 4, "inputs": 4, "outputs": 4}
    other = {**pedal, "name": "Virtual Audio", "index": 5, "inputs": 8, "outputs": 8}
    endpoints = [pedal]
    monkeypatch.setattr(usb_transport, "list_devices", lambda: [control])
    monkeypatch.setattr(devices, "list_input_devices", lambda: list(endpoints))
    monkeypatch.setattr(devices, "list_output_devices", lambda: list(endpoints))

    before = binding.inventory("asio")
    selected = binding.select(before)
    endpoints.append(other)
    after = binding.inventory("asio")
    # Stored jobs and capture cache keys depend on this identity.
    assert after == before
    assert binding.resolve(selected, after) == selected
    choice = {"inventory_id": after["inventory_id"], "bus": 1, "address": 3,
              "input": 5, "output": 5, "physical_pair_confirmed": True}
    with pytest.raises(ValueError):
        binding.select(after, choice)


def test_ambiguous_pair_never_uses_first_device():
    report=inventory();report["controls"].append({"bus":1,"address":3,"product_id":0x4247})
    with pytest.raises(ValueError,match="ambiguous"):binding.select(report)
    choice={"inventory_id":"stable","bus":1,"address":3,"input":4,"output":5,"physical_pair_confirmed":True}
    selected=binding.select(report,choice)
    assert selected["control"]["address"]==3
    changed=copy.deepcopy(report);changed["inventory_id"]="different"
    with pytest.raises(ValueError,match="topology changed"):binding.resolve(selected,changed)


def test_invalid_job_definition_rejected_before_device_writes(setup):
    for extra in ({"enabled":{"1":False},"isolate":False},{"snapshot":4},{"max_render_attempts":0}):
        with pytest.raises(ValueError):out.validate({"takes":["one"],"external_token":"fixed",**extra})
    assert not setup.pedal.calls


def test_foreign_stored_work_slot_is_not_reset_and_returns_original(setup):
    job,a=create(setup,enabled={"1":False})
    state=setup.store.snapshot(job)
    a.prepare({},state);a.configure({},state);a.restore({},state)
    foreign=copy.deepcopy(setup.pedal.saved[4][1]);foreign.body[99]="another job"
    setup.pedal.saved[4]=("Other work",foreign)
    with pytest.raises(RuntimeError,match="no longer belongs"):
        a.cleanup({},state)
    assert setup.pedal.slot==0
    assert setup.pedal.saved[4][1].body[99]=="another job"
    assert not any(c[0]=="import" for c in setup.pedal.calls)


def test_interrupted_copy_can_return_using_its_write_ahead_receipt(setup):
    job,a=create(setup,enabled={"1":False})
    a.prepare({},setup.store.snapshot(job))
    with setup.store.db:
        setup.store.db.execute("DELETE FROM receipts WHERE id=?",('output:'+job+':owner',))
    assert setup.pedal.slot==4
    assert a.restore({},setup.store.snapshot(job))["readback_verified"]
    assert setup.pedal.slot==0


def test_one_service_worker_runs_and_recovery_resume_does_not_open_audio(setup):
    from podgoai.record.experiment_service import ExperimentService
    db=setup.store.db.execute("PRAGMA database_list").fetchone()[2]
    busy=[False]
    def set_busy(value):
        if value and busy[0]: return False
        busy[0]=value;return True
    service=ExperimentService(lambda:setup.pedal,threading.Lock(),threading.Lock(),set_busy,
        lambda:None,lambda:{"fingerprint":"driver1"},notifier=lambda e:None,path=db,
        output_session=lambda b:setup.pedal)
    result=service.start({"kind":"measure_output","takes":["one","two","three"],
        "external_token":"fixed","preflight":False},"servicejob")
    assert result["state"]=="running"
    service.worker.join(20)
    assert not service.worker.is_alive() and not busy[0]
    report=service.status("servicejob")
    assert report["state"]=="completed", report
    assert report["summary"]["measurement"]["new_outputs"]==3
    assert report["performance"]["runs"]
    commands=[r for r in report["receipts"] if ':command:' in r['id']]
    assert commands and all('completion_received' in json.loads(r['payload']) for r in commands)


def test_restore_failure_and_cleanup_failure_are_independent(setup,monkeypatch):
    job,a=create(setup,enabled={"1":False})
    a.prepare({},setup.store.snapshot(job));a.configure({},setup.store.snapshot(job))
    a.persist("abort",{"reason":"test"})
    monkeypatch.setattr(a,"restore",lambda *args: (_ for _ in ()).throw(RuntimeError("return failed")))
    monkeypatch.setattr(a,"cleanup",lambda *args: pytest.fail("cleanup must not precede verified return"))
    result=out.run(setup.store,job,a)
    assert result["state"]=="recovery_required"
    assert a.receipt("recovery")["output_restore"]["error"]=="return failed"
    assert a.receipt("recovery")["output_cleanup"]["error"]=="original recovery pending"


def test_explicit_retry_keeps_completed_inputs_and_does_not_repeat_them(setup,monkeypatch):
    from podgoai.record.experiment_service import ExperimentService
    from podgoai.record import reamp
    db=setup.store.db.execute("PRAGMA database_list").fetchone()[2]
    busy=[False]
    def set_busy(value):
        if value and busy[0]: return False
        busy[0]=value;return True
    attempts=[]
    def render(*args):
        attempts.append(1)
        if len(attempts)==2: raise RuntimeError('Error opening Stream -9996')
        return setup.render(*args)
    monkeypatch.setattr(reamp,'reamp_di',render)
    service=ExperimentService(lambda:setup.pedal,threading.Lock(),threading.Lock(),set_busy,
        lambda:None,lambda:{'fingerprint':'fixed'},notifier=lambda e:None,path=db,
        output_session=lambda b:setup.pedal)
    service.start({'kind':'measure_output','takes':['one','two','three'],
        'external_token':'fixed','preflight':False},'retryjob')
    service.worker.join(20)
    result=service.status('retryjob')
    assert result['state']=='blocked_device'
    assert len([t for t in result['tasks'] if t['kind']=='output_capture' and t['state']=='completed'])==1
    assert service.retry_output_measurement('retryjob')['state']=='running'
    service.worker.join(20)
    assert service.status('retryjob')['state']=='completed'
    assert len(attempts)==4  # 3 successful files plus ONE failed attempt, not a new full round


def test_default_named_slot_with_custom_contents_is_never_overwritten(setup):
    foreign=copy.deepcopy(setup.pedal.raw)
    setup.pedal.saved[4]=('New Preset',foreign)
    job,a=create(setup,enabled={'1':False})
    result=out.run(setup.store,job,a)
    assert result['state'] != 'completed' and setup.pedal.slot == 0
    assert not any(c[0] in ('save', 'import') for c in setup.pedal.calls)
    assert a.receipt('work') is None
    assert a.receipt('failure')['category'] == 'work_slot_exhausted'
    assert out.native_id(setup.pedal.saved[4][1]) == out.native_id(foreign)


def test_blank_slot_reserved_by_another_output_job_is_not_reused(setup):
    setup.store.write_receipt('output:other:work', 'other', 'pending_copy',
                              {'slot': 4, 'released': False})
    job, adapter = create(setup, enabled={'1': False})

    assert out.run(setup.store, job, adapter)['state'] != 'completed'
    assert adapter.receipt('slot-search') == [{'slot': 4, 'result': 'owned_by_another_job'}]
    assert not any(call[0] in ('save', 'import') for call in setup.pedal.calls)


def test_fx_loop_only_mode_bypasses_effects_after_snapshot_selection(setup):
    job,a=create(setup,chain_mode='fx_loop_only',snapshot=1)
    result=out.run(setup.store,job,a)
    assert result['state']=='completed',[(t['id'],t['error']) for t in result['tasks'] if t['error']]
    expected=a.receipt('expected')
    on=[int(slot) for slot,value in expected['enabled'].items() if value]
    assert len(on)==1
    assert setup.pedal.status()['chain'][on[0]]['model'] in ('HD2_FXLoopMono1','HD2_FXLoopStereo1_2')
    first_snapshot=next(i for i,c in enumerate(setup.pedal.calls) if c[0]=='snapshot')
    first_bypass=next(i for i,c in enumerate(setup.pedal.calls) if c[0]=='bypass')
    assert first_snapshot < first_bypass


def test_new_names_are_checked_before_write_and_existing_long_names_preserved():
    from podgoai.tone.clone import validate_new_preset_name
    from podgoai.tone.common import ControlError
    assert validate_new_preset_name('WIP 01A abcdefgh')=='WIP 01A abcdefgh'
    with pytest.raises(ControlError,match='16 UTF-8'):
        validate_new_preset_name('WIP 01A much too long name')
    with pytest.raises(ControlError):validate_new_preset_name('한글이름으로아주길게만든이름')
    existing='Existing long name kept'
    assert validate_new_preset_name(existing,existing)==existing


def test_clipped_di_is_rejected_before_any_write(setup):
    setup.takes['one'][0]=.9995
    job,a=create(setup)
    result=out.run(setup.store,job,a)
    assert result['state']=='blocked_device' and not setup.pedal.calls and not setup.renders
    assert a.receipt('failure')['category']=='state_or_input_contract'


def test_binding_id_cannot_be_forged_to_reuse_another_device_cache():
    chosen=binding.select(inventory())
    chosen['device_id']='different-device-cache'
    with pytest.raises(ValueError,match='binding identity'):
        binding.resolve(chosen,inventory())


def test_ui_selection_cursor_does_not_fail_source_restore(setup,tmp_path):
    """body[6].98 is edit-buffer focus; recall may change it without tone changes."""
    import msgpack
    from podgoai.preset.l6helix import parse_body
    job,adapter=create(setup,enabled={"8":False,"9":False})
    origin_state=setup.pedal.status()
    raw=copy.deepcopy(setup.pedal.raw)
    folder=tmp_path/"output"/job; folder.mkdir(parents=True)
    path=folder/"original.msgpack"
    path.write_bytes(msgpack.packb(raw.body, use_bin_type=True))
    frozen=out.native_id(raw)
    origin={"slot":0,"state":origin_state,"native_id":frozen,
            "clone_id":out.native_id(raw,True),"backup":str(path),"input_source":"Guitar"}
    adapter.persist("origin",origin)
    # Simulate post-recall focus change only (FX Loop index 5 -> Simple EQ index 2).
    setup.pedal.raw.body[6]={"98":2,"26":0}
    assert out.native_id(setup.pedal.raw)!=origin["native_id"]
    assert out.tone_equivalent(setup.pedal.raw, parse_body(msgpack.unpackb(path.read_bytes(), strict_map_key=False)))
    restored=adapter.restore_source_buffer(origin)
    assert restored["native_id"]==out.native_id(setup.pedal.raw)
    assert origin["native_id"]==frozen
    assert origin["device_native_id"]==restored["native_id"]
    assert out.native_id(out.read_origin_backup(origin))==frozen
    assert adapter.restore_source_buffer(origin)["native_id"]==restored["native_id"]
    assert adapter.receipt("source-ui-selection")["ignored_body_keys"]==[2,6]


def test_equivalent_live_hash_does_not_replace_backup_identity(setup,tmp_path):
    """Controller row order may differ. The backup file hash stays the one that was captured."""
    import msgpack
    job,adapter=create(setup,enabled={"8":False,"9":False})
    raw=setup.pedal.raw
    raw.body[4]=[None]*12
    raw.body[4][11]=[
        {0:7,1:{0:11,2:0.0,3:1.0,4:0,5:10,6:{29:5}}},
        {0:2,1:{0:11,2:0.0,3:1.0,4:1,5:9,6:{29:1}}},
    ]
    folder=tmp_path/"output"/job; folder.mkdir(parents=True)
    path=folder/"original.msgpack"
    path.write_bytes(msgpack.packb(raw.body, use_bin_type=True))
    frozen=out.native_id(raw)
    origin={"slot":0,"state":setup.pedal.status(),"native_id":frozen,
            "clone_id":out.native_id(raw,True),"backup":str(path),"input_source":"Guitar"}
    adapter.persist("origin",origin)
    raw.body[4][11].reverse()
    assert out.native_id(raw)!=frozen
    assert out.buffer_equivalent(raw, out.read_origin_backup(origin))
    restored=adapter.restore_source_buffer(origin)
    assert origin["native_id"]==frozen
    assert origin["device_native_id"]==restored["native_id"]
    assert out.native_id(out.read_origin_backup(origin))==frozen
    raw.body[4][11][0][1][6][29]=4
    with pytest.raises(RuntimeError, match="source differences exceed verified scalar repair"):
        adapter.restore_source_buffer(origin)
    diff=adapter.receipt("source-native-diff")
    assert diff["backup_native_id"]==frozen
    assert diff["fields"]
    assert any(item["path"].startswith("body.4") for item in diff["fields"])
    assert origin["native_id"]==frozen


def test_source_slot_rejects_wrong_dedicated_di_at_intake(setup):
    seed_takes(setup.path, names=("one",), slot_label="01B", slot=1)
    with pytest.raises(ValueError, match="measurement slot 01A"):
        out.validate({"kind":"measure_output","takes":["one"],"external_token":"fixed",
                      "source_slot":"01A","preflight":False})


def test_prepare_rejects_other_preset_di_when_source_slot_omitted(setup):
    seed_takes(setup.path, names=("one","two","three"), slot_label="01B", slot=1)
    d=out.validate({"kind":"measure_output","takes":["one"],"external_token":"fixed","preflight":False})
    setup.store.create("prep-di",d,out.plan(d))
    adapter=out.OutputAdapter(setup.pedal,setup.store,"prep-di",d)
    # Pedal active slot is 01A (slot 0); tagged DIs are 01B.
    with pytest.raises(ValueError, match="measurement slot 01A"):
        adapter.prepare({},setup.store.snapshot("prep-di"))
    assert not any(c[0] in ("save","import","bypass") for c in setup.pedal.calls)


def test_di_refs_resolve_and_refuse_mixed_presets(setup):
    from podgoai.record.takes import resolve_di_refs
    seed_takes(setup.path, names=("a1","a2","a3"), slot_label="01A", slot=0)
    assert resolve_di_refs([{"preset":"01A","di":2}])==["a2"]
    rows=json.loads((setup.path/"takes.json").read_text(encoding="utf-8"))["takes"]
    rows.append({"id":"b1","created":"2026-01-02T00:00:00+00:00","path":str(setup.path/"b1.wav"),
                 "presets":[{"setlist":"user","slot":1,"slot_label":"01B","name":"Other"}]})
    (setup.path/"takes.json").write_text(json.dumps({"takes":rows}),encoding="utf-8")
    with pytest.raises(ValueError, match="mix dedicated DI presets"):
        resolve_di_refs([{"preset":"01A","di":1},{"preset":"01B","di":1}])


def test_common_di_is_accepted_for_any_slot(setup):
    from podgoai.record.takes import assign_presets, require_dedicated_dis, resolve_di_refs
    seed_takes(setup.path, names=("one","two"), slot_label="01B", slot=1)
    assign_presets("two", [{"slot_label":"common"}])
    assert require_dedicated_dis(["two"], "01A") == "01A"
    assert require_dedicated_dis(["two"]) is None
    assert require_dedicated_dis(["one","two"]) == "01B"
    with pytest.raises(ValueError, match="measurement slot 01A"):
        require_dedicated_dis(["one","two"], "01A")
    assert resolve_di_refs([{"preset":"COMMON","di":1},{"preset":"01B","di":1}]) == ["two","one"]
    d=out.validate({"kind":"measure_output","takes":["two"],"external_token":"fixed",
                    "source_slot":"01A","preflight":False})
    setup.store.create("common-di",d,out.plan(d))
    adapter=out.OutputAdapter(setup.pedal,setup.store,"common-di",d)
    adapter.prepare({},setup.store.snapshot("common-di"))
    assert adapter.receipt("origin")["slot"] == 0


def test_refresh_writes_job_path_and_keeps_prior_job_audio(setup):
    first,a1=create(setup,job_id="job-old")
    out.run(setup.store,first,a1)
    capture=next(t for t in setup.store.snapshot(first)["tasks"] if t["kind"]=="output_capture")
    old_path=Path(capture["result"]["cache"])
    with np.load(old_path,allow_pickle=False) as cached:
        old_audio=cached["output"].copy()
    # Change the render so a refresh produces different bytes.
    from podgoai.record import reamp
    def louder(di,rate,i,o,timings):
        timings.update(actual_stream_rate=48000,stream_opened=True,stream_closed=True)
        return np.concatenate([di*1.5,np.zeros(round(rate*1.5),dtype="float32")])
    setup.renders.clear()
    monkeypatch_reamp=reamp
    original=monkeypatch_reamp.reamp_di
    monkeypatch_reamp.reamp_di=louder
    try:
        second,a2=create(setup,job_id="job-new",refresh=True,refresh_reason="user asked for new 01A capture")
        out.run(setup.store,second,a2)
    finally:
        monkeypatch_reamp.reamp_di=original
    new_capture=next(t for t in setup.store.snapshot(second)["tasks"] if t["kind"]=="output_capture")
    new_path=Path(new_capture["result"]["cache"])
    assert new_capture["result"]["reused_output"] is False
    assert "jobs" in new_path.parts and "job-new" in new_path.parts
    assert new_path != old_path
    with np.load(old_path,allow_pickle=False) as cached:
        assert np.array_equal(cached["output"], old_audio)
    with np.load(new_path,allow_pickle=False) as cached:
        assert not np.array_equal(cached["output"], old_audio)

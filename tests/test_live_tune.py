import copy,json
from types import SimpleNamespace
import numpy as np
import pytest
from podgoai.record.live_audio import LoopAudio,LevelController
from podgoai.record.live_tune import validate,plan,FastScalar,LiveAdapter,run_job
from podgoai.record.jobs import JobStore


def definition():
    return validate({'kind':'live_tune','direct_source':True,'takes':['one','two','three'],
                     'source_slot':'01B','source_name':'Guitar','slot':1,'bounds':[.5,.9],
                     'context_off_slots':[8,9]})


def test_live_callback_wraps_many_loops_and_ring_has_no_usb_calls():
    h=LoopAudio(np.array([.1,.2,.3],dtype='float32'),rate=1)
    data=np.zeros((12,4),dtype='float32');data[:,0]=np.arange(12)
    output=np.ones((12,4),dtype='float32')
    h.callback(data,output,12,None,None)
    assert h.position()==12 and np.all(output[:,:2]==0)
    assert output[:,2]==pytest.approx(np.tile([.1,.2,.3],4))
    assert output[:,3]==pytest.approx(output[:,2])
    assert h.read(4,12)==pytest.approx(np.arange(4,12))
    with pytest.raises(RuntimeError):h.read(3,12)


def test_level_controller_converges_and_is_bounded():
    c=LevelController(.7,.5,.9)
    for _ in range(20):
        error=(c.value-.62)*15
        before=c.value;c.next(error)
        assert .5<=c.value<=.9 and abs(c.value-before)<=.02001
    assert abs((c.value-.62)*15)<=c.tolerance
    with pytest.raises(ValueError):c.next(float('nan'))


def test_direct_authorization_is_required_and_pilot_is_honest_about_scope():
    d=definition();d['direct_source']=False
    with pytest.raises(ValueError,match='authorization'):validate(d)
    d=definition();d['parameter']='Tone'
    with pytest.raises(ValueError,match='Tone ESC'):validate(d)
    assert definition()['save'] is False


def test_fast_scalar_resolves_symbol_and_does_not_replay(monkeypatch):
    from podgoai.preset import editor
    calls=[];receipts=[]
    fake=SimpleNamespace(_block_param_names=lambda slot:['Tone','Gain','Level'],block_index=lambda slot:17,
                         param_follows_snapshot=lambda slot,index:False)
    monkeypatch.setattr(editor,'PresetEditor',lambda raw:fake)
    dev=SimpleNamespace(active_preset=lambda:None,set_param_once=lambda *args:calls.append(args) or True)
    p=SimpleNamespace(device=dev)
    actor=FastScalar(p,1,'Level',receipts.append);actor.set(.68)
    assert calls[0][:2]==(17,2) and len(calls)==1
    assert [r['state'] for r in receipts]==['pending','acknowledged']


def test_single_scalar_device_path_never_retries_uncertainty(monkeypatch):
    from podgoai.pedal import device
    p=device.PodGo.__new__(device.PodGo);messages=[]
    p._require_write_session=lambda:SimpleNamespace(send_write=lambda msg:messages.append(msg) or b'')
    monkeypatch.setattr(device,'_write_ok',lambda data:False)
    assert p.set_param_once(7,2,.68) is False
    assert len(messages)==1 and messages[0][101][28]==2 and messages[0][101][26]==0


def test_recovery_resume_never_reopens_audio(tmp_path):
    store=JobStore(tmp_path/'jobs.sqlite');d=definition();store.create('j',d,plan(d));store.claim('j')
    store.uncertain('j','live',RuntimeError('process interruption'))
    store.write_receipt('live:j:original','j','recorded',{'original':'buffer'})
    recovered=[]
    adapter=SimpleNamespace(recover_only=lambda original:recovered.append(original) or {'recovered':True},
                            run=lambda *args:pytest.fail('recovery reopened the live stream'))
    result=run_job(store,'j',adapter)
    assert result['state']=='completed' and recovered==[{'original':'buffer'}]
    store.close()


@pytest.mark.parametrize('shutdown_fails',[False,True])
def test_stream_failure_restores_original_knob_and_route_without_saving(tmp_path,monkeypatch,shutdown_fails):
    from podgoai.record import live_tune as live
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    class P:
        def __init__(self):
            self.device=self;self.saved=0;self.input='Guitar'
            self.chain=[{'slot':i,'empty':True,'model':None,'enabled':False,'params':{}} for i in range(10)]
            for slot,model in [(1,'HD2_DistScream808Mono'),(8,'HD2_DelayVintageDigitalStereoV2'),(9,'HD2_ReverbPlate')]:
                self.chain[slot]={'slot':slot,'empty':False,'model':model,'enabled':True,'params':{'Level':.7} if slot==1 else {}}
        def status(self):return {'setlist':1,'slot':1,'slot_label':'01B','name':'Guitar','snapshot':0,
                               'chain':copy.deepcopy(self.chain),'input':{'@input':{'source':self.input}},'output':{}}
        def active_preset(self):return SimpleNamespace(body={})
        def set_bypass(self,s,e):self.chain[s]['enabled']=e
        def set_bypass_many(self,slots,e):
            for s in slots:self.set_bypass(s,e)
        def set_input_source(self,s):self.input=s
        def set_param(self,s,name,v):self.chain[s]['params'][name]=v
    p=P();store=JobStore(tmp_path/'jobs.sqlite');d=definition();store.create('j',d,plan(d))
    monkeypatch.setattr(live,'quick_input',lambda ids:(np.ones(1000)*.1,[]))
    if shutdown_fails:
        class BrokenStream:
            def open(self):return self
            def wait_to(self,*args):raise RuntimeError('simulated stream fail')
            def close(self):raise RuntimeError('simulated close fail')
        monkeypatch.setattr(live,'LoopAudio',lambda *a:BrokenStream())
    else:
        monkeypatch.setattr(live,'LoopAudio',lambda *a:SimpleNamespace(open=lambda:(_ for _ in ()).throw(RuntimeError('simulated stream fail'))))
    # The test reverb symbol is mapped explicitly; production uses actual catalog categories.
    from podgoai.preset import catalog
    monkeypatch.setattr(catalog,'display_category',lambda name:'Delay' if 'Delay' in name else 'Reverb')
    adapter=LiveAdapter(p,store,'j',d)
    with pytest.raises(RuntimeError,match='recovery required' if shutdown_fails else 'simulated stream fail'):
        adapter.run(None,store.snapshot('j'))
    assert p.input=='Guitar' and p.chain[1]['params']['Level']==.7 and p.chain[1]['enabled']
    assert not p.chain[8]['enabled'] and not p.chain[9]['enabled'] and p.saved==0
    receipt=store.receipt('live:j:restoration');assert json.loads(receipt['payload'])['verified']
    store.close()

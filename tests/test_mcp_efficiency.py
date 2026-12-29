import copy
from types import SimpleNamespace
import pytest
from podgoai.tone.common import ControlError
from podgoai.record.status_summary import compact_status
from podgoai.record.optimize import read_sides
from podgoai.record.work_reset import verified_reset

def test_compact_status_preserves_failures_and_does_not_mutate_evidence():
    raw={'id':'x','state':'completed','tasks':[{'id':'r','state':'completed','result':{'wave':[1]*10000}}],
         'receipts':[{'payload':'x'*10000}], 'performance':{'totals':{'attempts':3},'runs':[{'spans':[1]*1000}]},
         'summary':{'conditions_passed':False,'listening_adopted':False,'best_candidate':{
          'parameters':{'Output':.7},'assessment':{'feasible':False,'constraint_violations':['level']},
          'clips':[{'measurement_valid':False,'clip_samples':3,'event_level':{'valid':False,'reason':'alignment','events':[1]*1000}}]}}}
    before=copy.deepcopy(raw); result=compact_status(raw)
    assert raw==before and len(str(result))<2000
    assert result['summary']['conditions_passed'] is False
    row=result['summary']['best_candidate']['clips'][0]
    assert row['measurement_valid'] is False and row['clip_samples']==3
    assert row['event_level']['reason']=='alignment'

def test_current_a_snapshot_is_read_without_rewriting_it():
    class Pedal:
        current=0
        def __init__(self): self.writes=[]
        def status(self): return {'snapshot':self.current,'chain':[]}
        def set_snapshot(self,i): self.writes.append(i);self.current=i;return self.status()
    p=Pedal(); a,b=read_sides(p,0,1)
    assert (a['snapshot'],b['snapshot'],p.current)==(0,1,0)
    assert p.writes==[1,0]

@pytest.mark.parametrize('wrong_buffer,wrong_stored',[(False,False),(True,False),(False,True)])
def test_uncertain_reset_is_not_replayed_or_saved_on_mismatch(monkeypatch,wrong_buffer,wrong_stored):
    from podgoai.record import output_job
    monkeypatch.setattr(output_job,'native_id',lambda p,clone:p.body)
    monkeypatch.setattr(output_job,'blank_template',lambda p:('default','default'))
    class Pedal:
        def __init__(self):
            self.slot=3; self.body='wip'; self.imports=0;self.saves=0
            self.device=SimpleNamespace(active_preset=lambda:SimpleNamespace(body=self.body),list_setlists=lambda:["Factory","User"])
        def status(self): return {'setlist':1,'slot':self.slot,'name':'New Preset'}
        def import_pgp(self,*args):
            self.imports+=1;self.body='bad' if wrong_buffer else 'default'
            raise TimeoutError('outcome uncertain')
        def save_preset(self,**kwargs): self.saves+=1;return {'saved':True}
        def recall(self,setlist,slot):
            self.slot=int(slot) if isinstance(slot,int) else 3
            if self.slot==3 and wrong_stored:self.body='bad'
            return self.status()
    p=Pedal(); listed={'presets':[{'slot':0},{'slot':3}]}
    if wrong_buffer or wrong_stored:
        with pytest.raises((TimeoutError,ControlError)):verified_reset(p,'default','User','01D',listed)
    else:
        r=verified_reset(p,'default','User','01D',listed)
        assert r['storage_verified'] and r['recovered_uncertain_write']
    assert p.imports==1 and p.saves==(0 if wrong_buffer else 1)


def test_large_full_status_is_lossless_artifact_not_oversized_sse(tmp_path):
    import json,hashlib
    from pathlib import Path
    from podgoai.record.status_summary import status_response
    raw={'id':'unsafe/../id','state':'completed','summary':{},
         'receipts':[{'payload':'x'*200000}]}
    response=status_response(raw,'full',tmp_path)
    artifact=response['full_result'];path=Path(artifact['path'])
    assert path.parent==tmp_path and json.loads(path.read_bytes())==raw
    assert hashlib.sha256(path.read_bytes()).hexdigest()==artifact['sha256']
    assert len(json.dumps(response))<2000
    assert status_response(raw,'full',tmp_path)==response

"""One-knob direct-buffer live Level control, within the single durable MCP owner.

No preset clone/save/model replacement. First production pilot is Level only;
Tone ESC must not be claimed verified by this implementation.
"""
import copy,json,math,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from podgoai.record.live_audio import LoopAudio,LevelController
from podgoai.record.jobs import JobRunner
from podgoai.record.performance import span,count
from podgoai.record.takes import takes_dir

KIND='live_tune'


def validate(raw):
    d=copy.deepcopy(raw)
    if d.get('direct_source') is not True:raise ValueError('direct-source edit-buffer tuning requires explicit authorization')
    if d.get('parameter','Level')!='Level':raise ValueError('live pilot currently supports Level; Tone ESC is not yet hardware-validated')
    if not d.get('takes') or len(d['takes'])!=len(set(d['takes'])):raise ValueError('unique immutable takes required')
    if not isinstance(d.get('slot'),int) or not 0<=d['slot']<10:raise ValueError('chain slot required')
    if not d.get('source_slot') or not d.get('source_name'):raise ValueError('source slot and name required')
    d.setdefault('bounds',[.0,1.]);lo,hi=d['bounds']
    if not (0<=lo<hi<=1):raise ValueError('invalid knob bounds')
    d.setdefault('max_seconds',60);d.setdefault('max_updates',12);d.setdefault('tolerance_lu',.25)
    if not 10<=d['max_seconds']<=180 or not 1<=d['max_updates']<=30:raise ValueError('live pilot budgets exceeded')
    d.setdefault('tolerance_db',d['tolerance_lu'])  # Deprecated API alias.
    if not .05<=d['tolerance_db']<=1.:raise ValueError('invalid dB tolerance')
    d.setdefault('context_off_slots',[])
    if any(type(x)!=int or not 0<=x<10 or x==d['slot'] for x in d['context_off_slots']):raise ValueError('invalid context bypass slots')
    d.update(kind=KIND,parameter='Level',save=False)
    from podgoai.record.comparison_spec import attach_job
    return attach_job(d)


def plan(d):return [dict(id='live',phase='exploring',kind='live_tune')]


def quick_input(ids):
    from podgoai.record.ab_capture import load_di
    from podgoai.record.montage import patches
    from podgoai.record.reamp import resample
    pieces=[];segments=[];cursor=0
    for tid in ids:
        _,dry,rate=load_di(tid);start,end=patches(dry,rate,2.)[0]
        x=resample(dry[start:end],rate,48000).copy();fade=min(480,len(x)//2)
        x[:fade]*=np.linspace(0,1,fade);x[-fade:]*=np.linspace(1,0,fade)
        pieces.append(x);segments.append({'take_id':tid,'start':start,'end':end,'loop_start':cursor});cursor+=len(x)
    return np.concatenate(pieces),segments


class FastScalar:
    def __init__(self,pedal,slot,param,write_receipt):
        from podgoai.preset.editor import PresetEditor
        self.pedal=pedal;self.slot=slot;self.param=param;self.journal=write_receipt
        self.raw=pedal.device.active_preset();editor=PresetEditor(self.raw)
        self.index=editor._block_param_names(slot).index(param)
        self.wire=editor.block_index(slot);self.assigned=editor.param_follows_snapshot(slot,self.index)
    def set(self,value):
        value=float(np.float32(value));self.journal({'state':'pending','value':value})
        start=time.perf_counter()
        if self.assigned:
            result=self.pedal.set_param(self.slot,self.param,value)
            if not result.get('ok'):raise RuntimeError('assigned scalar rejected')
        elif not self.pedal.device.set_param_once(self.wire,self.index,value):
            # Absolute scalar: reconcile uncertain outcome before doing anything else.
            actual=self.pedal.status()['chain'][self.slot]['params'][self.param]
            if abs(actual-value)>.0001:raise RuntimeError('live scalar uncertain; fresh readback differs')
        elapsed=time.perf_counter()-start
        self.journal({'state':'acknowledged','value':value,'command_seconds':elapsed,'readback_each_write':self.assigned})
        return elapsed


class LiveAdapter:
    def __init__(self,pedal,store,job_id,definition,observer=None):
        self.pedal,self.store,self.job_id,self.d,self.observer=pedal,store,job_id,definition,observer
    def receipt(self,key,payload):self.store.write_receipt('live:'+self.job_id+':'+key,self.job_id,'recorded',payload)
    def check(self):
        if self.store.snapshot(self.job_id)['state'] in ('paused','cancelled'):raise RuntimeError('live job cancelled')
    def restore(self,original,value):
        p=self.pedal;d=self.d
        now=p.status()
        if now['slot_label']!=original['slot_label'] or now['name']!=original['name']:raise RuntimeError('original identity changed; restoration refused')
        if [x.get('model') for x in now['chain']]!=[x.get('model') for x in original['chain']]:raise RuntimeError('models changed during live tuning')
        if abs(now['chain'][d['slot']]['params'][d['parameter']]-value)>.0001:p.set_param(d['slot'],d['parameter'],value)
        for slot in [d['slot'],*d['context_off_slots']]:
            wanted=False if slot in d['context_off_slots'] else original['chain'][slot]['enabled']
            if now['chain'][slot]['enabled']!=wanted:p.set_bypass(slot,wanted)
        source=((original.get('input') or {}).get('@input') or {}).get('source')
        if not source:raise RuntimeError('original input source is unknown')
        p.set_input_source(source)
        after=p.status()
        expected=copy.deepcopy(original);expected['chain'][d['slot']]['params'][d['parameter']]=value
        for slot in d['context_off_slots']:expected['chain'][slot]['enabled']=False
        from podgoai.record.comparison_spec import _canonical
        for field in ('chain','input','output','snapshot'):
            if _canonical(after.get(field))!=_canonical(expected.get(field)):
                raise RuntimeError('live final readback mismatch: '+field)
        self.receipt('restoration',{'verified':True,'kept_value':value,'original_input_restored':True,
                                  'context_off_slots':d['context_off_slots'],'source_saved':False})
        return after
    def recover_only(self,original):
        value=original['chain'][self.d['slot']]['params'][self.d['parameter']]
        state=self.restore(original,value)
        return {'recovered':True,'audio_retried':False,'source_saved':False,'state':state}
    def run(self,task,job):
        p=self.pedal;d=self.d;rate=48000;slot=d['slot'];original=p.status()
        if original['slot_label']!=d['source_slot'] or original['name']!=d['source_name']:
            raise ValueError('active source differs before direct-buffer tuning')
        initial=original['chain'][slot]['params'][d['parameter']]
        if not d['bounds'][0]<=initial<=d['bounds'][1]:raise ValueError('initial knob lies outside authorized bounds')
        from podgoai.preset import catalog
        for context_slot in d['context_off_slots']:
            category=catalog.display_category(original['chain'][context_slot]['model'])
            if category not in ('Delay','Reverb'):raise ValueError('context-off permission is limited to Delay/Reverb')
        from podgoai.preset.editor import PresetEditor
        raw=p.device.active_preset();folder=takes_dir()/'live'/self.job_id;folder.mkdir(parents=True,exist_ok=True)
        import msgpack
        (folder/'before.msgpack').write_bytes(msgpack.packb(raw.body,use_bin_type=True))
        self.receipt('original',original)
        if self.observer:self.observer(original,d)
        audio=None;best=initial;passed=False;rows=[];writes=[];final_report=None;started=time.perf_counter()
        from podgoai.record.audio_resources import JOB
        resource_token=JOB.set(self.job_id)
        try:
            if d['context_off_slots']:p.set_bypass_many(d['context_off_slots'],False)
            p.set_input_source('USB 3/4');p.set_bypass(slot,False)
            di,segments=quick_input(d['takes']);self.receipt('input',{'segments':segments,'loop_seconds':len(di)/rate})
            audio=LoopAudio(di,rate).open();count('continuous_stream_opens')
            stream_started=time.perf_counter()
            from podgoai.analyze.event_level import measure as event_level, METRIC
            with span('audio.playback_capture',mode='continuous_live_loop'):
                audio.wait_to(rate,self.check)
                test=audio.read(max(0,audio.position()-rate//2),audio.position())
                if np.max(np.abs(test),initial=0)<=1e-7:raise RuntimeError('continuous stream opened but no processed signal; stop without retry')
                start=audio.position();audio.wait_to(start+len(di),self.check);reference=audio.read(start,start+len(di))
                ref=np.empty(len(di),dtype=float);ref[(np.arange(len(di))+start)%len(di)]=reference
                from podgoai.analyze.alignment import residual_delay
                baseline_alignment=residual_delay(di,ref,rate)
                if not baseline_alignment['verified']:raise RuntimeError('live DI onset alignment unverified')
                aligned_di=np.roll(di,int(baseline_alignment['lag_samples']))
                self.receipt('alignment',baseline_alignment)
                p.set_bypass(slot,True)
                actor=FastScalar(p,slot,d['parameter'],lambda row:self.receipt('last-write',row))
                controller=LevelController(initial,*d['bounds'],tolerance=d['tolerance_db'])
                value=initial;generation=0;after=audio.position()+audio.delay_samples+round(.25*rate)
                errors=[];future=None;last_submit=0;consecutive=0
                def evaluate(data,end,gen,current):
                    begin=time.perf_counter();phase=(np.arange(len(data))+end-len(data))%len(ref)
                    measured=event_level(aligned_di[phase],ref[phase],data,rate)
                    if not measured['valid']:return None
                    return {'sample_end':end,'generation':gen,'value':current,
                            'error_db':measured['attack_common_sustain_db'],'level_metric':METRIC,
                            'event_level':measured,'analysis_seconds':time.perf_counter()-begin,
                            'peak':float(np.max(np.abs(data)))}
                with ThreadPoolExecutor(max_workers=1,thread_name_prefix='live-loudness') as executor:
                    while time.perf_counter()-stream_started<d['max_seconds'] and len(writes)<d['max_updates']:
                        self.check()
                        if audio.errors:raise RuntimeError('live callback errors: '+str(audio.errors))
                        if not audio.stream.active:raise RuntimeError('live stream stopped')
                        end=audio.position()
                        if future and future.done():
                            row=future.result();future=None
                            if row and row['generation']==generation:
                                if row['peak']>=.999:raise RuntimeError('live processed output clips')
                                errors.append(row['error_db']);errors=errors[-5:];rows.append(row)
                                median=float(np.median(errors));consecutive=consecutive+1 if abs(median)<=d['tolerance_db'] else 0
                                if consecutive>=6:break
                                if len(errors)>=3:
                                    next_value=controller.next(median)
                                    if abs(next_value-value)>=.009:
                                        latency=actor.set(next_value);value=next_value;generation+=1;errors=[]
                                        writes.append({'value':value,'command_seconds':latency,'applied_after_sample':audio.position()})
                                        after=audio.position()+audio.delay_samples+round(.25*rate)
                                        self.receipt('progress',{'updates':writes,'recent':rows[-8:]})
                        if future is None and end-round(2*rate)>=after and end-last_submit>=round(.1*rate):
                            begin=max(0,end-round(2*rate))
                            future=executor.submit(evaluate,audio.read(begin,end),end,generation,value);last_submit=end
                        time.sleep(.02)
                # Continuous playback remains open for final fixed-parameter validation.
                validate_start=audio.position()+audio.delay_samples+round(.25*rate)
                audio.wait_to(validate_start+len(di),self.check)
                b=audio.read(validate_start,validate_start+len(di));a=ref[(np.arange(len(di))+validate_start)%len(ref)]
                dry=aligned_di[(np.arange(len(di))+validate_start)%len(di)]
                from podgoai.analyze.standard_perceptual import report
                final_report=report(a,b,dry,rate)
                final_report['event_level']=event_level(dry,a,b,rate)
                final_report['default_level_metric']=METRIC
                db=final_report['event_level'].get('attack_common_sustain_db')
                passed=bool(final_report['event_level']['valid'] and db is not None and abs(db)<=.5 and np.max(np.abs(b))<.999)
                if passed:best=value
            self.receipt('stream',{'route':audio.route,'samplerate':rate,'delay_samples':audio.delay_samples,
                                  'callback_frames':audio.position(),'errors':audio.errors,'stream_opens':1})
        finally:
            close_error=None
            try:
                if audio:audio.close()
            except Exception as exc:
                close_error=exc
            finally:JOB.reset(resource_token)
            try:
                # Stream shutdown failure must never skip original-buffer recovery.
                after_state=self.restore(original,initial if close_error else (best if passed else initial))
                if close_error:raise RuntimeError('live stream shutdown failed: '+str(close_error))
            except Exception as exc:
                self.receipt('recovery',{'verified':False,'error':str(exc),'original':original})
                error=RuntimeError('live recovery required: '+str(exc));error.details={'state':'recovery_required'};raise error
        return {'result':{'execution_completed':True,'conditions_passed':passed,'initial_value':initial,
            'kept_value':best if passed else initial,'parameter':d['parameter'],'source_saved':False,'session_unsaved':True,
            'clone_created':False,'updates':writes,'measurements':rows,'final_perceptual':final_report,
            'elapsed_seconds':time.perf_counter()-started,'final_state':after_state,
            'level_metric':'attack_common_sustain',
            'scope':'bounded live Level pilot; no Tone extremum-seeking claim','stream_opens':1}}


def run_job(store,job_id,adapter):
    job=store.snapshot(job_id);task=job['tasks'][0]
    if task['state']=='uncertain':
        entry=store.receipt('live:'+job_id+':original')
        if entry:
            recovered=adapter.recover_only(json.loads(entry['payload']))
            store.reconcile(job_id,task['id'],confirmed_done=True,result=recovered)
        else:store.reconcile(job_id,task['id'],confirmed_done=False)
    return JobRunner(store,{'live_tune':adapter.run}).run(job_id)

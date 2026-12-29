"""Persistent TC1/TC2/TC3 execution behind one MCP worker."""
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from podgoai.record.jobs import JobRunner, JobStore
from podgoai.record.takes import takes_dir
from podgoai.record.performance import timed, span, CURRENT as PERFORMANCE
from podgoai.record.analysis_pipeline import measure_batch


def database():
    return takes_dir() / "experiments.sqlite"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def validate(definition):
    d = copy.deepcopy(definition)
    if "profile" in d:
        raise ValueError("bundled project profiles are not available; provide the job inputs directly")
    if d.get('note_selection'):
        note=d['note_selection']
        if d.get('tc')!='tc1' or note.get('parent') not in d.get('takes',[]) or not note.get('id'):
            raise ValueError('invalid single note selection')
        if d.get('use_short_clips',True):
            raise ValueError('single note comparison requires use_short_clips=false')
    if 'use_short_clips' in d and not isinstance(d['use_short_clips'],bool):
        raise ValueError('use_short_clips must be boolean')
    d['target']=dict(d.get('target') or {})
    d['target'].setdefault('level_metric','attack_common_sustain')
    from podgoai.record.feature_target import validate_target
    validate_target(d['target'])
    limits=d.get('budgets',{})
    if not isinstance(limits,dict): raise ValueError('budgets must be an object')
    for name,value in limits.items():
        if name.startswith('max_') and (isinstance(value,bool) or not isinstance(value,int) or value<0):
            raise ValueError('budget must be a nonnegative integer: '+name)
    if not isinstance(d.get('parallel_analysis',False),bool):
        raise ValueError('parallel_analysis must be boolean')
    if d.get('comparison_spec'):
        from podgoai.record.comparison_spec import parse_comparison_spec
        parsed=parse_comparison_spec(d['comparison_spec'])
        for name in ('snapshot_a','snapshot_b','takes'):
            if name in d and d[name]!=parsed[name]: raise ValueError('comparison_spec conflicts with '+name)
            d[name]=parsed[name]
        if parsed.get('external_context'):
            if d.get('external_context') is not None and d['external_context']!=parsed['external_context']:
                from podgoai.record.measurement_cache import context_token
                if context_token('',d['external_context'])!=context_token('',parsed['external_context']):
                    raise ValueError('comparison_spec conflicts with external_context')
            d['external_context']=parsed['external_context']
        if parsed.get('validation_chain') and d.get('tc')!='tc1':
            raise ValueError('automatic real-use chain validation currently requires TC1')
    if not isinstance(d.get('assume_exclusive_owner',True),bool): raise ValueError('assume_exclusive_owner must be boolean')
    if d['target'].get('level_metric')=='bs1770' or d['target'].get('tone_metric')=='visqol_nsim':
        d.setdefault('strategy','grid_01')
        if d.get('tc')=='tc1' and d['strategy']!='grid_01':
            raise ValueError('BS1770/ViSQOL currently uses measured grid_01, not the legacy linear predictor')
    d.setdefault('purpose','optimize')
    if d.get('tc')=='tc1' and d['purpose']=='optimize':
        mode=d.get('objective_mode','feature_ranges')
        if mode not in ('feature_ranges','level_shape'):
            raise ValueError('unknown objective_mode')
        if not d.get('target_confirmed') or (mode=='feature_ranges' and not d.get('target',{}).get('feature_ranges')):
            raise ValueError('optimization target pending: calibrate/listen before optimize')
        required=d.get('required_features', [])
        if not isinstance(required, list) or any(not isinstance(name, str) for name in required):
            raise ValueError('required_features must list feature names')
        missing=set(required)-set(d['target'].get('feature_ranges',{})) if mode=='feature_ranges' else set()
        if missing:
            raise ValueError('missing required feature ranges: '+', '.join(sorted(missing)))
    if d.get('strategy') == 'grid_01' and d.get('tc') != 'tc1':
        raise ValueError('grid_01 requires TC1')
    if d['purpose'] not in ('calibration','optimize','route_check'):
        raise ValueError('purpose must be route_check, calibration or optimize')
    if d.get("tc") not in ("tc1", "tc2", "tc3"):
        raise ValueError("tc must be tc1, tc2 or tc3")
    if (not isinstance(d.get("takes"), list) or not d["takes"]
            or any(not isinstance(take, str) or not take.strip() for take in d["takes"])):
        raise ValueError("takes must list user-selected immutable DI ids")
    work_slot = d.get("work_slot")
    if not isinstance(work_slot, str) or not work_slot.strip():
        raise ValueError("work_slot must be an explicit user-selected slot")
    from podgoai.record.measurement_cache import context_token
    d['external_token']=context_token(d.get('external_token',''),d.get('external_context'))
    if not isinstance(d.get('external_token'),str) or not d['external_token'].strip():
        raise ValueError('external_token must identify the fixed external chain context')
    d['external_token']=d['external_token'].strip()
    if not isinstance(d.get("save_wip", False), bool):
        raise ValueError("save_wip must be a boolean")
    if d['tc'] == 'tc1':
        fixed_gain = d.get('fixed_gain')
        if (isinstance(fixed_gain, bool) or not isinstance(fixed_gain, (int, float))
                or not math.isfinite(float(fixed_gain)) or not 0 <= float(fixed_gain) <= 1):
            raise ValueError('TC1 requires an explicit fixed_gain read from the current 808 state (0..1)')
    else:
        if not isinstance(d.get('slot'), int) or not d.get('candidates'):
            raise ValueError("tc2/tc3 require slot and explicit approved parameter candidates")
        keys=set(d['candidates'][0])
        if any(set(c)!=keys for c in d['candidates']):
            raise ValueError("all candidates must specify the same approved knobs")
        for candidate in d['candidates']:
            if not isinstance(candidate, dict) or not candidate or not all(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1 for v in candidate.values()):
                raise ValueError("candidate knob values must be finite 0..1")
        if d['tc']=='tc2' and not d.get('target'):
            raise ValueError("tc2 requires explicit level/timbre target; sustain is ranked separately")
    levels = d.get('input_db', [0.0])
    if not levels or any(not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>24 for v in levels):
        raise ValueError("input_db must be finite within +/-24 dB")
    if d['tc']!='tc1' and len(d['candidates'])*len(d['takes'])*len(levels)>d.get('max_measurements',24):
        raise ValueError('candidate/input plan exceeds max_measurements')
    if d['tc']=='tc1' and levels != [0.0] and levels != [0]:
        raise ValueError('run TC3 input conditions as a separate validation job')
    if 'finalization' in d:
        from podgoai.record.finalization import validate_finalization
        validate_finalization(d)
    if 'sustain_search' in d:
        from podgoai.record.sustain_search import validate_search
        validate_search(d, levels)
    d['input_db'] = levels
    d.setdefault('snapshot_a',0); d.setdefault('snapshot_b',1)
    if d['snapshot_a'] == d['snapshot_b']:
        raise ValueError("distinct A/B snapshots required")
    from podgoai.record.comparison_spec import attach_job
    return attach_job(d)


def intake(definition):
    """The single validation path for every job kind: kind checks, then the shared job block."""
    kind = definition.get('kind')
    if kind == 'measure_output':
        from podgoai.record.output_job import validate as check, plan as planner
    elif kind == 'live_tune':
        from podgoai.record.live_tune import validate as check, plan as planner
    elif kind == 'tone_job':
        from podgoai.record.tone_job import validate as check, plan as planner
    elif kind == 'tone_profile':
        from podgoai.record.tone_profile_job import validate as check, plan as planner
    else:
        check, planner = validate, plan
    d = check(definition)
    if not isinstance(d.get('job'), dict) or 'same_di_required' not in d['job']:
        raise RuntimeError('job kind did not attach the normalized job block')
    return d, planner


def resolve_slot(job, state):
    """The one tested block named by the job; refuses a model or parameter mismatch."""
    changes = job['allowed_changes']
    slots = {c['slot'] for c in changes}
    if len(slots) != 1:
        raise ValueError('job must name exactly one tested block')
    models = {c['expected_model'] for c in changes} - {None}
    slot = next(iter(slots))
    blocks = {b.get('slot'): b for b in state.get('chain') or [] if not b.get('empty')}
    if slot is None:
        found = [s for s, b in blocks.items() if b.get('model') in models]
        if len(found) != 1:
            raise ValueError('model_mismatch: expected exactly one block of '+'/'.join(sorted(models)))
        slot = found[0]
    block = blocks.get(slot) or {}
    if models and block.get('model') not in models:
        raise ValueError(f"model_mismatch: slot {slot} holds {block.get('model')}, expected {'/'.join(sorted(models))}")
    for c in changes:
        if c['kind'] == 'param' and c['param'] not in (block.get('params') or {}):
            raise ValueError(f"unknown_parameter: {c['param']} is not on slot {slot}")
    return slot


def plan(d):
    tasks=[dict(id='prepare',phase='prepared',kind='prepare')]
    tasks.append(dict(id='audio-preflight',phase='prepared',kind='preflight'))
    from podgoai.record.comparison_spec import job_of
    strategy=job_of(d)['profile']['strategy']
    if d['purpose']=='route_check':
        pass
    elif d['purpose']=='calibration':
        tasks.append(dict(id='calibration',phase='baseline',kind='calibration'))
    elif strategy=='local_search':
        tasks.append(dict(id='optimize',phase='exploring',kind='optimize'))
    elif strategy=='sustain_search':
        tasks.append(dict(id='sustain-search', phase='exploring', kind='round'))
    else:
        for i,params in enumerate(d['candidates']):
            tasks.append(dict(id=f'round-{i}',phase='exploring',kind='round',payload={'parameters':params}))
    if d['purpose']=='optimize' and (d.get('comparison_spec') or {}).get('validation_chain'):
        tasks.append(dict(id='real-use-validation',phase='validating',kind='validate_chain'))
    tasks.append(dict(id='review',phase='validating',kind='review'))
    if d.get('finalization'):
        tasks.extend([
            dict(id='target-apply', phase='applying', kind='target_apply'),
            dict(id='work-cleanup', phase='cleaning', kind='work_cleanup'),
        ])
    return tasks


class ExperimentFailure(RuntimeError):
    def __init__(self,result):
        super().__init__(result.get('error','optimization failed'))
        self.details=result


class LoggedPedal:
    def __init__(self,pedal,audit): self.pedal,self.audit=pedal,audit
    def __getattr__(self,name):
        value=getattr(self.pedal,name)
        if not callable(value): return value
        def invoke(*args,**kwargs):
            if self.audit: self.audit({'command':name,'arguments':args,'keywords':kwargs,'status':'pending'})
            try:
                with span("device.command", command=name):
                    result=value(*args,**kwargs)
                if isinstance(result,dict) and result.get('ok') is False:
                    raise RuntimeError(result.get('error') or name+' failed')
                if self.audit: self.audit({'command':name,'status':'success','result':result})
                return result
            except Exception as exc:
                if self.audit: self.audit({'command':name,'status':'failure','error':str(exc)})
                raise
        return invoke


class DeviceAdapter:
    def __init__(self, pedal, store, job_id, definition, audit=None):
        self.pedal,self.store,self.job_id,self.d,self.audit=LoggedPedal(pedal,audit),store,job_id,definition,audit

    def call(self, command, *args):
        return getattr(self.pedal,command)(*args)

    @property
    def job(self):
        from podgoai.record.comparison_spec import job_of
        return job_of(self.d)

    @property
    def profile(self):
        return self.job['profile']

    def param_names(self):
        return [c['param'] for c in self.job['allowed_changes'] if c['kind']=='param']

    def tested_slot(self, job=None):
        job = job or self.store.snapshot(self.job_id)
        prepared = next((t['result'] for t in job['tasks']
                         if t['kind']=='prepare' and t['state']=='completed'), None)
        if prepared and prepared.get('tested_slot') is not None:
            return prepared['tested_slot']
        return resolve_slot(self.job, jstate(job))

    def state(self):
        state=self.call('status')
        if state.get('setlist')!=1:
            raise ValueError('only User setlist is allowed')
        name=str(state.get('name',''))
        expected=((self.d.get('comparison_spec') or {}).get('work_slot') or {}).get('name')
        if name!='New Preset' and (not name.startswith('WIP ') or (expected and name!=expected)):
            raise ValueError('active name is neither New Preset nor the expected WIP')
        if not expected and name!='New Preset' and self.d.get('work_slot') and state.get('slot_label') != self.d['work_slot']:
            raise ValueError('active work slot differs from job definition')
        job=self.store.snapshot(self.job_id) if self.store else None
        completed=[t for t in (job or {}).get('tasks',[]) if t['kind']=='prepare' and t['state']=='completed']
        if completed:
            original=completed[0]['result']['state']
            real=next((t.get('result') for t in (job or {}).get('tasks',[]) if t['kind']=='validate_chain' and t['state']=='completed'),None)
            if real and real.get('state_b'): original=real['state_b']
            from podgoai.record.optimize import _rest
            slot=self.tested_slot(job)
            allowed=set(self.param_names())
            if _rest(state['chain'],slot)!=_rest(original['chain'],slot):
                raise ValueError('fixed chain changed')
            old=original['chain'][slot]; now=state['chain'][slot]
            if old.get('model_id')!=now.get('model_id'):
                raise ValueError('tested model changed')
            for name,value in old.get('params',{}).items():
                if name not in allowed and now.get('params',{}).get(name)!=value:
                    raise ValueError('fixed knob changed: '+name)
        return state

    def audio_inputs(self):
        from podgoai.record.ab_capture import load_di
        note=self.d.get('note_selection')
        for parent in ([note['parent']] if note else self.d['takes']):
            _,di,rate=load_di(parent)
            take_id=parent
            if note:
                from podgoai.record.note_selection import selected_audio
                di=selected_audio(note,di,rate)
                take_id=note['id']
            yield take_id,parent,di,rate

    def inputs(self):
        for take_id,parent,di,rate in self.audio_inputs():
            for db in self.d['input_db']:
                samples=np.asarray(di,dtype=np.float32)*10**(db/20)
                if not np.all(np.isfinite(samples)) or np.max(np.abs(samples),initial=0)>=1:
                    raise ValueError('derived DI clips; input condition rejected')
                content=hashlib.sha256(samples.tobytes()).hexdigest()
                yield {'take_id':take_id+':input:'+content[:20], 'di':samples, 'samplerate':rate,
                       'parent':parent,'input_db':db,'sha256':content}

    def prepare(self,t,j):
        state=self.state()
        prep_report = None
        if self.d.get('comparison_spec'):
            from podgoai.record.comparison_spec import prepare_comparison
            prep_report = prepare_comparison(
                self.pedal,
                self.d['comparison_spec'],
                apply=bool(self.d.get('apply_comparison_spec', True)),
                verify=True,
            )
            if not prep_report.get('ready'):
                raise ValueError('comparison_spec preparation not ready: ' + json.dumps(prep_report.get('verification'), default=str))
        from podgoai.record.optimize import read_sides, _rest, check_chain, _loops, _enabled_amp_cab
        a,b=read_sides(self.pedal,self.d['snapshot_a'],self.d['snapshot_b'])
        checks=self.profile['preconditions']
        if 'fixed_gain_chain' in checks:
            problem=check_chain(a,b,self.profile['fixed'].get('Gain'))
            if problem: raise ValueError(problem)
        # Model and parameter names are compared before any computed value is used.
        slot=resolve_slot(self.job,b) if self.job['allowed_changes'] else None
        if 'amp_cab_off' in checks and (_enabled_amp_cab(a['chain']) or _enabled_amp_cab(b['chain'])):
            raise ValueError('amp/cab must be off')
        if 'single_enabled_fx_loop' in checks and (len(_loops(a['chain']))!=1 or not _loops(a['chain'])[0].get('enabled')):
            raise ValueError('one enabled FX Loop is required')
        if 'target_block_off_a_on_b' in checks and (a['chain'][slot].get('enabled') or not b['chain'][slot].get('enabled')):
            raise ValueError('tested block must be off in A and on in B')
        if 'rest_matches_ab' in checks and _rest(a['chain'],slot)!=_rest(b['chain'],slot):
            raise ValueError('other chain blocks must match between A/B')
        state=b
        inputs=[{k:v for k,v in x.items() if k!='di'} for x in self.inputs()]
        return {'result':{'ready':True,'state':state,'inputs':inputs,'comparison_prep':prep_report,
                          'tested_slot':slot}}

    def _require_prepared_ready(self, j):
        if j is None:
            return
        prep = next((t for t in (j.get('tasks') or []) if t.get('kind') == 'prepare'), None)
        if not prep or prep.get('state') != 'completed' or not (prep.get('result') or {}).get('ready'):
            raise RuntimeError('preparation is not complete; refusing to start measurement')

    def check_control(self):
        state=self.store.snapshot(self.job_id)['state']
        if state in ('paused','cancelled'):
            raise RuntimeError('job control requested: '+state)

    @timed("device.wip_save_verify")
    def saved_round(self,parameters,rows,reason='round'):
        self.check_control()
        if not self.d.get('save_wip'):
            return
        if any(x.get('measurement_valid') is False or x.get('active_rms_db') is None or x.get('clip_samples') is None for x in rows):
            raise ValueError('invalid measurement cannot be checkpoint-saved')
        parameters={k.title() if k in ('tone','level') else k:v for k,v in parameters.items()}
        key=digest({'job':self.job_id,'reason':reason,'parameters':parameters,'inputs':[x['id'] for x in rows]})
        receipt=self.store.receipt(key)
        if receipt:
            if receipt['state']=='saved': return
            raise RuntimeError('save outcome uncertain; reconcile stored preset before resuming')
        state=self.state()
        expected=jstate(self.store.snapshot(self.job_id))
        if [b.get('model_id') for b in state['chain']] != [b.get('model_id') for b in expected['chain']]:
            raise ValueError('model list changed; refuse saving')
        slot=self.tested_slot()
        allowed=set(self.param_names())
        if set(parameters)-allowed: raise ValueError('save requested unapproved knobs')
        self.call('set_snapshot',self.d['snapshot_b'])
        for name,value in parameters.items():
            if abs(state['chain'][slot]['params'][name]-value)>.0001:
                self.call('set_param',slot,name,value)
        state=self.state()
        if any(abs(state['chain'][slot]['params'][k]-v)>.0001 for k,v in parameters.items()):
            raise RuntimeError('candidate readback differs before saving')
        self.store.write_receipt(key,self.job_id,'pending',{'parameters':parameters,'slot':state['slot_label']})
        result=self.call('save_preset')
        if not result.get('saved'):
            raise RuntimeError('save not confirmed')
        # Bounce through another slot when configured/available, then return
        # to the saved WIP slot to verify actual stored-preset readback.
        bounce_slot = self.d.get('bounce_slot')
        if bounce_slot is None and self.d.get('source_slot') is not None and self.d.get('source_slot') != state['slot']:
            bounce_slot = self.d.get('source_slot')
        bounced_via = None
        if bounce_slot is not None and bounce_slot != state['slot']:
            bounce_setlist = self.d.get('bounce_setlist', state['setlist'])
            self.call('recall', bounce_setlist, bounce_slot)
            bounced_via = {'setlist': bounce_setlist, 'slot': bounce_slot}
        self.call('recall',state['setlist'],state['slot'])
        self.call('set_snapshot',state['snapshot'])
        observed=self.state()
        def canonical(value):
            if isinstance(value,float): return round(value,4)
            if isinstance(value,dict): return {k:canonical(v) for k,v in value.items()}
            if isinstance(value,list): return [canonical(v) for v in value]
            return value
        fields=('setlist','slot','name','snapshot','chain','input','output')
        expected={k:canonical(state.get(k)) for k in fields}
        actual={k:canonical(observed.get(k)) for k in fields}
        if expected!=actual:
            raise RuntimeError('stored WIP reload/readback mismatch; save receipt remains pending')
        result={**result,'reload_requested':True,'readback_verified':True,
                'bounced_via_slot':bounced_via,
                'expected_digest':digest(expected),'observed_digest':digest(actual)}
        self.store.write_receipt(key,self.job_id,'saved',result)

    def active_window(self,x,seconds):
        dry=np.asarray(x['di']); length=min(len(dry),int(x['samplerate']*seconds))
        if not length: raise ValueError('empty DI window')
        energy=np.concatenate(([0.],np.cumsum(dry.astype(float)**2)))
        starts=np.arange(0,len(dry)-length+1,max(1,int(x['samplerate']/10)))
        start=int(starts[np.argmax(energy[starts+length]-energy[starts])])
        return dry[start:start+length],start

    def preflight(self,t,j):
        self._require_prepared_ready(j)
        from podgoai.record.ab_capture import measure_pair
        x=next(self.inputs())
        active=np.flatnonzero(np.abs(x['di'])>1e-5)
        if not active.size: raise ValueError('preflight DI is silent')
        dry,start=self.active_window(x,2)
        result=measure_pair(self.pedal,dry,x['samplerate'],x['take_id']+':health:'+str(start),
            self.d['snapshot_a'],self.d['snapshot_b'],refresh=self.d['purpose']=='route_check',external_token=self.d['external_token'])
        delta=result.get('tone_b_minus_a') or {}
        reused=bool(result.get('reused_a') and result.get('reused_b'))
        if not result.get('ok') or delta.get('measurement_valid') is not True or delta.get('active_rms_db') is None or (not reused and result.get('timings',{}).get('actual_stream_rate')!=48000) or not (delta.get('alignment') or {}).get('a',{}).get('verified'):
            raise RuntimeError('short route validation failed: '+json.dumps(result,default=str))
        return {'result':{'route_verified_for_this_run':not reused,'cached_signal_validation':reused,'measurement':result,
                          'driver_stability_proven':False,
                          'attack_analysis_ready':bool((delta.get('alignment') or {}).get('verified')),
                          'sample_rate_evidence':{'requested':48000,'opened_stream':result.get('timings',{}).get('actual_stream_rate'),
                                                  'windows_line6':'explicit_human_review','hardware_clock_measured':False}}}

    def calibration(self,t,j):
        self._require_prepared_ready(j)
        from podgoai.record.ab_capture import measure_pair
        rows=[]
        def capture(x,pool):
            self.check_control()
            dry,start=self.active_window(x,4)
            return measure_pair(self.pedal,dry,x['samplerate'],x['take_id']+':baseline:'+str(start),
                self.d['snapshot_a'],self.d['snapshot_b'],external_token=self.d['external_token'],analysis_pool=pool)
        measure_batch(self.inputs(),capture,lambda x,result:rows.append(result),
                      enabled=self.d.get('parallel_analysis',False))
        return {'result':{'measurements':rows,'condition_passed':False,'target_pending':True}}

    def optimize(self,t,j):
        self._require_prepared_ready(j)
        from podgoai.record.optimize import execute_optimize
        from podgoai.record.ab_capture import load_di
        from podgoai.record.optimize import _knobs, _rest
        original=jstate(j)
        current=self.state()
        slot,gain,tone,level=_knobs(original)
        if _rest(current['chain'],slot)!=_rest(original['chain'],slot):
            raise ValueError('fixed chain changed before TC1 resume')
        self.call('set_snapshot',self.d['snapshot_b'])
        for name,value in (('Tone',tone),('Level',level)):
            if abs(current['chain'][slot]['params'][name]-value)>.0001:
                self.call('set_param',slot,name,value)
        loaded=[]
        for take_id,parent,di,rate in self.audio_inputs():
            loaded.append({'take_id':take_id,'di':di,'samplerate':rate})
        measured_ids={x['take_id'] for x in loaded}
        def hook(tone,level,rows):
            self.check_control()
            from podgoai.record.optimize import full_passes
            if {x['id'] for x in rows}==measured_ids and full_passes(rows,self.d.get('target')):
                self.saved_round({'Tone':tone,'Level':level},rows)
        result=execute_optimize(self.pedal,loaded,fixed_gain=self.d['fixed_gain'],
            snapshot_a=self.d['snapshot_a'],snapshot_b=self.d['snapshot_b'],
            external_token=self.d['external_token'],target=self.d.get('target'),
            strategy=self.d.get('strategy','jacobian'),use_short_clips=self.d.get('use_short_clips',True),budgets=self.d.get('budgets'),round_hook=hook,boundary_hook=self.check_control,parallel_analysis=self.d.get('parallel_analysis',False),assume_exclusive_owner=self.d.get('assume_exclusive_owner',True))
        if result.get('state') in ('failed','recovery_required') or not result.get('ok'):
            raise ExperimentFailure(result)
        return {'result':result}

    def round(self, t, j):
        if t['id'] == 'sustain-search':
            from podgoai.record.sustain_search import search
            return {'result': search(self, j)}
        if self.profile['short_clips']:
            return self.measure_round(t,j,short=True)
        return self.measure_round(t, j)

    def measure_round(self, t, j, *, short=False, render_route=None, reference_a=None):
        from podgoai.record.ab_capture import measure_pair
        from podgoai.record.optimize import _measure_rows, LevelShapeObjective
        # One route and one verified reference per candidate, across all inputs.
        # Keep raw-render/trial caches in measure_pair; never synthesize a pass.
        if render_route is None and self.d.get('assume_exclusive_owner', True):
            from podgoai.record.ab_capture import _with_reamp, reamp_preset, audible_digest
            from podgoai.record.optimize import read_sides
            def batch(dry, rate, incoming, outgoing):
                side_a, _ = read_sides(self.pedal, self.d['snapshot_a'], self.d['snapshot_b'])
                reference = reamp_preset(side_a)
                result = self.measure_round(t, j, short=short,
                    render_route=(incoming, outgoing), reference_a=reference)
                observed, _ = read_sides(self.pedal, self.d['snapshot_a'], self.d['snapshot_b'])
                if audible_digest(reference) != audible_digest(reamp_preset(observed)):
                    raise RuntimeError('reference A changed during candidate batch')
                return result
            result = _with_reamp(self.pedal, np.zeros(1, dtype=np.float32), 48000, batch)
            if not short:
                self.saved_round(t['payload']['parameters'], result['result']['clips'])
            return result
        state=self.state()
        original=jstate(j)
        slot=self.tested_slot(j)
        from podgoai.record.optimize import _rest
        if _rest(state['chain'],slot) != _rest(original['chain'],slot):
            raise ValueError('fixed chain changed')
        if [b.get('model_id') for b in state['chain']] != [b.get('model_id') for b in original['chain']]:
            raise ValueError('chain models changed')
        if state.get('snapshot') != self.d['snapshot_b']:
            state = self.call('set_snapshot', self.d['snapshot_b'])
            if not isinstance(state, dict) or state.get('chain') is None:
                state = self.state()
        updates = []
        for name,value in t['payload']['parameters'].items():
            if name not in original['chain'][slot].get('params',{}):
                raise ValueError('unknown knob '+name)
            if abs(state['chain'][slot]['params'][name]-value)>.0001:
                updates.append({'slot':slot, 'param':name, 'value':value})
        if updates:
            result = self.call('set_params_many', updates)
            if not result.get('requested_state_verified'):
                raise RuntimeError('candidate batch parameter readback failed')
        verified_sides = None
        if reference_a is not None:
            from podgoai.record.ab_capture import reamp_preset
            now_b = self.state()
            if any(abs(now_b['chain'][slot]['params'][key]-value) > .0001
                   for key, value in t['payload']['parameters'].items()):
                raise RuntimeError('candidate knob readback differs')
            verified_sides = (reference_a, reamp_preset(now_b))
        rows=[]
        keys={}
        def capture(x,pool):
            self.check_control()
            from podgoai.analyze import MEASUREMENT_VERSION
            key=digest({'job':self.job_id,'task':t['id'],'input':x['sha256'],
                        'parameters':t['payload']['parameters'],'analysis':MEASUREMENT_VERSION})
            keys[x['take_id']]=key
            receipt=self.store.receipt(key)
            if receipt and receipt['state']=='measured':
                return json.loads(receipt['payload'])
            return measure_pair(self.pedal,x['di'],x['samplerate'],x['take_id'],
                self.d['snapshot_a'],self.d['snapshot_b'],external_token=self.d['external_token'],
                analysis_pool=pool, verified_sides=verified_sides, render_route=render_route)
        def consume(x,measured):
            if not measured.get('ok'):
                raise RuntimeError(measured.get('error','measurement failed'))
            self.store.write_receipt(keys[x['take_id']],self.job_id,'measured',measured)
            row=_measure_rows(measured,x['take_id'],'montage' if short else 'full')
            row.update(parent=x['parent'],input_db=x['input_db'])
            rows.append(row)
        inputs = self.inputs()
        if short:
            def short_inputs():
                from podgoai.record.montage import input_montage
                yield input_montage(list(self.inputs()))
            inputs = short_inputs()
        measure_batch(inputs,capture,consume,enabled=self.d.get('parallel_analysis',False))
        assessment=LevelShapeObjective(self.d.get('target',{'active_rms_db':0,'tolerance_db':.5})).evaluate({'clips':rows})
        sustain=[]
        for row in rows:
            note=row.get('note') or {}
            slope=(note.get('decay_slope_db_per_s') or {}).get('b_minus_a')
            transfer = row.get('sustain_transfer') or {}
            comparisons = transfer.get('comparisons') or {}
            primary = comparisons.get('high_low', {}).get('reduction_pct')
            sustain.append({'id':row['id'], 'decay_improvement':slope,
                            'valid':(bool(transfer.get('valid')) and primary is not None)
                            if self.profile['require_sustain_transfer'] else slope is not None,
                            'gap_reduction_pct':primary})
        if self.profile['require_sustain_transfer'] and not all(x['valid'] for x in sustain):
            assessment['feasible']=False
            assessment.setdefault('constraint_violations',[]).append({'constraint':'valid_sustain_transfer_required'})
        after=self.state()
        if _rest(after['chain'],slot) != _rest(original['chain'],slot):
            raise ValueError('fixed chain changed during measurement')
        if reference_a is not None and any(abs(after['chain'][slot]['params'][key]-value) > .0001
                                           for key,value in t['payload']['parameters'].items()):
            raise RuntimeError('candidate knobs changed during measurement')
        if not short and render_route is None:
            self.saved_round(t['payload']['parameters'], rows)
        return {'result':{'parameters':t['payload']['parameters'],'clips':rows,'assessment':assessment,'sustain':sustain,'level_metric':self.d['target'].get('level_metric','active_rms'),
                          'measurement_scope':'montage' if short else 'full_inputs',
                          'full_input_validation_required':bool(short)}}

    def validate_chain(self,t,j):
        from podgoai.record.validation_chain import run_validation
        return run_validation(self,j)

    def review(self,t,j):
        results=[x['result'] for x in j['tasks'] if x['kind'] in ('optimize','round','calibration') and x['state']=='completed']
        if self.d['purpose']=='route_check':
            return {'result':{'route_only':True,'condition_passed':None,'listening_adopted':False}}
        if self.d['purpose']=='calibration':
            return {'result':{'target_pending':True,'condition_passed':False,'listening_adopted':False},'wait_for_listen':True}
        ranking=self.profile['ranking']
        if ranking=='strategy_passed':
            chosen=results[0] if results and results[0].get('passed') else None
            real_task=next((t for t in j['tasks'] if t['kind']=='validate_chain'),None)
            if real_task:
                real=real_task.get('result') or {}
                if real_task['state']!='completed' or not real.get('passed'): chosen=None
                elif chosen: chosen={**chosen,'real_use_validation':real}

        else:
            feasible=[x for x in results if x['assessment']['feasible']]
            slot=self.tested_slot(j)
            if ranking=='sustain_gap':
                feasible = [x for x in feasible if x['sustain'] and
                            all(n['valid'] and (n.get('gap_reduction_pct') or 0) > 0
                                for n in x['sustain'])]
                if self.d.get('sustain_search'):
                    goal = self.d['sustain_search'].get('target_pct', 20.)
                    chosen = min(feasible, key=lambda result: max(
                        abs(row['gap_reduction_pct']-goal) for row in result['sustain']), default=None)
                else:
                    chosen = max(feasible, key=lambda x: min(n['gap_reduction_pct']
                                 for n in x['sustain']), default=None)
            else:
                chosen = max(feasible, key=lambda x: min(
                    (n['decay_improvement'] for n in x['sustain']
                     if n['decay_improvement'] is not None), default=0), default=None)
            # Every condition stays in the report; no averaged sustain/texture reward.
            self.call('set_snapshot',self.d['snapshot_b'])
            params=chosen['parameters'] if chosen else jstate(j)['chain'][slot]['params']
            for name in self.param_names():
                self.call('set_param',slot,name,params[name])
        if self.d.get('save_wip') and results and ranking!='strategy_passed':
            selected=chosen['parameters'] if chosen else {k:jstate(j)['chain'][slot]['params'][k] for k in self.param_names()}
            if selected != results[-1]['parameters']:
                self.saved_round(selected,results[-1]['clips'],reason='final_selection')
        if chosen is None and self.d.get('finalization'):
            with self.store.db:
                self.store.db.execute("UPDATE tasks SET state='completed',result=? WHERE job_id=? AND kind IN ('target_apply','work_cleanup') AND state='pending'",
                    (json.dumps({'skipped':'no_candidate'}), self.job_id))
        return {'result':{'candidate':chosen,'reason':'candidate_available' if chosen else 'constraints_not_met'},
                'wait_for_listen':chosen is not None}

    def target_apply(self, task, job):
        from podgoai.record.finalization import apply_target
        return {'result': apply_target(self, job)}

    def work_cleanup(self, task, job):
        from podgoai.record.finalization import cleanup_work
        return {'result': cleanup_work(self, job)}

    def handlers(self):
        from podgoai.record.render_budget import CURRENT
        def wrap(name):
            def handle(task,job):
                budget=CURRENT.get()
                if budget is not None: budget.phase=name
                try:
                    with span('task.'+name):
                        return getattr(self,name)(task,job)
                finally:
                    trace=PERFORMANCE.get()
                    if trace: trace.checkpoint()
            return handle
        return {key:wrap(key) for key in ('prepare','preflight','calibration','optimize','round','validate_chain','review','target_apply','work_cleanup')}


def jstate(job):
    return next(x['result']['state'] for x in job['tasks'] if x['kind']=='prepare' and x['state']=='completed')


def run_job(store,job_id,adapter):
    job=store.snapshot(job_id)
    finalizing = any(t['kind']=='target_apply' and t['state'] in ('pending','uncertain','completed')
                     for t in job['tasks']) and bool(store.receipt('listening-choice:'+job_id))
    if not finalizing and any(t["kind"]=="prepare" and t["state"]=="completed" for t in job["tasks"]):
        adapter.state()
        old=next(t['result']['inputs'] for t in job['tasks'] if t['kind']=='prepare')
        now=[{k:v for k,v in x.items() if k!='di'} for x in adapter.inputs()]
        if old!=now:
            raise ValueError('DI contents or input conditions changed; create a new revision')
    # A process died mid-measurement: cache makes repeating that task safe.
    # Saving has its own pending receipt and will fail closed rather than repeat.
    for task in job['tasks']:
        if task['state']=='uncertain':
            details=(task.get('result') or {}).get('failure_details') or {}
            if details.get('state')=='recovery_required' and details.get('recovery',{}).get('expected_parameters'):
                recovery = details['recovery']
                actual = adapter.state()
                parameters = actual['chain'][adapter.d['slot']]['params']
                if (any(abs(parameters.get(k,float('inf'))-v) > .0001
                        for k,v in recovery['expected_parameters'].items())
                        or actual.get('snapshot') != recovery['expected_snapshot']
                        or (recovery.get('expected_input') and
                            adapter.call('read_input_source').get('source') != recovery['expected_input'])):
                    with store.db:
                        store.db.execute("UPDATE jobs SET state='recovery_required' WHERE id=?", (job_id,))
                    return store.snapshot(job_id)
            elif details.get('state')=='recovery_required':
                expected=details.get('recovery',{}).get('expected',{})
                from podgoai.record.optimize import _knobs
                _,_,tone,level=_knobs(adapter.state())
                recovery=details.get('recovery',{})
                mismatch=abs(tone-expected.get('tone',tone+1))>.0001 or abs(level-expected.get('level',level+1))>.0001
                if 'expected_input' in recovery:
                    mismatch=mismatch or adapter.call('read_input_source').get('source')!=recovery['expected_input']
                if 'expected_snapshot' in recovery:
                    mismatch=mismatch or adapter.state().get('snapshot')!=recovery['expected_snapshot']
                if mismatch:
                    with store.db: store.db.execute("UPDATE jobs SET state='recovery_required' WHERE id=?",(job_id,))
                    return store.snapshot(job_id)
            pending=store.db.execute("SELECT 1 FROM receipts WHERE job_id=? AND state='pending'",(job_id,)).fetchone()
            if pending and task['kind'] not in ('target_apply','work_cleanup'):
                return job
            store.reconcile(job_id,task['id'],confirmed_done=False)
    result=JobRunner(store,adapter.handlers()).run(job_id)
    if result['state'] in ('completed','awaiting_listen','interrupted','recovery_required','blocked_device'):
        store.event(job_id,result['state'],{'state':result['state'],'job_id':job_id})
    return result

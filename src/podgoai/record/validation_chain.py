"""Durable real-use-chain measurement after TC1 search, before listening/adoption."""
import copy
from podgoai.record.comparison_spec import (validation_spec,prepare_comparison,state_fingerprint,check_measurement_drift)


def run_validation(adapter,job):
    adapter._require_prepared_ready(job)
    optimized=next((t.get('result') or {} for t in job['tasks'] if t['kind']=='optimize' and t['state']=='completed'),{})
    if not optimized.get('passed'):
        return {'result':{'passed':False,'skipped':'no_search_candidate'}}
    coords=optimized['kept']
    spec=validation_spec(adapter.d['comparison_spec'],{'Tone':coords['tone'],'Level':coords['level']})
    prep=prepare_comparison(adapter.pedal,spec,apply=True,verify=True)
    if not prep.get('ready'): raise RuntimeError('real-use chain preparation failed')
    from podgoai.record.optimize import read_sides,_measure_rows,LevelShapeObjective
    from podgoai.record.ab_capture import reamp_preset,measure_pair
    from podgoai.record.measurement_cache import planned_batch
    a,b=read_sides(adapter.pedal,adapter.d['snapshot_a'],adapter.d['snapshot_b'])
    sides=(reamp_preset(a),reamp_preset(b))
    before=state_fingerprint(*sides,adapter.d['external_token'])
    items=[{'id':tid,'take_id':tid,'di':di,'samplerate':rate} for tid,parent,di,rate in adapter.audio_inputs()]
    rows=[]
    def capture(item,pool,route):
        adapter.check_control()
        return measure_pair(adapter.pedal,item['di'],item['samplerate'],item['id'],
            adapter.d['snapshot_a'],adapter.d['snapshot_b'],external_token=adapter.d['external_token'],
            verified_sides=sides,analysis_pool=pool,render_route=route)
    def consume(item,result):
        if not result.get('ok'): raise RuntimeError(result.get('error','real-use measurement failed'))
        rows.append(_measure_rows(result,item['id'],'real_use_full'))
    plan=planned_batch(adapter.pedal,items,sides,adapter.d['snapshot_a'],adapter.d['snapshot_b'],
                       adapter.d['external_token'],capture,consume,enabled=adapter.d.get('parallel_analysis',False))
    after_a,after_b=read_sides(adapter.pedal,adapter.d['snapshot_a'],adapter.d['snapshot_b'])
    drift=check_measurement_drift(before,state_fingerprint(after_a,after_b,adapter.d['external_token']))
    if drift['drift_detected']: raise RuntimeError('real-use chain changed during capture: '+str(drift['details']))
    target=(adapter.d['comparison_spec']['validation_chain'].get('target') or adapter.d['target'])
    assessment=LevelShapeObjective(target).evaluate({'clips':rows})
    return {'result':{'passed':assessment['feasible'],'assessment':assessment,'clips':rows,
        'parameters':coords,'spec':spec,'spec_digest':prep['spec_digest'],'preparation':prep,
        'capture_plan':plan,'state_a':after_a,'state_b':after_b,'state_fingerprint':before,
        'state_boundary_verified':True,'listening_required':True,'source_saved':False}}


def require_listening_context(pedal,result,snapshot_a,snapshot_b,external_token):
    if not result.get('passed'): raise ValueError('real-use validation did not pass; cannot adopt as a passed candidate')
    from podgoai.record.optimize import read_sides
    a,b=read_sides(pedal,snapshot_a,snapshot_b)
    drift=check_measurement_drift(result['state_fingerprint'],state_fingerprint(a,b,external_token))
    if drift['drift_detected']: raise ValueError('listening chain differs from measured real-use chain')
    return result['spec_digest']

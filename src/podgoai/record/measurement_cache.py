"""Physical context and read-only capture planning, independent of job labels."""
import json


def context_token(legacy='', physical=None):
    if physical is None:
        return str(legacy or '').strip()
    if not isinstance(physical, dict) or set(physical)-{'rig_id','revision','settings','amp_settings','monitoring_path','unverified_external_fields'}:
        raise ValueError('external_context accepts rig_id, revision and settings only; put labels outside it')
    if not isinstance(physical.get('rig_id'),str) or not physical['rig_id'].strip():
        raise ValueError('external_context.rig_id is required')
    revision=physical.get('revision')
    if isinstance(revision,bool) or not isinstance(revision,(str,int)) or not str(revision).strip():
        raise ValueError('external_context.revision must identify the physical rig revision')
    if not isinstance(physical.get('settings',{}),dict):
        raise ValueError('external_context.settings must be an object')
    core={k:physical[k] for k in ('rig_id','revision','settings','amp_settings','monitoring_path') if physical.get(k) not in (None,{})}
    return 'physical-v1:'+json.dumps(core,sort_keys=True,separators=(',',':'),allow_nan=False)


def plan_pair(di, rate, take_id, snapshot_a, snapshot_b, sides, external_token=''):
    """No USB, route change, stream opening or cache writes. Validate raw WAV hits."""
    from podgoai.record import ab_capture as ab
    from podgoai.record.trials import find_trial
    from podgoai.analyze import MEASUREMENT_VERSION
    identity=ab.input_identity(di,rate,take_id,external_token)
    token=json.dumps(identity,sort_keys=True)
    sample=find_trial(take_id,*sides,token)
    delta=(sample or {}).get('tone_b_minus_a') or {}
    current=bool(delta.get('shape_delta') and delta.get('measurement_version')==MEASUREMENT_VERSION and ab._analysis_is_current(delta))
    rows=[]
    for side,snapshot,preset in zip(('a','b'),(snapshot_a,snapshot_b),sides):
        path=ab._cache_file(take_id,snapshot,ab.audible_digest(preset,token))
        try: raw=load_render(path,ab.REAMP_SAMPLE_RATE,identity,preset,take_id,snapshot)[0] is not None
        except (OSError,ValueError,RuntimeError,KeyError,TypeError): raw=False
        rows.append({'side':side,'action':'reuse_analysis' if current else ('reanalyze_wav' if raw else 'capture'),
                     'raw_available':raw,'cache_key':path.stem})
    return {'take_id':take_id,'sides':rows,'analysis_current':current,
            'new_renders':sum(r['action']=='capture' for r in rows),
            'needs_audio':any(r['action']=='capture' for r in rows),
            'cached_metrics':{k:delta.get(k) for k in ('shape_distance','active_rms_db','k_weighted_spectral_delta_db','clip_samples_b')} if current else None}


def planned_batch(pedal,items,sides,snapshot_a,snapshot_b,external_token,capture,consume,*,enabled=False):
    """One guarded route transition per batch; every side still owns its stream."""
    from podgoai.record import ab_capture as ab
    from podgoai.record.analysis_pipeline import measure_batch
    items=list(items)
    plans=[plan_pair(x['di'],int(x['samplerate']),x['id'],snapshot_a,snapshot_b,sides,external_token) for x in items]
    def run(route):
        return measure_batch(items,lambda x,pool:capture(x,pool,route),consume,enabled=enabled)
    if not any(p['needs_audio'] for p in plans):
        run(None)
    else:
        first=items[0]
        ab._with_reamp(pedal,first['di'],int(first['samplerate']),
                       lambda dry,rate,incoming,outgoing:run((incoming,outgoing)))
    return plans


def request_key(definition):
    """Only presentation labels may differ; scope, physical context and targets may not."""
    import hashlib
    cosmetic = ('label', 'description', 'notes', 'memo', 'date', 'title', 'job_name', 'external_context')
    physical = {k: v for k, v in definition.items() if k not in cosmetic}
    return hashlib.sha256(json.dumps(physical,sort_keys=True,default=str).encode()).hexdigest()


def load_render(path,rate,identity,preset,take_id,snapshot):
    """Reuse only the known former internal grid suffix, never arbitrary rig edits.

    Old WAVs retain their original metadata and are reanalyzed against one shared A.
    Unknown legacy descriptions and real external revisions remain distinct.
    """
    import re
    from podgoai.record import ab_capture as ab
    try: tone=ab._load_cached_tone(path,rate,identity)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError): tone=None
    if tone is not None: return tone,None
    if not isinstance(identity,dict) or not isinstance(identity.get('external'),str):
        return None,None
    # A caller-supplied physical change must never be inferred away.
    prefix=identity['external']
    if '|grid01-pair:' in prefix: return None,None
    if path is None: return None,None
    matches=[]
    for meta_path in path.parent.glob(path.name.split('-snap')[0]+'-snap'+str(int(snapshot))+'-*.json'):
        try:
            meta=json.loads(meta_path.read_text(encoding='utf-8'))
            old=meta.get('input_identity') or {}
            external=old.get('external')
            if not isinstance(external,str) or not re.fullmatch(re.escape(prefix)+r'\|grid01-pair:0\.\d{2}:0\.\d{2}',external): continue
            normalized={**old,'external':prefix}
            if normalized!=identity: continue
            if ab.audible_digest(meta.get('preset') or {})!=ab.audible_digest(preset): continue
            matches.append((meta_path.stat().st_mtime_ns,meta_path,old))
        except (OSError,ValueError,TypeError): continue
    for _,meta_path,old in sorted(matches,key=lambda x:(x[0],str(x[1]))):
        try:
            tone=ab._load_cached_tone(meta_path.with_suffix('.wav'),rate,old)
            if tone is not None: return tone,str(meta_path.with_suffix('.wav'))
        except (OSError,ValueError,RuntimeError,KeyError,TypeError): continue
    return None,None

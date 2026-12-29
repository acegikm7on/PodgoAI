"""Offline three-way listening from validated, immutable measurement jobs.

Never touches vendor USB, changes presets, records audio or adopts a candidate.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import uuid
import numpy as np

_lock = threading.RLock()
_active = None
_prepared = {}


def folder():
    from podgoai.record.takes import takes_dir
    p = takes_dir()/'abc-listening'
    p.mkdir(parents=True, exist_ok=True)
    return p


def session_path(session_id):
    if not re.fullmatch(r'[a-f0-9]{32}', session_id):
        raise ValueError('invalid ABC session id')
    return folder()/(session_id+'.json')


def _write(path, data):
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _round(db, job_id, round_id):
    row = db.execute('SELECT definition FROM jobs WHERE id=?', (job_id,)).fetchone()
    if not row:
        raise ValueError('unknown measurement job: '+job_id)
    definition = json.loads(row[0])
    rounds = [(i,json.loads(r)) for i,r in db.execute(
        "SELECT id,result FROM tasks WHERE job_id=? AND state='completed' AND kind='round'", (job_id,)) if r]
    rounds = [(i,r) for i,r in rounds if r.get('measurement_scope') == 'full_inputs' and r.get('clips')]
    if round_id:
        rounds = [(i,r) for i,r in rounds if i == round_id]
    if len(rounds) != 1:
        raise ValueError('select one completed full-input round explicitly: '+job_id)
    task, result = rounds[0]
    if definition.get('input_db',[0]) != [0]:
        raise ValueError('ABC requires one unity input condition')
    expected = {c['id'] for c in result['clips']}
    parameters = result['parameters']
    pairs = {}
    for payload, in db.execute("SELECT payload FROM receipts WHERE job_id=? AND state='measured'", (job_id,)):
        pair = json.loads(payload)
        key = pair.get('source',{}).get('clip_id')
        if key not in expected:
            continue
        knobs = pair.get('preset_b',{}).get('chain',[])[definition['slot']]['params']
        if all(k in knobs and abs(knobs[k]-v)<1e-4 for k,v in parameters.items()):
            pairs[key] = pair
    if set(pairs) != expected:
        raise ValueError('missing immutable measurement receipts; no recording was started')
    return definition, task, result, pairs


def _aligned(item, pair, definition):
    from podgoai.record import ab_capture as ab
    from podgoai.record.measurement_cache import load_render
    from podgoai.record.reamp import resample
    from podgoai.analyze.event_level import MODEL
    delta = pair['tone_b_minus_a']
    event = delta.get('event_level') or {}
    alignment = delta.get('alignment') or {}
    value = event.get('attack_common_sustain_db')
    if (delta.get('measurement_valid') is not True or not alignment.get('verified')
            or not event.get('valid') or event.get('model') != MODEL
            or not isinstance(value,(int,float)) or not math.isfinite(value)):
        raise ValueError('invalid/stale aligned level evidence; reanalyze existing audio first')
    identity = ab.input_identity(item['di'],item['samplerate'],item['take_id'],definition['external_token'])
    token = json.dumps(identity,sort_keys=True)
    dry = resample(item['di'],item['samplerate'],48000)
    tones = []
    paths = []
    for side,snapshot in [('a',definition.get('snapshot_a',0)),('b',definition.get('snapshot_b',1))]:
        preset = pair['preset_'+side]
        path = ab._cache_file(item['take_id'],snapshot,ab.audible_digest(preset,token))
        tone,legacy = load_render(path,48000,identity,preset,item['take_id'],snapshot)
        if tone is None:
            raise FileNotFoundError('raw render missing; no recording was started: '+str(path))
        shift = int(alignment.get('shift_samples',{}).get(side,0))
        if shift<0 or len(tone)<shift+len(dry):
            raise ValueError('truncated aligned render')
        tone = tone[shift:shift+len(dry)]
        if not np.isfinite(tone).all() or np.max(np.abs(tone))>=1-1/32768:
            raise ValueError('nonfinite or clipped raw render')
        tones.append(tone)
        paths.append(str(path))
    return dry, tones, {'raw_paths':paths,'level_db':value,'model':MODEL,
        'measurement_version':delta.get('measurement_version'),
        'analysis_signature':delta.get('analysis_signature'),
        'level_weights':event.get('weights'),
        'bands_level_matched_db':delta.get('band_delta_level_matched_db'),
        'shape_distance':delta.get('shape_distance'),
        'attack_db':event.get('attack_db'),'common_sustain_db':event.get('common_sustain_db'),
        'sustain_transfer':delta.get('sustain_transfer'),
        'note_decay':(delta.get('note') or pair.get('note') or {}).get('decay_slope_db_per_s'),
        'parameters':pair['preset_b']['chain'][definition['slot']]['params']}


def prepare(job_b_id, job_c_id, *, round_b_id='', round_c_id='', level_match=True,
            blind=False, prior_feedback='', path=None):
    from podgoai.record.experiments import database, DeviceAdapter
    from podgoai.record.montage import assemble
    from podgoai.record.ab_capture import audible_digest
    if type(level_match) is not bool or type(blind) is not bool:
        raise ValueError('level_match and blind must be boolean')
    with sqlite3.connect((Path(path) if path else database()).as_uri()+'?mode=ro',uri=True) as db:
        dbef,bt,br,bp = _round(db,job_b_id,round_b_id)
        cdef,ct,cr,cp = _round(db,job_c_id,round_c_id)
    if (dbef.get('external_token') != cdef.get('external_token')
            or dbef['takes'] != cdef['takes']):
        raise ValueError('candidates must share identical takes/order and external physical context')
    inputs = list(DeviceAdapter(None,None,job_b_id,dbef).inputs())
    if set(bp) != {i['take_id'] for i in inputs} or set(cp) != set(bp):
        raise ValueError('both candidates must cover every original input')
    rows=[]; provenance=[]; distinct=False
    for item in inputs:
        key=item['take_id']; bpair=bp[key]; cpair=cp[key]
        if audible_digest(bpair['preset_a']) != audible_digest(cpair['preset_a']):
            raise ValueError('reference A differs between candidates')
        dry,bs,bmeta = _aligned(item,bpair,dbef)
        cdry,cs,cmeta = _aligned(item,cpair,cdef)
        if not np.array_equal(dry,cdry) or not np.array_equal(bs[0],cs[0]):
            raise ValueError('DI/reference A waveform or alignment differs')
        distinct |= audible_digest(bpair['preset_b']) != audible_digest(cpair['preset_b'])
        gb = -bmeta['level_db'] if level_match else 0.
        gc = -cmeta['level_db'] if level_match else 0.
        if max(abs(gb),abs(gc))>24:
            raise ValueError('audition gain exceeds 24 dB; inspect the measurement first')
        rows.append({'take_id':item['parent'],'di':dry,'a':bs[0],
            'b':bs[1]*10**(gb/20),'c':cs[1]*10**(gc/20),'samplerate':48000})
        provenance.append({'take':item['parent'],'b':{**bmeta,'gain_db':gb},'c':{**cmeta,'gain_db':gc}})
    if not distinct:
        raise ValueError('B and C are the same audible candidate')
    ab = assemble(rows)
    ac = assemble([{**r,'b':r['c']} for r in rows])
    if ab['segments'] != ac['segments'] or not np.array_equal(ab['a'],ac['a']):
        raise ValueError('montage spans differ')
    buffers={'a':ab['a'],'b':ab['b'],'c':ac['b']}
    mapping={'b':'b','c':'c'}
    if blind and secrets.randbelow(2):
        buffers['b'],buffers['c']=buffers['c'],buffers['b']
        mapping={'b':'c','c':'b'}
    peak=max(float(np.max(np.abs(x))) for x in buffers.values())
    headroom=min(1.,.95/max(peak,1e-12))
    session_id=uuid.uuid4().hex
    manifest=session_path(session_id)
    bundle=manifest.with_suffix('.npz')
    np.savez(bundle,**{k:x*headroom for k,x in buffers.items()},samplerate=48000)
    record={'session_id':session_id,'job_b_id':job_b_id,'job_c_id':job_c_id,
        'round_b_id':bt,'round_c_id':ct,'level_match':level_match,'blind':blind,'mapping':mapping,
        'bundle':str(bundle),'bundle_sha256':hashlib.sha256(bundle.read_bytes()).hexdigest(),
        'seconds':len(ab['a'])/48000,'takes':dbef['takes'],'segments':ab['segments'],
        'provenance':provenance,'prior_feedback':prior_feedback,'common_headroom_gain':headroom,
        'matching_scope':'constant gain per candidate per original take; no per-window normalization',
        'matching_limit':'heuristic level matching; ask the user about residual loudness differences',
        'new_recordings':0,'preset_changed':False,'preset_adopted':False,
        'purpose':'tone_similarity_calibration','output':'POD Go shared USB 1/2'}
    _write(manifest,record)
    return record


def listen(job_b_id,job_c_id,*,round_b_id='',round_c_id='',level_match=True,
           blind=False,launch=True,prior_feedback=''):
    global _active
    request=(job_b_id,job_c_id,round_b_id,round_c_id,level_match,blind)
    with _lock:
        if launch and _active and _active[1].poll() is None:
            same=len(_active)>2 and _active[2]==request
            return {'ok':same,'state':'window_launched' if same else 'listening_active',
                    'session_id':_active[0],'reused_session':same,'new_recordings':0,
                    'instruction':'use the existing window' if same else 'finish the current ABC comparison before opening another'}
        try:
            cached=_prepared.get(request)
            if cached and (not session_path(cached).exists()
                    or session_path(cached).with_suffix('.choice.json').exists()
                    or session_path(cached).with_suffix('.feedback.json').exists()):
                cached=None
            if cached:
                record=json.loads(session_path(cached).read_text(encoding='utf-8'))
                if hashlib.sha256(Path(record['bundle']).read_bytes()).hexdigest()!=record['bundle_sha256']:
                    raise ValueError('prepared ABC audio changed')
            else:
                record=prepare(job_b_id,job_c_id,round_b_id=round_b_id,round_c_id=round_c_id,
                    level_match=level_match,blind=blind,prior_feedback=prior_feedback)
                _prepared[request]=record['session_id']
        except (ValueError,FileNotFoundError,KeyError,IndexError,OSError) as error:
            return {'ok':False,'error':str(error),'new_recordings':0,'audio_opened':False,
                    'needs_measurement':isinstance(error,FileNotFoundError)}
        if launch:
            with session_path(record['session_id']).with_suffix('.stderr.log').open('w',encoding='utf-8') as log:
                from podgoai.win_process import hidden_kwargs
                process=subprocess.Popen([sys.executable,'-m','podgoai.record.abc',str(session_path(record['session_id']))],
                    stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=log,
                    **hidden_kwargs())
            _active=(record['session_id'],process,request)
        return {'ok':True,'state':'window_launched' if launch else 'prepared',
            **{k:record[k] for k in ('session_id','seconds','takes','level_match','blind','new_recordings','preset_changed','output')},
            'a':'original reference','b':'candidate','c':'candidate',
            'manifest':str(session_path(record['session_id'])),
            'reused_prepared_audio':bool(cached),'result_tool':'podgo_abc_result','note':'playing side is not a similarity rating or save approval'}


def result(session_id):
    path=session_path(session_id)
    record=json.loads(path.read_text(encoding='utf-8'))
    choice_path=path.with_suffix('.choice.json')
    feedback_path=path.with_suffix('.feedback.json')
    choice=json.loads(choice_path.read_text(encoding='utf-8')) if choice_path.exists() else None
    feedback=json.loads(feedback_path.read_text(encoding='utf-8')) if feedback_path.exists() else None
    error_path=choice_path.with_suffix('.error.json')
    error=json.loads(error_path.read_text(encoding='utf-8')) if error_path.exists() else None
    rating=(feedback or {}).get('closer_to_a') or (choice or {}).get('closer_to_a')
    resolved=None
    if rating in ('b','c'):
        original=record['mapping'][rating]
        resolved={'displayed_side':rating,'job_id':record['job_'+original+'_id'],
                  'round_id':record['round_'+original+'_id']}
    state='finished' if choice else 'awaiting_user'
    if not choice and _active and _active[0]==session_id and _active[1].poll() is not None:
        state='window_failed'
        log=path.with_suffix('.stderr.log')
        error={'exit_code':_active[1].returncode,'detail':log.read_text(encoding='utf-8')[-2000:] if log.exists() else ''}
    return {'ok':True,'session_id':session_id,'state':state,
        'effective_rating':rating,'resolved_choice':resolved,
        'choice':choice,'chat_feedback':feedback,'playback_error':error,'preset_adopted':False,
        'mapping':record['mapping'] if choice or feedback or not record['blind'] else None,
        'prior_feedback':record['prior_feedback']}


def feedback(session_id, *, closer_to_a='', notes='', loudness=''):
    if closer_to_a not in ('','b','c','tie','neither'):
        raise ValueError('closer_to_a must be b, c, tie, neither or empty')
    path=session_path(session_id)
    if not path.is_file(): raise ValueError('unknown ABC session')
    from datetime import datetime, timezone
    with _lock:
        dest=path.with_suffix('.feedback.json')
        previous=json.loads(dest.read_text(encoding='utf-8')) if dest.exists() else {}
        entry={'closer_to_a':closer_to_a or None,'notes':notes,'loudness':loudness,
               'source':'explicit_user_feedback','preset_adopted':False,
               'recorded_at':datetime.now(timezone.utc).isoformat()}
        history=previous.get('history',[])+[entry]
        _write(dest,{**entry,'history':history})
    return result(session_id)

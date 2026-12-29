"""Bounded MCP status projection; stored evidence is never modified."""
import copy

def compact_status(result):
    out = {k:copy.deepcopy(v) for k,v in result.items()
           if k not in ('tasks','receipts','performance','summary')}
    out['detail'] = 'summary'
    out['tasks'] = [{k:copy.deepcopy(t.get(k)) for k in
                    ('id','kind','phase','state','error')} for t in result.get('tasks',[])]
    out['performance'] = {'totals':copy.deepcopy(result.get('performance',{}).get('totals',{}))}
    summary = result.get('summary') or {}
    out['summary'] = {k:copy.deepcopy(v) for k,v in summary.items()
                      if k not in ('best_candidate','real_use_validation','full_take_evaluation')}
    candidate = summary.get('best_candidate')
    if candidate:
        out['summary']['best_candidate'] = {
            k:copy.deepcopy(candidate.get(k)) for k in
            ('parameters','assessment','sustain','measurement_scope','full_input_validation_required','reason')}
        out['summary']['best_candidate']['clips'] = [
            {**{k:copy.deepcopy(c.get(k)) for k in
                ('id','parent','role','measurement_valid','clip_samples','reused_b')},
             'event_level':{k:copy.deepcopy((c.get('event_level') or {}).get(k)) for k in
                ('valid','reason','model','attack_db','common_sustain_db','attack_common_sustain_db','sustain_duration_delta_ms')},
             'band_delta_level_matched_db':copy.deepcopy(c.get('band_delta_level_matched_db'))}
            for c in candidate.get('clips',[])]
    return out


def _done(task):
    return bool(task and task['state'] == 'completed')


def job_evidence(job, store):
    """Independent evidence for a staged tone job, computed from tasks and receipts only.

    Each field answers one question; none implies another. A tool response's
    ``ok`` only reports that call, so it is never one of these fields.
    """
    import json
    tasks = job['tasks']
    first = lambda kind: next((t for t in tasks if t['kind'] == kind), None)
    adjust, listen = first('adjust'), first('listen')
    verify, restore, cleanup = first('finalize_verify'), first('restore'), first('cleanup')
    result = lambda task: (task or {}).get('result') or {}
    choice_row = store.receipt('listening-choice:'+job['id'])
    choice = json.loads(choice_row['payload']) if choice_row else {}
    captures = [{'task': t['id'], 'side': (t['payload'] or {}).get('side'), 'take': (t['payload'] or {}).get('take'),
                 'state': t['state'],
                 'new_capture': result(t).get('new_capture') if _done(t) else None,
                 'reused': result(t).get('reused') if _done(t) else None,
                 'reused_from_job': result(t).get('reused_from_job') if _done(t) else None,
                 'error_code': result(t).get('error_code') if _done(t) else None}
                for t in tasks if t['kind'] in ('capture_a', 'capture_b')]
    blocked = next((t for t in tasks if t['state'] in ('uncertain', 'running')), None)
    if blocked is None and job['state'] not in ('running', 'completed', 'ready', 'prepared'):
        blocked = next((t for t in tasks if t['state'] == 'pending'), None)
    if job['state'] == 'awaiting_listen':
        blocked = listen
    permissions = [{'action': r['id'].split(':', 2)[2], 'state': r['state'], **json.loads(r['payload'])}
                   for r in store.db.execute("SELECT * FROM receipts WHERE id LIKE ?",
                                             ('permission:'+job['id']+':%',))]
    denials = store.receipt('external-denials:'+job['id'])
    route_row = store.receipt('output:'+job['id']+':audio-route')
    route_failure = store.receipt('output:'+job['id']+':audio-route-failure')
    route = json.loads(route_row['payload']) if route_row else {}
    return {
        'audio_route': {'host': route.get('host'), 'name': route.get('name'),
                        'evidence': route.get('evidence') or {'enumerated': False, 'channels_ok': None,
                                                              'rate_ok': None, 'signal_received': None},
                        'error_code': 'route_unverified' if route_failure and not route_row else None},
        'permissions': permissions,
        'external_denials': json.loads(denials['payload'])['entries'] if denials else [],
        'edit_verified': bool(_done(adjust) and result(adjust).get('readback_verified')) if adjust else None,
        'ab_ready': bool(_done(listen) and result(listen).get('ab_ready')),
        'ab_reason': result(listen).get('reason') if _done(listen) else None,
        'listening_choice': choice.get('listening_choice'),
        'storage_verified': bool(_done(verify) and result(verify).get('storage_verified')),
        'original_restored': bool(_done(restore) and result(restore).get('readback_verified')),
        'wip_restored': bool(_done(cleanup) and result(cleanup).get('readback_verified')),
        'blocked_at': ({'task': blocked['id'], 'kind': blocked['kind'], 'state': blocked['state'],
                        'error': blocked.get('error')} if blocked else None),
        'captures': captures,
        'ok_scope': 'a tool ok reports only that call',
    }


def status_response(result, detail='summary', folder=None):
    if detail == 'summary':
        return compact_status(result)
    import hashlib
    import json
    from pathlib import Path
    from podgoai.record.takes import takes_dir
    payload = json.dumps(result, ensure_ascii=False, default=str).encode('utf-8')
    # MCP may emit both structured and formatted text copies. Keep comfortably
    # below the client's 1 MiB SSE event limit, including that envelope.
    if len(payload) <= 150_000:
        return result
    checksum = hashlib.sha256(payload).hexdigest()
    target = Path(folder) if folder is not None else takes_dir()/'status-reports'
    target.mkdir(parents=True, exist_ok=True)
    path = target/(checksum+'.json')
    if not path.exists():
        import os
        import tempfile
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return {**compact_status(result), 'detail':'full_artifact',
            'full_result':{'path':str(path.resolve()), 'format':'json',
                           'bytes':len(payload), 'sha256':checksum,
                           'reason':'full evidence exceeds inline transport budget'}}

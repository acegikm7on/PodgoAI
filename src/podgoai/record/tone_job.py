"""Generic tone job: baseline A, scoped adjustment, final B, listening and approved finalization.

Runs on the existing JobStore/worker. The WIP clone, backup, original return and
WIP reset reuse the single-output adapter and its receipts; this module adds the
A/B, listening and target stages. Slots, models and parameters come only from
the normalized job definition.
"""
import copy
import json
import math
import re

import numpy as np

from podgoai.record import output_job as out
from podgoai.record.comparison_spec import job_of
from podgoai.tone.common import slot_label

KIND = 'tone_job'
CHOICES = ('keep_a', 'adopt_b', 'hold_both')
PREFERENCE = {'a': 'keep_a', 'b': 'adopt_b', 'neither': 'hold_both'}
STAGE_ORDER = ('prepare', 'configure', 'preflight', 'capture_a', 'adjust', 'capture_b', 'listen',
               'finalize_apply', 'finalize_verify', 'restore', 'cleanup')
RECOVERY_KINDS = ('restore', 'cleanup')
SIDES = ('a', 'b')


def _changes(job, raw):
    if not isinstance(raw, list):
        raise ValueError('changes must list the B-side values')
    allowed = {(c['slot'], c['kind'], c.get('param')): c for c in job['allowed_changes']}
    result = []
    for item in raw:
        if not isinstance(item, dict) or type(item.get('slot')) is not int:
            raise ValueError('each change needs a chain slot')
        if 'enabled' in item:
            rule = allowed.get((item['slot'], 'bypass', None))
            if rule is None or type(item['enabled']) is not bool or set(item) - {'slot', 'enabled'}:
                raise ValueError(f"bypass change on slot {item['slot']} is not allowed")
            result.append({'slot': item['slot'], 'enabled': item['enabled']})
            continue
        rule = allowed.get((item['slot'], 'param', item.get('param')))
        if rule is None or set(item) - {'slot', 'param', 'value'}:
            raise ValueError(f"change {item.get('param')} on slot {item['slot']} is not allowed")
        value = item.get('value')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"value for {item['param']} must be finite")
        low, high = rule['range'] or (-math.inf, math.inf)
        if not low - 1e-9 <= value <= high + 1e-9:
            raise ValueError(f"value for {item['param']} is outside its allowed range")
        result.append({'slot': item['slot'], 'param': item['param'], 'value': float(value)})
    keys = [(c['slot'], c.get('param', '@enabled')) for c in result]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate change')
    return result


def validate(raw):
    d = copy.deepcopy(raw)
    allowed = {'kind', 'job', 'changes', 'external_token', 'external_context', 'device', 'device_choice',
               'max_render_attempts', 'preflight', 'refresh', 'refresh_reason', 'reuse_from_job', 'audio_route'}
    if set(d) - allowed:
        raise ValueError('unsupported tone job fields: '+str(sorted(set(d)-allowed)))
    if not isinstance(d.get('job'), dict):
        raise ValueError('tone_job requires a job definition')
    from podgoai.record.comparison_spec import attach_job, content_sha256
    d = attach_job(d, takes=content_sha256)
    job = d['job']
    scope = job['scope']
    if scope['wip_policy'] != 'verified_blank' or not scope['wip_use']:
        raise ValueError('tone_job edits only a job-owned verified-blank WIP; grant wip_use')
    d['changes'] = _changes(job, d.get('changes', []))
    if job['purpose'] == 'setting_change' and not d['changes']:
        raise ValueError('setting_change needs at least one B-side change')
    if job['purpose'] != 'setting_change' and d['changes']:
        raise ValueError(job['purpose']+' compares inputs without settings changes')
    from podgoai.record.measurement_cache import context_token
    d['external_token'] = context_token(d.get('external_token', ''), d.pop('external_context', None))
    if not isinstance(d['external_token'], str) or not d['external_token'].strip():
        raise ValueError('nonempty external chain context is required')
    takes = []
    for item in job['inputs']:
        if item['take_id'] not in takes:
            takes.append(item['take_id'])
    refresh = d.get('refresh', [])
    if refresh is True:
        refresh = list(SIDES)
    if refresh in (False, None):
        refresh = []
    if not isinstance(refresh, list) or set(refresh) - set(SIDES) or len(set(refresh)) != len(refresh):
        raise ValueError('refresh lists the sides to record again: ["a"], ["b"] or both')
    d['refresh'] = sorted(refresh)
    if d['refresh'] and not str(d.get('refresh_reason') or '').strip():
        raise ValueError('refresh requires an explicit refresh_reason; reuse is the default')
    if not d['refresh']:
        d.pop('refresh_reason', None)
    if d.get('reuse_from_job') is not None and not (
            isinstance(d['reuse_from_job'], str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', d['reuse_from_job'])):
        raise ValueError('reuse_from_job must be a job id')
    d['audio_route'] = d.get('audio_route', 'asio')
    if d['audio_route'] not in ('asio', 'wdm-ks'):
        raise ValueError('audio_route is asio (default) or an explicit wdm-ks; no automatic fallback')
    d.update(kind=KIND, takes=takes, enabled={}, chain_mode='current', isolate=True)
    d.setdefault('preflight', True)
    if job['target']['preset'] is not None:
        d['source_slot'] = slot_label(job['target']['preset'])
    if job['target']['snapshot'] is not None:
        d['snapshot'] = job['target']['snapshot']
    d.setdefault('max_render_attempts', 4 * len(takes) + 2)
    if type(d['max_render_attempts']) is not int or not 1 <= d['max_render_attempts'] <= 128:
        raise ValueError('max_render_attempts must be 1..128')
    from podgoai.record.device_binding import inventory, select, resolve
    report = inventory(d['audio_route'])
    d['device'] = (resolve(d['device'], report) if d.get('device')
                   else select(report, d.pop('device_choice', None)))
    d.pop('device_choice', None)
    return d


def _side_inputs(job, side):
    return [x['take_id'] for x in job['inputs'] if x['side'] in (None, side)]


def plan(d):
    job = d['job']
    tasks = [dict(id='prepare', phase='prepared', kind='prepare'),
             dict(id='configure', phase='prepared', kind='configure')]
    if d['preflight']:
        tasks.append(dict(id='preflight', phase='prepared', kind='preflight'))
    for i, take in enumerate(_side_inputs(job, 'a')):
        tasks.append(dict(id=f'capture-a-{i}', phase='measuring', kind='capture_a',
                          payload={'take': take, 'side': 'a'}))
    if d['changes']:
        tasks.append(dict(id='adjust', phase='adjusting', kind='adjust', payload={'changes': d['changes']}))
    for i, take in enumerate(_side_inputs(job, 'b')):
        tasks.append(dict(id=f'capture-b-{i}', phase='measuring', kind='capture_b',
                          payload={'take': take, 'side': 'b'}))
    tasks += [dict(id='listen', phase='listening', kind='listen'),
              dict(id='finalize-apply', phase='applying', kind='finalize_apply'),
              dict(id='finalize-verify', phase='applying', kind='finalize_verify'),
              dict(id='restore', phase='recovering', kind='restore'),
              dict(id='cleanup', phase='cleaning', kind='cleanup')]
    return tasks


def preset_state(state):
    from podgoai.record.finalization import preset_state as project
    return project(state)


def _block(state, slot):
    return next((b for b in state.get('chain') or [] if b.get('slot') == slot), {})


def _matches(state, changes):
    for change in changes:
        block = _block(state, change['slot'])
        if 'enabled' in change:
            if bool(block.get('enabled')) != change['enabled']:
                return False
        elif abs(float((block.get('params') or {}).get(change['param'], math.inf)) - change['value']) > 1e-4:
            return False
    return True


def _untouched(before, after, changes):
    """Only the requested values may differ; models, other blocks and I/O stay put."""
    slots = {c['slot'] for c in changes}
    touched = {(c['slot'], c.get('param')) for c in changes}
    problems = []
    if [b.get('model_id') for b in before.get('chain') or []] != [b.get('model_id') for b in after.get('chain') or []]:
        problems.append('model list changed')
    for key in ('input', 'output', 'snapshot'):
        if out_canonical(before.get(key)) != out_canonical(after.get(key)):
            problems.append(key+' changed')
    for old in before.get('chain') or []:
        new = _block(after, old.get('slot'))
        if old.get('slot') not in slots:
            if out_canonical(old) != out_canonical(new):
                problems.append(f"slot {old.get('slot')} changed")
            continue
        if not any(c['slot'] == old.get('slot') and 'enabled' in c for c in changes) \
                and bool(old.get('enabled')) != bool(new.get('enabled')):
            problems.append(f"slot {old.get('slot')} enable changed")
        for name, value in (old.get('params') or {}).items():
            if (old.get('slot'), name) not in touched and out_canonical(value) != out_canonical((new.get('params') or {}).get(name)):
                problems.append(f"slot {old.get('slot')} {name} changed")
    return problems


def out_canonical(value):
    from podgoai.record.finalization import canonical
    return canonical(value)


def capture_problem(result):
    """Failure code for one stored capture, or None when it is playable and measured."""
    if not result:
        return 'missing_capture'
    final = (result.get('levels') or {}).get('final_output') or {}
    if final.get('peak_amplitude') is None or not final.get('peak_amplitude'):
        return 'silent'
    if final.get('clip_samples'):
        return 'clipped'
    if not (result.get('alignment') or {}).get('verified'):
        return 'alignment_failed'
    return None


RELEASE_UNSAVED = 'release_unsaved_edits'


class PermissionRequired(Exception):
    """Prepare stopped before its first write; the receipt says what needs consent."""

    def __init__(self, payload):
        super().__init__('awaiting_permission: '+payload['blocked_action'])
        self.payload = payload


def permission_key(job_id, action):
    return f'permission:{job_id}:{action}'


def _target(setlist, slot):
    return {'setlist': setlist, 'slot': slot_label(slot)}


def _same_target(granted, offered):
    if isinstance(offered, str):
        offered = {'setlist': granted.get('setlist'), 'slot': offered}
    if not isinstance(offered, dict):
        return False
    try:
        return (offered.get('setlist', granted.get('setlist')) == granted.get('setlist')
                and slot_label(out.parse_slot(offered.get('slot'))) == granted.get('slot'))
    except (TypeError, ValueError, KeyError):
        return False


class ToneAdapter(out.OutputAdapter):
    #: MCP session restore-history facts; the worker never mutates them.
    session_state = staticmethod(lambda: {'dirty': False})

    @property
    def job(self):
        return job_of(self.d)

    def bind_route(self):
        """Bind the requested audio host before any device write; no automatic host change."""
        from podgoai.record.asio_driver_guard import require_asio_open_allowed

        require_asio_open_allowed(self.d["audio_route"])
        route = self.receipt('audio-route')
        if route is not None:
            return route
        from podgoai.record import device_binding
        host = self.d['audio_route']
        if host == 'asio':
            try:
                route = device_binding.asio_route()
                binding = self.d['device']
                if binding['input']['host'].lower() == 'asio' and (
                        route['device'] != binding['input']['index']
                        or route['device'] != binding['output']['index']):
                    raise device_binding.RouteUnverified(
                        'route_unverified: ASIO endpoint differs from the selected pair')
            except device_binding.RouteUnverified as exc:
                self.persist('audio-route-failure', {'host': 'ASIO', 'error': str(exc), 'fallback': None}, 'blocked')
                raise
        else:
            binding = self.d['device']
            route = {'host': 'WDM-KS', 'name': binding['input']['name'], 'channels': 4, 'rate': out.RATE,
                     'input': binding['input']['index'], 'output': binding['output']['index'],
                     'evidence': {'enumerated': True, 'channels_ok': True, 'rate_ok': None, 'signal_received': None}}
        return self.persist('audio-route', route, 'bound')

    def audio_route(self):
        route = self.receipt('audio-route')
        return route if route and route['host'] == 'ASIO' else None

    def render(self, dry, rate, phase):
        route = self.receipt('audio-route')
        evidence = dict(route['evidence'])
        try:
            result = super().render(dry, rate, phase)
        except Exception as exc:
            readiness = self.receipt('readiness') or {}
            if readiness.get('stream_opened'):
                evidence['rate_ok'] = bool(readiness.get('stream_verified'))
                evidence['signal_received'] = bool(readiness.get('signal_received'))
            self.persist('audio-route', {**route, 'evidence': evidence, 'last_error': str(exc)}, 'bound')
            raise
        timings = result[2]
        evidence.update(rate_ok=timings.get('actual_stream_rate') == route['rate'],
                        channels_ok=list(timings.get('stream_channels') or [route['channels']] * 2)
                        == [route['channels']] * 2, signal_received=True)
        self.persist('audio-route', {**route, 'evidence': evidence}, 'stream_verified')
        return result

    def capture_key(self, identity):
        from podgoai.record.ab_capture import audible_digest
        from podgoai.record.device_binding import route_identity
        state = self.receipt('render-state')
        review = self.store.receipt('audio-review:'+self.job_id)
        fingerprint = json.loads(review['payload']).get('fingerprint') if review else None
        return out.fingerprint({
            'version': 2, 'input_sha256': identity,
            'window': {'start': 0, 'end': None, 'tail_seconds': 1.5, 'latency_pad_seconds': 1., 'sync_markers': 1},
            'audible_chain_fp': audible_digest(state), 'snapshot': (state or {}).get('snapshot'),
            'external_context': self.d['external_token'],
            'audio_route': route_identity(self.receipt('audio-route')),
            'driver_fingerprint': fingerprint,
            'rate': out.RATE, 'channels': {'replay': [2, 3], 'tone': 0}})

    def capture_folder(self, job_id):
        return out.takes_dir()/'output'/job_id/'captures'

    def cache_candidates(self, key):
        own = self.capture_folder(self.job_id)/(key+'.npz')
        paths = [own]
        if self.d.get('reuse_from_job'):
            paths.append(self.capture_folder(self.d['reuse_from_job'])/(key+'.npz'))
        others = sorted((out.takes_dir()/'output').glob('*/captures/'+key+'.npz'),
                        key=lambda p: p.stat().st_mtime, reverse=True)
        return paths + [p for p in others if p not in paths]

    def cache_target(self, key, refresh):
        return self.capture_folder(self.job_id)/(key+'.npz')

    def prepare(self, task, job):
        self.bind_route()
        if self.receipt('origin') is None:
            session = self.session_state() or {}
            if session.get('dirty'):
                self.require_permission(RELEASE_UNSAVED, session)
        return super().prepare(task, job)

    def require_permission(self, action, session):
        """Proceed only with a grant bound to this job, action, target and live fingerprint."""
        state = self.call('status')
        preset = session.get('preset') or (state.get('setlist'), state.get('slot'))
        target = _target(*preset)
        fingerprint = self.observed()['native_id']
        key = permission_key(self.job_id, action)
        row = self.store.receipt(key)
        previous = json.loads(row['payload']) if row else None
        if row and row['state'] == 'granted' and previous['target'] == target \
                and previous['current_fingerprint'] == fingerprint:
            self.store.write_receipt(key, self.job_id, 'granted', {**previous, 'used': True})
            return previous
        folder = out.takes_dir()/'output'/self.job_id
        preserved = sorted(str(p) for p in folder.glob('*.msgpack')) if folder.is_dir() else []
        preserved += [t['id'] for t in self.store.snapshot(self.job_id)['tasks']
                      if t['kind'] in ('capture_a', 'capture_b') and t['state'] == 'completed']
        same_slot = state.get('slot') == out.parse_slot(target['slot'])
        payload = {
            'job_id': self.job_id, 'stage': 'prepare', 'blocked_action': action, 'target': target,
            'current_fingerprint': fingerprint, 'preserved': preserved,
            'untracked_edits': bool(session.get('untracked_dirty')),
            'release_effect': 'recalling the work slot releases the unsaved edit buffer of '+target['slot'],
            'return_path': ('the job backs up this buffer before its first write and returns it by '
                            'scalar re-apply with full native-body verification; it never saves '
                            'the original, clears session history or calls restore_session'),
            'scalar_reapply_possible': None if session.get('untracked_dirty') else True,
            'buffer_is_target': same_slot,
            'previous': ({'state': row['state'], 'fingerprint': previous.get('current_fingerprint'),
                          'target': previous.get('target')} if row else None),
        }
        if payload['untracked_edits']:
            payload['scalar_reapply_note'] = ('structural edits outside restore history are returned '
                                              'only if their native body verifies; otherwise recovery_required')
        self.store.write_receipt(key, self.job_id, 'requested', payload)
        raise PermissionRequired(payload)

    def resume_fingerprint(self, job):
        """Before resuming, compare the WIP buffer with the job's last verified fingerprint.

        A buffer that fell back to the stored WIP copy (for example after a pedal
        restart) invalidates configure and later stages only; earlier receipts and
        stored captures stay and are reused by cache key. Any other buffer stops.
        """
        done = {t['kind'] for t in job['tasks'] if t['state'] == 'completed'}
        pending = [t for t in job['tasks'] if t['state'] != 'completed' and t['kind'] in HANDLERS]
        owner, work = self.receipt('owner'), self.receipt('work')
        if 'configure' not in done or not pending or pending[0]['kind'] in ('finalize_apply', 'finalize_verify') \
                or not owner or not work or work.get('released'):
            return None
        observed = self.observed()
        if observed['native_id'] in owner['allowed_ids']:
            return None
        if observed['state'].get('slot') != work['slot'] or observed['native_id'] != work.get('stored_id'):
            self.persist('resume-fingerprint', {'observed': observed['native_id'],
                                                'allowed': owner['allowed_ids'], 'stored': work.get('stored_id')}, 'mismatch')
            raise RuntimeError('resume_fingerprint_unknown: WIP buffer matches neither the job state nor its stored copy')
        owner['allowed_ids'] = [observed['native_id']]
        self.persist('owner', owner, 'readback_verified')
        reset = self.store.invalidate(self.job_id, 'configure', 'wip_buffer_returned_to_stored_copy',
                                      keep_kinds=('preflight',))
        self.persist('resume-fingerprint', {'observed': observed['native_id'], 'invalidated': reset}, 'invalidated')
        return reset

    def refresh_requested(self, task):
        return task['payload'].get('side') in self.d.get('refresh', [])

    def cached_capture(self, task):
        """True when a valid stored render exists for this task; recovery may use it without audio."""
        take = task['payload']['take']
        _, _, identity = self.input(take)
        if self.refresh_requested(task) or self.receipt('audio-route') is None:
            return False
        import hashlib
        key = self.capture_key(identity)
        for path in self.cache_candidates(key):
            if not path.is_file():
                continue
            try:
                with np.load(path, allow_pickle=False) as cached:
                    meta = json.loads(str(cached['metadata']))
                    if meta.get('key') == key and hashlib.sha256(cached['output'].tobytes()).hexdigest() \
                            == meta.get('output_sha256'):
                        return True
            except (OSError, ValueError, KeyError):
                continue
        return False

    def capture(self, task, job):
        side = task['payload']['side']
        result = super().capture(task, job)
        problem = capture_problem(result)
        from pathlib import Path
        source = Path(result['cache']).parent.parent.name if result['reused_output'] else self.job_id
        result.update(side=side, new_capture=not result['reused_output'], reused=bool(result['reused_output']),
                      reused_from_job=source if source != self.job_id else None,
                      error_code=problem, valid=problem is None)
        if problem == 'alignment_failed':
            # Attack/sustain values are never reported from an unverified alignment.
            result['event_level'] = {**(result.get('event_level') or {}), 'valid': False,
                                     'attack_db': None, 'common_sustain_db': None,
                                     'attack_common_sustain_db': None}
        return result

    def adjust(self, task, job):
        changes = task['payload']['changes']
        intent = self.receipt('adjust-intent')
        owner = self.receipt('owner')
        if intent is None:
            observed = self.assert_owner()
        else:
            # A lost response after the write: compare the device before any retry.
            observed = self.observed()
            if observed['state'].get('slot') != owner['slot']:
                raise RuntimeError('adjust resume found a different slot; refusing to write')
        before = intent['before'] if intent else observed['state']
        current = observed['state']
        problems = _untouched(before, current, changes)
        if problems:
            raise RuntimeError('state outside the allowed changes before adjust: '+'; '.join(problems))
        snapshot = self.d.get('snapshot', before.get('snapshot'))
        if current.get('snapshot') != snapshot:
            raise RuntimeError('adjust requires the configured snapshot')
        self.persist('adjust-intent', {'before': before, 'changes': changes}, 'pending')
        for change in changes:
            if _matches(current, [change]):
                continue
            if 'enabled' in change:
                self.call('set_bypass', change['slot'], change['enabled'])
            else:
                self.call('set_param', change['slot'], change['param'], change['value'])
        after = self.observed()
        state = after['state']
        if not _matches(state, changes):
            raise RuntimeError('adjusted values differ on readback')
        problems = _untouched(before, state, changes)
        if problems:
            raise RuntimeError('readback changed more than requested: '+'; '.join(problems))
        owner['allowed_ids'] = [after['native_id']]
        self.persist('owner', owner, 'readback_verified')
        self.persist('expected', {'snapshot': state['snapshot'],
            'enabled': {str(b['slot']): b['enabled'] for b in state['chain'] if b.get('model')}})
        from podgoai.record.ab_capture import reamp_preset
        self.persist('render-state', reamp_preset(state))
        changed = {c['slot'] for c in changes}
        self.persist('adjust-intent', {'before': before, 'changes': changes}, 'verified')
        return {'readback_verified': True, 'edit_applied': True, 'storage_verified': False,
                'changed_blocks': [_block(state, s) for s in sorted(changed)]}

    def listen(self, task, job):
        captures = [t for t in job['tasks'] if t['kind'] in ('capture_a', 'capture_b')]
        problems = [{'task': t['id'], 'side': t['payload']['side'],
                     'reason': capture_problem(t.get('result')) if t['state'] == 'completed' else 'missing_capture'}
                    for t in captures]
        problems = [p for p in problems if p['reason']]
        adjusted = any(t['kind'] == 'adjust' and t['state'] == 'completed' for t in job['tasks'])
        sides = {t['payload']['side'] for t in captures}
        purpose = self.job['purpose']
        note = (None if purpose == 'setting_change'
                else 'different DI, not interpretable as a setting effect' if purpose == 'guitar_operation'
                else 'preset output comparison')
        if problems or sides != set(SIDES):
            reason = problems[0]['reason'] if problems else 'missing_side'
            return {'result': {'edit_applied': adjusted, 'ab_ready': False, 'reason': reason,
                               'problems': problems, 'interpretation': note}}
        return {'result': {'edit_applied': adjusted, 'ab_ready': True, 'interpretation': note,
                           'same_di_required': self.job['same_di_required'],
                           'captures': {t['id']: t['result']['cache'] for t in captures}},
                'wait_for_listen': True}

    def finalize_apply(self, task, job):
        choice = self.store.receipt('listening-choice:'+self.job_id)
        scope = self.job['scope']
        listen = next((t.get('result') or {} for t in job['tasks'] if t['kind'] == 'listen'), {})
        if not listen.get('ab_ready'):
            return {'skipped': 'ab_not_ready'}
        if choice is None:
            raise RuntimeError('missing_evidence: listening choice receipt')
        selected = json.loads(choice['payload']).get('listening_choice')
        if selected != 'adopt_b':
            return {'skipped': 'listening_'+str(selected)}
        if scope['save_scope'] != 'target' or not scope['save_original']:
            return {'skipped': 'save_scope_excludes_target'}
        pending = self.receipt('finalize-save')
        if pending:
            # A dispatched save is never resent; storage is read in finalize_verify.
            return {'resumed': True, 'save_acknowledged': pending.get('acknowledged', False),
                    'storage_verified': False}
        origin, work = self.receipt('origin'), self.receipt('work')
        if not work or work.get('job_id') != self.job_id or work.get('released'):
            raise RuntimeError('wip_not_owned: job WIP receipt missing or released')
        changes = self.d['changes']
        current = self.call('status')
        if current.get('slot') == work['slot']:
            # B lives only in this unsaved WIP buffer; it must still hold the listened values.
            if current.get('name') != work['name'] or not _matches(current, changes):
                raise RuntimeError('wip_changed: WIP buffer no longer holds the listened B values')
        else:
            listed = {p['slot']: p.get('name') for p in self.call('list_presets', 'user')['presets']}
            if listed.get(work['slot']) != work['name']:
                raise RuntimeError('wip_not_owned: WIP slot name changed')
        self.call('recall', 1, origin['slot'])
        target = self.observed()
        if target['clone_id'] != origin['clone_id']:
            self.persist('target-changed', {'expected': origin['clone_id'], 'observed': target['clone_id']})
            raise RuntimeError('target_changed: target preset differs from the one measured')
        before = target['state']
        snapshot = self.d.get('snapshot', before.get('snapshot'))
        if before.get('snapshot') != snapshot:
            self.call('set_snapshot', snapshot)
            before = self.call('status')
        for change in changes:
            if 'enabled' in change:
                self.call('set_bypass', change['slot'], change['enabled'])
            else:
                self.call('set_param', change['slot'], change['param'], change['value'])
        after = self.call('status')
        problems = _untouched(before, after, changes)
        if not _matches(after, changes) or problems:
            raise RuntimeError('target edit buffer differs before save: '+'; '.join(problems or ['values']))
        expected = preset_state(after)
        self.persist('finalize-save', {'slot': origin['slot'], 'expected': expected, 'changes': changes,
                                       'backup': origin['backup'], 'acknowledged': False}, 'pending')
        result = self.call('save_preset')
        if not (result.get('saved') or result.get('save_acknowledged')):
            raise RuntimeError('target save not acknowledged; stored-slot readback required')
        self.persist('finalize-save', {'slot': origin['slot'], 'expected': expected, 'changes': changes,
                                       'backup': origin['backup'], 'acknowledged': True}, 'acknowledged')
        return {'save_acknowledged': True, 'storage_verified': False}

    def finalize_verify(self, task, job):
        applied = next((t.get('result') or {} for t in job['tasks'] if t['kind'] == 'finalize_apply'), {})
        if applied.get('skipped'):
            return {'skipped': applied['skipped']}
        payload = self.receipt('finalize-save')
        if not payload:
            raise RuntimeError('missing_evidence: target save receipt')
        work, origin = self.receipt('work'), self.receipt('origin')
        expected = payload['expected']
        # Away and back: the edit buffer must come from storage, not from the last write.
        self.call('recall', 1, work['slot'])
        self.call('recall', 1, origin['slot'])
        state = self.call('status')
        if state.get('snapshot') != expected['snapshot']:
            self.call('set_snapshot', expected['snapshot'])
            state = self.call('status')
        if preset_state(state) != expected:
            raise RuntimeError('stored target differs from the adopted result; WIP retained')
        native = self.observed()['native_id']
        self.persist('finalize-save', {**payload, 'storage_verified': True}, 'verified')
        origin['device_native_ids'] = sorted(set(origin.get('device_native_ids', []) + [native]))
        origin['target_saved_by_job'] = native
        self.persist('origin', origin)
        return {'storage_verified': True, 'readback_verified': True, 'slot': origin['slot']}


HANDLERS = ('prepare', 'configure', 'preflight', 'capture_a', 'adjust', 'capture_b', 'listen',
            'finalize_apply', 'finalize_verify')


def _handler(adapter, kind):
    return {'capture_a': adapter.capture, 'capture_b': adapter.capture}.get(kind) or getattr(adapter, kind)


def _reconcile(store, job_id, adapter):
    """Resume rules: cached captures resume without audio; other uncertain stages re-read the device."""
    for task in store.snapshot(job_id)['tasks']:
        if task['state'] not in ('uncertain', 'running'):
            continue
        if task['kind'] in ('capture_a', 'capture_b'):
            if adapter.cached_capture(task):
                with store.db:
                    store.db.execute("UPDATE tasks SET state='pending',error=NULL WHERE job_id=? AND id=?",
                                     (job_id, task['id']))
                continue
            return 'capture_uncertain_audio_retry_requires_approval'
        if task['kind'] == 'finalize_apply' and adapter.receipt('finalize-save'):
            # Save may have reached the device; only storage readback decides.
            with store.db:
                store.db.execute("UPDATE tasks SET state='completed',error=NULL,result=? WHERE job_id=? AND id=?",
                                 (json.dumps({'resumed': True, 'storage_verified': False}), job_id, task['id']))
            continue
        with store.db:
            store.db.execute("UPDATE tasks SET state='pending',error=NULL WHERE job_id=? AND id=?",
                             (job_id, task['id']))
    return None


def run(store, job_id, adapter):
    blocked = _reconcile(store, job_id, adapter)
    failure = None
    abort = adapter.receipt('abort')
    if blocked:
        failure = blocked
        adapter.persist('failure', {'kind': 'capture', 'error': blocked, 'stream_open_allowed': False})
    elif not abort:
        try:
            adapter.resume_fingerprint(store.snapshot(job_id))
        except Exception as exc:
            failure = str(exc)
            adapter.persist('failure', {'kind': 'resume', 'error': failure})
    if not blocked and not abort and not failure:
        for task in store.snapshot(job_id)['tasks']:
            if task['kind'] not in HANDLERS or task['state'] == 'completed':
                continue
            if adapter.receipt('abort') or store.snapshot(job_id)['state'] in ('paused', 'cancelled'):
                abort = {'reason': 'control_requested'}
                break
            with store.db:
                store.db.execute("UPDATE tasks SET state='running' WHERE job_id=? AND id=?", (job_id, task['id']))
                store.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
            try:
                adapter.current_task = task['id']
                outcome = _handler(adapter, task['kind'])(task, store.snapshot(job_id))
                waits = isinstance(outcome, dict) and outcome.get('wait_for_listen')
                result = outcome.get('result') if isinstance(outcome, dict) and 'result' in outcome else outcome
                store.finish(job_id, task['id'], result)
                if task['kind'] == 'listen' and not result.get('ab_ready'):
                    _skip_finalize(store, job_id, 'ab_not_ready')
                if waits:
                    store.control(job_id, 'awaiting_listen')
                    store.event(job_id, 'awaiting_listen', {'job_id': job_id, 'state': 'awaiting_listen'})
                    return store.snapshot(job_id)
            except PermissionRequired as request:
                # Nothing was written: the task returns to pending and nothing needs restoring.
                with store.db:
                    store.db.execute("UPDATE tasks SET state='pending',error=? WHERE job_id=? AND id=?",
                                     (str(request), job_id, task['id']))
                store.control(job_id, 'awaiting_permission')
                count = sum(1 for e in store.events() if e['job_id'] == job_id
                            and e['kind'].startswith('awaiting_permission'))
                store.event(job_id, f'awaiting_permission:{count}', request.payload)
                return store.snapshot(job_id)
            except Exception as exc:
                store.uncertain(job_id, task['id'], exc)
                failure = str(exc)
                adapter.persist('failure', {'task': task['id'], 'kind': task['kind'], 'error': failure})
                break
    job = store.snapshot(job_id)
    save_uncertain = any(t['kind'] in ('finalize_apply', 'finalize_verify') and t['state'] in ('uncertain', 'running')
                         for t in job['tasks'])
    recovery = {}
    if save_uncertain:
        # The WIP and original backup stay until stored content is verified.
        recovery = {'restore': {'readback_verified': False, 'error': 'held: target save uncertain'},
                    'cleanup': {'readback_verified': False, 'error': 'held: WIP kept for recovery'}}
    else:
        for kind, method in (('restore', adapter.restore), ('cleanup', adapter.cleanup)):
            task = next(t for t in store.snapshot(job_id)['tasks'] if t['kind'] == kind)
            if task['state'] == 'completed':
                recovery[kind] = task['result']
                continue
            if kind == 'cleanup' and not recovery.get('restore', {}).get('readback_verified'):
                recovery[kind] = {'readback_verified': False, 'error': 'original recovery pending'}
                continue
            with store.db:
                store.db.execute("UPDATE tasks SET state='running' WHERE job_id=? AND id=?", (job_id, task['id']))
            try:
                adapter.current_task = task['id']
                result = method(task, store.snapshot(job_id))
                store.finish(job_id, task['id'], result)
                recovery[kind] = result
            except Exception as exc:
                store.uncertain(job_id, task['id'], exc)
                recovery[kind] = {'readback_verified': False, 'error': str(exc)}
    adapter.persist('recovery', recovery)
    job = store.snapshot(job_id)
    complete = all(t['state'] == 'completed' for t in job['tasks'])
    if complete:
        state = 'completed'
    elif save_uncertain or not all(r.get('readback_verified') for r in recovery.values()):
        state = 'recovery_required'
    elif abort:
        state = 'aborted'
    elif adapter.receipt('slot-search-exhausted'):
        state = 'awaiting_work_slot'
    else:
        state = 'blocked_device'
    with store.db:
        store.db.execute('UPDATE jobs SET state=? WHERE id=?', (state, job_id))
    store.event(job_id, state, {'error': failure, 'recovery': recovery})
    return store.snapshot(job_id)


def _skip_finalize(store, job_id, reason):
    with store.db:
        store.db.execute("UPDATE tasks SET state='completed',result=? WHERE job_id=? "
                         "AND kind IN ('finalize_apply','finalize_verify') AND state='pending'",
                         (json.dumps({'skipped': reason}), job_id))


def record_choice(store, job, preference, notes=''):
    """Store keep_a / adopt_b / hold_both; finalization runs only for adopt_b within save scope."""
    choice = PREFERENCE.get(preference, preference)
    if choice not in CHOICES:
        raise ValueError('choice must be keep_a, adopt_b or hold_both')
    if job['state'] != 'awaiting_listen':
        raise ValueError('job is not awaiting listening')
    scope = job_of(job['definition'])['scope']
    finalize = choice == 'adopt_b' and scope['save_scope'] == 'target' and scope['save_original']
    payload = {'listening_choice': choice, 'preference': preference, 'notes': notes,
               'adopted': choice == 'adopt_b', 'finalization_authorized': finalize,
               'device_applied': False, 'target_preset_saved': False}
    store.write_receipt('listening-choice:'+job['id'], job['id'], 'recorded', payload)
    if not finalize:
        _skip_finalize(store, job['id'], 'listening_'+choice if choice != 'adopt_b' else 'save_scope_excludes_target')
    with store.db:
        store.db.execute("UPDATE jobs SET state='ready' WHERE id=?", (job['id'],))
    store.event(job['id'], 'listening_choice', payload)
    return payload


def answer_permission(store, job, action, target, fingerprint, approved):
    """Bind a user's answer to this job, action, target and fingerprint; nothing broader."""
    if job['state'] != 'awaiting_permission':
        return {'ok': False, 'error': 'job is not awaiting permission', 'state': job['state']}
    key = permission_key(job['id'], action)
    row = store.receipt(key)
    if row is None or row['state'] != 'requested':
        return {'ok': False, 'error': 'no open permission request for '+str(action)}
    request = json.loads(row['payload'])
    if not _same_target(request['target'], target):
        return {'ok': False, 'error': 'permission_target_mismatch', 'requested_target': request['target'],
                'note': 'consent for another preset never releases this one'}
    if fingerprint != request['current_fingerprint']:
        return {'ok': False, 'error': 'permission_fingerprint_mismatch',
                'requested_fingerprint': request['current_fingerprint']}
    if type(approved) is not bool:
        raise ValueError('approved must be true or false')
    decision = {**request, 'approved': approved, 'grant': {'job_id': job['id'], 'action': action,
                'target': request['target'], 'fingerprint': fingerprint} if approved else None}
    store.write_receipt(key, job['id'], 'granted' if approved else 'denied', decision)
    with store.db:
        store.db.execute('UPDATE jobs SET state=? WHERE id=?', ('ready' if approved else 'cancelled', job['id']))
    store.event(job['id'], 'permission_granted' if approved else 'permission_denied',
                {'action': action, 'target': request['target']})
    return {'ok': True, 'job_id': job['id'], 'approved': approved,
            'state': 'ready' if approved else 'cancelled', 'device_changed': False}


def external_denial(store, job, stage, source, reason):
    """Record a denial seen by the client or runtime; the job state itself is unchanged."""
    for name, value in (('stage', stage), ('source', source), ('reason', reason)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(name+' is required')
    key = 'external-denials:'+job['id']
    row = store.receipt(key)
    entries = json.loads(row['payload'])['entries'] if row else []
    entry = {'stage': stage, 'source': source, 'reason': reason}
    entries.append(entry)
    store.write_receipt(key, job['id'], 'recorded', {'entries': entries})
    store.event(job['id'], f'external_denial:{len(entries) - 1}', entry)
    last = next((t for t in reversed(job['tasks']) if t['state'] in ('completed', 'uncertain', 'running')), None)
    return {'ok': True, 'job_id': job['id'], 'recorded': entry, 'state': job['state'],
            'last_confirmed_stage': ({'task': last['id'], 'kind': last['kind'], 'state': last['state']}
                                     if last else None)}


def summary(job, store):
    from podgoai.record.status_summary import job_evidence
    report = out.summary(job, store)
    report.pop('measurement', None)
    report.pop('measurement_completed', None)
    report['source_preset_saved'] = bool(job_evidence(job, store)['storage_verified'])
    report['storage_verification_scope'] = 'target_preset_away_back'
    return {**report, **job_evidence(job, store)}

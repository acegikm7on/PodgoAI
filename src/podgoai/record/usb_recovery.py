"""Job-independent, bounded control recovery; never replays a device write.

No stage opens audio, changes a preset, discards session edits or starts jobs.
Multiple-device choice has an explicitly authorized 30-second heuristic fallback.
Unsaved-edit continuation always requires explicit approval; silence never approves.
Windows restart uses a durable, exact-instance, separately approved token.
"""
import json
import hashlib
import threading
import re
import time
import uuid
from dataclasses import asdict


class USBRecovery:
    def __init__(self, *, gate, lock, set_busy, guard, disconnect, connect,
                 enumerate_devices, note_work, directory, clock=time.time, edit_state=None, device_hint=None, schedule=None):
        self.gate, self.lock, self.set_busy = gate, lock, set_busy
        self.guard, self.disconnect, self.connect = guard, disconnect, connect
        self.enumerate_devices, self.note_work = enumerate_devices, note_work
        self.directory, self.clock = directory, clock
        self.last_attempt = {}
        self.latest = None
        self.failed_report = None
        self.edit_state = edit_state or (lambda: {'dirty': False})
        self.device_hint = device_hint or (lambda: None)
        self.schedule = schedule or self._timer
        self.scheduled = set()

    def _path(self, recovery_id):
        if not re.fullmatch(r'[a-f0-9]{32}', recovery_id):
            raise ValueError('invalid recovery_id')
        return self.directory / (recovery_id + '.json')

    def _save(self, report):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(report['recovery_id'])
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
        self.latest = dict(report)
        if report.get('state') == 'reconnect_failed':
            self.failed_report = dict(report)
        elif report.get('state') in ('control_verified', 'restart_verified'):
            self.failed_report = None
        return report

    def recent_failure(self):
        if self.latest and self.latest.get('state') in ('selection_pending', 'edits_approval_pending', 'edits_approval_denied'):
            return self.latest
        report = self.failed_report
        if not report or report.get('state') != 'reconnect_failed':
            return None
        control = report['control']
        key = (control['bus'], control['address'], control['product_id'])
        remaining = 30 - (self.clock()-self.last_attempt.get(key, float('-inf')))
        return {**report, 'retry_after_s': remaining} if remaining > 0 else None

    def _load(self, recovery_id):
        return json.loads(self._path(recovery_id).read_text(encoding='utf-8'))

    def run(self, *, stage='auto', recovery_id='', bus=None, address=None,
            instance_id='', physical_pair_confirmed=False, approval_token='', approved=False,
            edits_approval_token='', edits_approved=None):
        if stage not in ('auto', 'status', 'restart_device', 'cancel'):
            raise ValueError('stage must be auto, status, restart_device or cancel')
        if stage == 'status':
            return self._load(recovery_id)
        if (bus is None) != (address is None):
            raise ValueError('pass both bus and address')
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0
               for v in (bus, address) if v is not None):
            raise ValueError('bus/address must be nonnegative integers')
        with self.gate:
            if not self.set_busy(True):
                return {'ok': False, 'state': 'busy', 'automatic_retry': False}
        try:
            with self.lock:
                if not recovery_id and stage == 'auto' and self.latest and self.latest.get('state') in (
                        'selection_pending', 'edits_approval_pending', 'edits_approval_denied'):
                    recovery_id = self.latest['recovery_id']
                report = (self._load(recovery_id) if recovery_id else {
                    'recovery_id': uuid.uuid4().hex, 'created': self.clock(), 'steps': [],
                    'ok': False, 'state': 'prepared', 'control_verified': False,
                    'stream_verified': False, 'signal_received': False,
                    'measurement_resumed': False, 'preset_saved': False,
                    'automatic_retry': False})
                if stage == 'cancel':
                    report.update(ok=False, state='cancelled')
                    return self._save(report)
                if stage == 'auto' and report.get('state') in ('cancelled', 'control_verified'):
                    return report
                # Persist every attempt, including guard failures. No edits/stash clearing.
                self._save(report)
                try:
                    if not self._guard_edits(report, stage, edits_approval_token, edits_approved):
                        return self._save(report)
                    from podgoai.record.audio_resources import has_registered_handles
                    if has_registered_handles():
                        raise RuntimeError('another job owns audio resources; recover that job first')
                    if stage == 'restart_device':
                        return self._restart(report, instance_id, physical_pair_confirmed,
                                             approval_token, approved)
                    if report.get('restart', {}).get('state') in ('executing', 'outcome_uncertain'):
                        raise RuntimeError('device restart outcome uncertain; inspect it before reconnecting')
                    controls = [asdict(d) if not isinstance(d, dict) else dict(d)
                                for d in self.enumerate_devices()]
                    report['devices'] = controls
                    control = self._select(report, controls, bus, address)
                    if control is None:
                        return self._save(report)
                    edits = self.edit_state()
                    hint = self.device_hint()
                    if edits.get('dirty') and (not hint or
                            (hint['bus'], hint['address']) != (control['bus'], control['address'])):
                        report.update(ok=False, state='edits_device_selection_required',
                            error='unsaved edits must remain bound to their known original device; save/restore before switching devices')
                        return self._save(report)
                    previous = report.get('control')
                    if previous and previous != control:
                        report.update(ok=False, state='selection_required',
                                      error='recovery target changed; start a new recovery for that device')
                        return self._save(report)
                    key = (control['bus'], control['address'], control['product_id'])
                    elapsed = self.clock() - self.last_attempt.get(key, float('-inf'))
                    if elapsed < 30:
                        report.update(ok=False, state='cooldown', control_verified=False, retry_after_s=30-elapsed)
                        return self._save(report)
                    report.update(control=control, ok=False, state='reconnecting',
                                  control_verified=False)
                    self._save(report)
                    self.last_attempt[key] = self.clock()
                    # Do not use _session(): it might first reopen the same broken
                    # default connection before being able to close it.
                    self.disconnect()
                    report['steps'].append({'stage': 'release_control', 'verified': True})
                    report['steps'].append({'stage': 'reopen_control', 'attempted': True,
                                            'control_verified': False})
                    self._save(report)
                    try:
                        observed = self.connect(control)
                        if observed.get('ok') is not True:
                            raise RuntimeError(observed.get('error', 'control readback failed'))
                        report['steps'][-1]['control_verified'] = True
                        report.update(ok=True, state='control_verified', control_verified=True,
                                      observed_status=observed)
                        history = self.directory / 'last-selected.json'
                        temporary = history.with_suffix('.tmp')
                        temporary.write_text(json.dumps(control), encoding='utf-8')
                        temporary.replace(history)
                    except Exception as exc:
                        report.update(ok=False, state='reconnect_failed', error=str(exc),
                                      next_action='restart_device_requires_separate_approval')
                        try:
                            self.disconnect()
                        except Exception as close_error:
                            report['disconnect_error'] = str(close_error)
                    if report.get('edits_approval', {}).get('state') == 'approved':
                        report['edits_approval']['state'] = 'consumed'
                        report['session_history_retained'] = True
                        report['edit_buffer_preservation_verified'] = False
                    return self._save(report)
                except Exception as exc:
                    if stage == 'restart_device':
                        report.update(ok=False, request_error=str(exc))
                    else:
                        report.update(ok=False, state='blocked', error=str(exc))
                    return self._save(report)
        finally:
            self.note_work()
            with self.gate:
                self.set_busy(False)

    @staticmethod
    def _timer(delay, callback):
        timer = threading.Timer(delay, callback)
        timer.daemon = True
        timer.start()

    @staticmethod
    def _fingerprint(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def _guard_edits(self, report, stage, token, approved):
        current = self.edit_state()
        if not current.get('dirty'):
            self.guard()
            return True
        fingerprint = self._fingerprint(current)
        approval = report.get('edits_approval')
        if (approval and approval.get('fingerprint') == fingerprint and
                approval.get('stage') == stage and approval.get('expires', 0) > self.clock()):
            if approval['state'] == 'approved':
                return True  # Continue the already approved deferred operation.
            if token == approval['token'] and approval['state'] in ('pending', 'denied'):
                approval['state'] = 'approved' if approved is True else ('denied' if approved is False else 'pending')
                if approved is True:
                    report['state'] = approval.get('resume_state', 'prepared')
                    report['session_history_retained'] = True
                    report['edit_buffer_preservation_verified'] = False
                    return True
                report.update(ok=False, state='edits_approval_denied' if approved is False else 'edits_approval_pending')
                return False
            if approval['state'] == 'denied':
                report.update(ok=False, state='edits_approval_denied')
                return False
        else:
            resume_state = (approval.get('resume_state', 'prepared') if approval and
                approval.get('stage') == stage and report.get('state', '').startswith('edits_approval')
                else report.get('state', 'prepared'))
            approval = {'token': uuid.uuid4().hex, 'fingerprint': fingerprint, 'stage': stage,
                'resume_state': resume_state,
                'expires': self.clock()+900, 'state': 'pending',
                'scope': 'continue USB recovery with existing edits; no save/discard/measurement authorization',
                'edits': current,
                'warning': 'Windows device restart may invalidate the device edit buffer' if stage == 'restart_device' else
                           'Existing unsaved edits and restore history are retained; only the original device may reconnect'}
            report['edits_approval'] = approval
        report.update(ok=False, state='edits_approval_pending',
            question='There are unsaved edits. Continue USB connection recovery for this device without saving or discarding them?',
            silence_is_approval=False)
        return False

    def _schedule_choice(self, report):
        key = (report['recovery_id'], report['selection']['inventory_id'])
        if key in self.scheduled:
            return
        self.scheduled.add(key)
        def resume():
            self.scheduled.discard(key)
            # A user response or cancellation wins the race. run() rechecks
            # the persisted state under the same gate and lock before hardware.
            try:
                current = self._load(key[0])
                if current.get('state') == 'selection_pending' and current.get('selection', {}).get('inventory_id') == key[1]:
                    self.run(recovery_id=key[0])
            except Exception:
                pass  # Persisted pending request can be resumed explicitly.
        self.schedule(max(0, report['selection']['deadline']-self.clock()), resume)

    def _select(self, report, controls, bus, address):
        if bus is not None:
            matches = [d for d in controls if (d['bus'], d['address']) == (bus, address)]
            if len(matches) != 1:
                report.update(ok=False, state='selection_required', error='requested device is absent or ambiguous')
                return None
            report['selection_result'] = {'basis': 'user_choice', 'control': matches[0]}
            return matches[0]
        if not controls:
            report.update(ok=False, state='disconnected')
            return None
        selection = report.get('selection')
        inventory_id = self._fingerprint(sorted(controls, key=lambda d:(d['bus'],d['address'])))
        # If the question was shown, do not skip its deadline or guess a new
        # device simply because one disappeared during the response window.
        if len(controls) == 1 and not selection:
            return controls[0]
        if not selection or selection['inventory_id'] != inventory_id:
            selection = {'inventory_id': inventory_id, 'choices': controls,
                         'asked_at': self.clock(), 'deadline': self.clock()+30}
            report['selection'] = selection
        if self.clock() < selection['deadline']:
            report.update(ok=False, state='selection_pending',
                question='Please select the POD Go to connect. If there is no answer within 30 seconds, one will be chosen automatically based on connection history and model.',
                selection_timeout_s=30, fallback_authorized=True)
            self._save(report)
            self._schedule_choice(report)
            return None
        hint = self.device_hint()
        history_path = self.directory / 'last-selected.json'
        try:
            last = json.loads(history_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            last = None
        def rank(d):
            reasons=[]; score=0
            if hint and d == hint: score+=100; reasons.append('current_control')
            if last and d == last: score+=80; reasons.append('last_verified_control')
            if d.get('product_id') == 0x4247: score+=20; reasons.append('known_pod_go_model')
            if 'pod go' in str(d.get('product_name', '')).lower(): score+=10; reasons.append('pod_go_name')
            return score, reasons
        ranked = sorted(controls, key=lambda d:(-rank(d)[0], d['bus'], d['address'], d['product_id']))
        chosen = ranked[0]
        report['selection_result'] = {'basis': 'timeout_heuristic', 'control': chosen,
            'score': rank(chosen)[0], 'reasons': rank(chosen)[1],
            'confidence': 'tie_stable_bus_address' if len(ranked)>1 and rank(ranked[0])[0]==rank(ranked[1])[0] else 'ranked',
            'physical_identity_proven': False}
        return chosen

    def _restart(self, report, instance, confirmed, token, approved):
        from podgoai.record.output_recovery import check_instance, instance_state, restart_instance
        if report.get('state') != 'reconnect_failed':
            raise ValueError('one failed scoped soft reconnect is required before a restart request')
        approval = report.get('restart')
        if not token:
            if approval:
                raise ValueError('an existing restart request must not be replaced; inspect its token/state')
            if confirmed is not True:
                raise ValueError('confirm exact Windows instance belongs to the selected physical pedal')
            check_instance(instance, {'control': report['control']})
            observed = instance_state(instance)
            approval = {'token': uuid.uuid4().hex, 'instance_id': instance,
                        'state': 'approval_pending', 'expires': self.clock()+900,
                        'observed': observed, 'device_restart_attempted': False}
            report['restart'] = approval
            report['administrator_approval_required'] = True
            return self._save(report)
        if (not approval or token != approval['token'] or self.clock() > approval['expires']
                or approval['state'] != 'approval_pending'):
            raise ValueError('restart token expired, consumed or mismatched')
        if approved is not True:
            approval['state'] = 'approval_denied'
            return self._save(report)
        # Ensure no unrelated playback is interrupted. Never auto-kill other apps.
        from podgoai.record.audio_sessions import require_idle
        require_idle()
        self.disconnect()
        approval.update(state='executing', device_restart_attempted=True)
        self._save(report)  # Write ahead before UAC; never replay on crash/timeout.
        try:
            result = restart_instance(approval['instance_id'])
        except Exception as exc:
            approval.update(state='outcome_uncertain', error=str(exc))
            report.update(ok=False, state='restart_outcome_uncertain')
        else:
            approval.update(state='restart_verified', result=result)
            report.update(ok=True, state='restart_verified', new_selection_required=True,
                          control_verified=False)
        return self._save(report)

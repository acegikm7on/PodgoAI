"""Read-only Windows driver inventory; no PortAudio stream is opened.

Failures carry a stable code so a caller can tell an old review from a changed
driver, a failed inventory query or an unwritable record, and ask only for what
actually changed.
"""
import hashlib
import json
import os
import subprocess
import time
import uuid
from podgoai.record.takes import takes_dir

REVIEW_MAX_AGE_S = 86400
INVENTORY_ATTEMPTS = 2


class AudioReviewError(RuntimeError):
    """RuntimeError with a stable `code` and a structured `detail` mapping."""

    def __init__(self, code, message, **detail):
        super().__init__(code + ': ' + message)
        self.code = code
        self.detail = {'code': code, 'message': message, **detail}


def _inventory_once():
    script = "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); Get-CimInstance Win32_PnPSignedDriver | Where-Object { $_.DeviceName -match 'POD Go|Line 6' -or $_.DeviceID -match 'VID_0E41' } | Select-Object DeviceName,DeviceID,DriverVersion,DriverDate,InfName,Manufacturer | ConvertTo-Json -Compress"
    from podgoai.win_process import hidden_kwargs
    result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-WindowStyle','Hidden','-Command',script],
                          capture_output=True,text=True,encoding="utf-8-sig",timeout=30,
                          **hidden_kwargs())
    if result.returncode:
        raise RuntimeError('Windows driver inventory failed: '+result.stderr[:500])
    drivers=json.loads(result.stdout or '[]')
    if isinstance(drivers,dict): drivers=[drivers]
    drivers=sorted(drivers,key=lambda d:d.get('DeviceID',''))
    identity=[{k:d.get(k) for k in ('DeviceID','DriverVersion','InfName')} for d in drivers]
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    dump_dir=__import__('pathlib').Path('C:/Windows/Minidump')
    try:
        dumps = []
        for path in dump_dir.glob('*.dmp'):
            info = path.stat()
            dumps.append({'name': path.name, 'size': info.st_size, 'modified_at': info.st_mtime})
    except OSError: dumps=[]
    return {'fingerprint':fingerprint,'drivers':drivers,'dump_files':dumps,
            'route':'WDM-KS 4-channel USB 3/4','requested_rate':48000,
            'stream_opened':False,'safe_driver_proven':False}


def inventory():
    """Driver inventory; one bounded retry of this read-only query, never of audio.

    A PowerShell timeout or empty/garbled reply is a query failure, not evidence
    about the driver, and is reported as `audio_review_inventory_failed`.
    """
    failures = []
    for attempt in range(1, INVENTORY_ATTEMPTS + 1):
        try:
            report = _inventory_once()
            report['inventory_attempts'] = attempt
            return report
        except Exception as exc:  # query failed; the driver state is unknown
            failures.append({'attempt': attempt, 'type': type(exc).__name__, 'error': str(exc)[:300]})
            if attempt < INVENTORY_ATTEMPTS:
                time.sleep(.5)
    raise AudioReviewError('audio_review_inventory_failed',
        'Windows driver inventory could not be read; this says nothing about the driver or the '
        'recorded review. It is a read-only query, so asking again is safe.',
        failures=failures, retry_safe=True, stream_opened=False)


def _driver_changes(old, new):
    """Per-device differences between two inventories, keyed by DeviceID."""
    def keyed(rows):
        return {d.get('DeviceID'): d for d in rows or [] if isinstance(d, dict) and d.get('DeviceID')}
    before, after = keyed(old), keyed(new)
    changes = []
    for device in sorted(set(before) | set(after)):
        a, b = before.get(device), after.get(device)
        name = (b or a).get('DeviceName')
        if a is None:
            changes.append({'device': device, 'name': name, 'change': 'added', 'to': b.get('DriverVersion')})
        elif b is None:
            changes.append({'device': device, 'name': name, 'change': 'removed', 'from': a.get('DriverVersion')})
        elif (a.get('DriverVersion'), a.get('InfName')) != (b.get('DriverVersion'), b.get('InfName')):
            changes.append({'device': device, 'name': name, 'change': 'version_changed',
                            'from': a.get('DriverVersion'), 'to': b.get('DriverVersion')})
    return changes


def _write_record(path, entry):
    """Write atomically and read it back; a half-written file never counts as a review."""
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(entry), encoding='utf-8')
        os.replace(temporary, path)
        stored = json.loads(path.read_text(encoding='utf-8'))
        if stored.get('fingerprint') != entry.get('fingerprint') or stored.get('created') != entry.get('created'):
            raise OSError('record read back differently from what was written')
    except (OSError, ValueError) as exc:
        try: temporary.unlink()
        except OSError: pass
        raise AudioReviewError('audio_review_record_write_failed',
            'The review could not be stored, so it is not in effect: ' + str(exc)[:200],
            path=str(path), error_type=type(exc).__name__, record_saved=False) from exc


def _read_record(path):
    try:
        entry = json.loads(path.read_text(encoding='utf-8'))
        entry['created'], entry['fingerprint']  # required fields
        return entry
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AudioReviewError('audio_review_record_unreadable',
            'The stored review record exists but cannot be read; it was not used. '
            'Record the review again.', path=str(path), error_type=type(exc).__name__) from exc


def _previous(entry):
    return {'created': entry.get('created'), 'confirmed_48k': bool(entry.get('confirmed_48k')),
            'driver_path_reviewed': bool(entry.get('driver_path_reviewed')),
            'dump_reviewed': bool(entry.get('dump_reviewed')), 'notes': entry.get('notes'),
            'scope': entry.get('scope', 'review')}


def review_state(entry, current, now=None):
    """Classify one stored record against the current inventory. No I/O."""
    now = time.time() if now is None else now
    age = now - entry['created']
    expired = age > REVIEW_MAX_AGE_S
    changed = entry['fingerprint'] != current['fingerprint']
    state = ('expired_and_driver_changed' if expired and changed else 'expired' if expired
             else 'driver_changed' if changed else 'valid')
    detail = {'state': state, 'age_hours': round(age / 3600, 2), 'max_age_hours': REVIEW_MAX_AGE_S / 3600,
              'expires_in_hours': round(max(0.0, REVIEW_MAX_AGE_S - age) / 3600, 2),
              'driver_fingerprint_changed': changed, 'previous_review': _previous(entry)}
    if changed:
        detail['driver_changes'] = _driver_changes(entry.get('drivers'), current.get('drivers'))
    return detail


_MESSAGES = {
    'expired': ('audio_review_expired',
        'The recorded review is older than the 24 h limit; the Windows/Line 6 drivers are unchanged. '
        'Record it again with podgo_audio_review after the user re-confirms 24-bit/48 kHz and the route '
        'are still as before (the previous answers are in previous_review).'),
    'driver_changed': ('audio_review_driver_changed',
        'The Windows/Line 6 driver inventory differs from the one that was reviewed (see driver_changes). '
        'The user must review the new driver path before audio.'),
    'expired_and_driver_changed': ('audio_review_expired_and_driver_changed',
        'The recorded review is older than 24 h and the driver inventory has changed (see driver_changes). '
        'The user must review again before audio.'),
}


def review_status(current=None):
    """Read-only status of the stored review; never raises for expected states."""
    path = takes_dir() / 'audio-review.json'
    if not path.exists():
        return {'state': 'missing', 'record': str(path)}
    try:
        entry = _read_record(path)
    except AudioReviewError as exc:
        return {'state': 'record_unreadable', **exc.detail}
    try:
        current = current or inventory()
    except AudioReviewError as exc:
        return {'state': 'inventory_failed', 'previous_review': _previous(entry), **exc.detail}
    return review_state(entry, current)


def review(report, *, confirmed_48k, driver_path_reviewed, dump_reviewed, notes):
    if not report['drivers'] or not all((confirmed_48k,driver_path_reviewed,dump_reviewed)) or not notes.strip():
        raise ValueError('driver inventory and explicit rate/path/crash review with notes are required')
    entry={'fingerprint':report['fingerprint'],'drivers':report['drivers'],'confirmed_48k':True,'created':time.time(),
           'notes':notes,'driver_path_reviewed':True,'dump_reviewed':True}
    _write_record(takes_dir()/'audio-review.json', entry)
    return entry


def _only_usb_composite_version_changed(previous, current, changes):
    old = {row.get('DeviceID'): row for row in previous}
    new = {row.get('DeviceID'): row for row in current}
    return bool(changes) and all(
        change['change'] == 'version_changed'
        and all(str(rows[change['device']].get('InfName', '')).casefold() == 'usb.inf'
                for rows in (old, new))
        and 'VID_0E41' in change['device'].upper()
        and '&MI_' not in change['device'].upper()
        and change['from'] != change['to']
        for change in changes
    )


def require_review(*, allow_bounded_wdm_preflight=False, verified_wdm_fingerprint=None):
    path=takes_dir()/'audio-review.json'
    if not path.exists():
        consent=takes_dir()/'experiment-consent.json'
        consent_state=None
        if consent.exists():
            try: entry=_read_record(consent)
            except AudioReviewError: entry=None; consent_state='record_unreadable'
            if entry is not None:
                state=review_state(entry,inventory())
                if entry.get('scope')=='user_authorized_experiment' and state['state']=='valid':
                    return entry
                consent_state=state['state'] if entry.get('scope')=='user_authorized_experiment' else 'wrong_scope'
        raise AudioReviewError('audio_review_required',
            'inspect driver/crash route and confirm Windows/Line 6 24-bit 48kHz first',
            experiment_consent=consent_state)
    entry=_read_record(path)
    current=inventory()
    detail=review_state(entry,current)
    if detail['state']!='valid':
        verified = bool(verified_wdm_fingerprint and verified_wdm_fingerprint == current['fingerprint'])
        if ((allow_bounded_wdm_preflight or verified) and current.get('drivers')
                and all(entry.get(flag) for flag in ('confirmed_48k', 'driver_path_reviewed', 'dump_reviewed'))
                and (not detail['driver_fingerprint_changed'] or _only_usb_composite_version_changed(
                    entry.get('drivers') or [], current['drivers'], detail.get('driver_changes', [])))):
            new_dumps = [d['name'] for d in current.get('dump_files', [])
                         if d.get('modified_at', 0) > entry['created']]
            if new_dumps:
                raise AudioReviewError('audio_review_new_crash_dump',
                    'A Windows crash dump appeared after the last audio review. Review it before audio.',
                    dump_files=new_dumps, **detail)
            return {'scope': 'bounded_wdm_preflight', 'fingerprint': current['fingerprint'],
                    'historical_review': detail, 'preflight_required': not verified,
                    'stream_verified': verified, 'driver_stability_proven': False}
        code,message=_MESSAGES[detail['state']]
        raise AudioReviewError(code,message,**detail)
    return entry


def confirm_route_check(report,confirmed_48k,apps_closed,notes):
    """Limited bootstrap diagnostic only; never implies crash review or safety."""
    if not confirmed_48k or not apps_closed or not report['drivers'] or not notes.strip():
        raise ValueError('current rate/apps confirmation and device inventory required')
    entry={'scope':'route_check_only','created':time.time(),'fingerprint':report['fingerprint'],
           'drivers':report['drivers'],'confirmed_48k':True,'apps_closed':True,'notes':notes,
           'driver_stability_proven':False,'crash_cause_resolved':False}
    _write_record(takes_dir()/'route-check-confirmation.json', entry)
    return entry


def require_route_confirmation():
    path=takes_dir()/'route-check-confirmation.json'
    if not path.exists(): raise RuntimeError('limited route confirmation required')
    entry=_read_record(path)
    expired=time.time()-entry['created']>900
    changed=entry['fingerprint']!=inventory()['fingerprint']
    if expired or changed:
        raise AudioReviewError('route_confirmation_'+('expired_and_driver_changed' if expired and changed
            else 'expired' if expired else 'driver_changed'),
            'limited route confirmation '+('expired and the driver changed' if expired and changed
                else 'expired (15 min limit)' if expired else 'is void: the driver inventory changed'),
            expired=expired,driver_changed=changed)
    return entry


def recovery_guide():
    return {'error_code':-9996,'manual_action_required':True,
            'steps':['Stop recording/listening and close POD Go Edit.',
                     'If Windows uses POD Go as its default output, call podgo_audio_default_output(action="move_off_podgo") to move only those roles to another output (readback-verified; restore puts them back).',
                     'In Windows POD Go input/output properties, select a supported format other than 48kHz and Apply, then restore 24-bit/48kHz and Apply.',
                     'Confirm the external chain settings and wiring are unchanged.',
                     'Refresh the audio inventory, confirm readiness, then run ONE bounded 2-second route_check with save_wip=false.'],
            'automatically_changes_windows_settings':False,
            'driver_reset_proven':False,'retry_automatically':False}


def confirm_experiment_consent(confirmed_ready,notes):
    """Record explicit user permission to experiment; never assert a crash review."""
    if not confirmed_ready or not notes.strip():
        raise ValueError('explicit user readiness and experiment authorization required')
    report=inventory()
    if not report['drivers']: raise ValueError('POD Go driver inventory is empty')
    entry={'scope':'user_authorized_experiment','created':time.time(),
           'fingerprint':report['fingerprint'],'drivers':report['drivers'],
           'confirmed_48k':True,'apps_closed':True,'notes':notes,
           'safe_driver_proven':False,'crash_cause_resolved':False,
           'driver_path_reviewed':False,'dump_reviewed':False}
    _write_record(takes_dir()/'experiment-consent.json', entry)
    return entry

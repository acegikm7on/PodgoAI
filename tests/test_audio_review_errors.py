"""Audio review failures name their cause. Offline; no PowerShell, USB or audio."""
import json
import subprocess

import pytest

from podgoai.record import audio_review as a

DRIVER = {'DeviceID': 'USB\\VID_0E41', 'DeviceName': 'POD Go', 'DriverVersion': '4.0.1', 'InfName': 'oem1.inf'}


def report(version='4.0.1', fingerprint='fp-a'):
    return {'fingerprint': fingerprint, 'drivers': [{**DRIVER, 'DriverVersion': version}]}


@pytest.fixture
def reviewed(tmp_path, monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES', str(tmp_path))
    current = report()
    monkeypatch.setattr(a, 'inventory', lambda: current)
    monkeypatch.setattr(a.time, 'time', lambda: 1000.0)
    a.review(current, confirmed_48k=True, driver_path_reviewed=True, dump_reviewed=True,
             notes='user confirmed 24-bit 48 kHz')
    return current


def raised(call):
    with pytest.raises(a.AudioReviewError) as caught:
        call()
    return caught.value


def test_expired_review_is_not_called_a_driver_change(reviewed, monkeypatch):
    monkeypatch.setattr(a.time, 'time', lambda: 1000.0 + 90000)
    error = raised(a.require_review)
    assert error.code == 'audio_review_expired' and 'driver_changed' not in str(error)
    assert error.detail['driver_fingerprint_changed'] is False and error.detail['age_hours'] == 25.0
    assert error.detail['previous_review']['confirmed_48k'] is True
    assert error.detail['previous_review']['notes'] == 'user confirmed 24-bit 48 kHz'


def test_changed_driver_lists_what_changed_and_is_not_called_expired(reviewed, monkeypatch):
    current = report('4.0.2', 'fp-b')
    monkeypatch.setattr(a, 'inventory', lambda: current)
    error = raised(a.require_review)
    assert error.code == 'audio_review_driver_changed' and 'expired' not in str(error)
    assert error.detail['driver_changes'] == [{'device': DRIVER['DeviceID'], 'name': 'POD Go',
        'change': 'version_changed', 'from': '4.0.1', 'to': '4.0.2'}]
    monkeypatch.setattr(a.time, 'time', lambda: 1000.0 + 90000)
    assert raised(a.require_review).code == 'audio_review_expired_and_driver_changed'


def test_old_wdm_review_requires_live_preflight_and_reuses_matching_evidence(reviewed, monkeypatch):
    monkeypatch.setattr(a.time, 'time', lambda: 1000.0 + 90000)
    pending = a.require_review(allow_bounded_wdm_preflight=True)
    assert pending['preflight_required'] and not pending['stream_verified']
    assert pending['historical_review']['state'] == 'expired'
    verified = a.require_review(verified_wdm_fingerprint='fp-a')
    assert verified['stream_verified'] and not verified['preflight_required']
    assert raised(lambda: a.require_review(verified_wdm_fingerprint='old')).code == 'audio_review_expired'


def test_wdm_composite_only_change_can_preflight_but_vendor_change_or_new_dump_cannot(reviewed, monkeypatch):
    composite = {'DeviceID': 'USB\\VID_0E41&PID_4247\\instance',
                 'DeviceName': 'USB Composite Device', 'InfName': 'usb.inf', 'DriverVersion': '10.1'}
    a.review({**reviewed, 'drivers': [DRIVER, composite]}, confirmed_48k=True,
             driver_path_reviewed=True, dump_reviewed=True, notes='reviewed')
    current = {'fingerprint': 'fp-b', 'drivers': [DRIVER, {**composite, 'DriverVersion': '10.2'}]}
    monkeypatch.setattr(a, 'inventory', lambda: current)
    assert a.require_review(allow_bounded_wdm_preflight=True)['fingerprint'] == 'fp-b'
    current['dump_files'] = [{'name': 'new.dmp', 'modified_at': 1001.0}]
    assert raised(lambda: a.require_review(allow_bounded_wdm_preflight=True)).code == 'audio_review_new_crash_dump'
    current['drivers'][0] = {**DRIVER, 'DriverVersion': '4.0.2'}
    assert raised(lambda: a.require_review(allow_bounded_wdm_preflight=True)).code == 'audio_review_driver_changed'



def test_inventory_failure_is_reported_as_a_failed_query_after_one_retry(tmp_path, monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES', str(tmp_path))
    calls = []

    def broken():
        calls.append(1)
        raise subprocess.TimeoutExpired('powershell.exe', 30)
    monkeypatch.setattr(a, '_inventory_once', broken)
    monkeypatch.setattr(a.time, 'sleep', lambda s: None)
    error = raised(a.inventory)
    assert len(calls) == a.INVENTORY_ATTEMPTS and error.code == 'audio_review_inventory_failed'
    assert error.detail['retry_safe'] is True and error.detail['stream_opened'] is False
    assert [f['type'] for f in error.detail['failures']] == ['TimeoutExpired'] * 2






def test_unreadable_record_is_named_and_a_failed_write_is_not_a_review(tmp_path, monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES', str(tmp_path))
    monkeypatch.setattr(a, 'inventory', lambda: report())
    (tmp_path / 'audio-review.json').write_text('{"created": ', encoding='utf-8')
    assert raised(a.require_review).code == 'audio_review_record_unreadable'
    assert a.review_status()['state'] == 'record_unreadable'

    folder = tmp_path / 'locked'
    folder.mkdir()
    monkeypatch.setenv('PODGOAI_TAKES', str(folder))
    real = a.os.replace

    def refuse(src, dst):
        raise PermissionError('record is locked by another process')
    monkeypatch.setattr(a.os, 'replace', refuse)
    error = raised(lambda: a.review(report(), confirmed_48k=True, driver_path_reviewed=True,
                                    dump_reviewed=True, notes='user review'))
    assert error.code == 'audio_review_record_write_failed' and error.detail['record_saved'] is False
    assert not (folder / 'audio-review.json').exists() and not list(folder.glob('*.tmp'))
    monkeypatch.setattr(a.os, 'replace', real)
    a.review(report(), confirmed_48k=True, driver_path_reviewed=True, dump_reviewed=True, notes='user review')
    assert json.loads((folder / 'audio-review.json').read_text(encoding='utf-8'))['fingerprint'] == 'fp-a'




def test_blocked_job_response_carries_the_structured_reason(tmp_path):
    import threading
    from test_experiments import definition
    from podgoai.record.experiment_service import ExperimentService

    def guard():
        raise a.AudioReviewError('audio_review_expired', 'old', age_hours=25.0)
    service = ExperimentService(lambda: None, threading.Lock(), threading.Lock(),
        lambda v: True, lambda: None, guard, notifier=lambda e: None, path=tmp_path / 'jobs.sqlite')
    blocked = service.start(definition())
    assert blocked['state'] == 'blocked_audio_review' and blocked['error_code'] == 'audio_review_expired'
    assert blocked['audio_review']['age_hours'] == 25.0
    assert service.status(blocked['job_id'])['launch_block'] == blocked


def test_worker_uses_extended_review_only_for_bound_wdm_preflight(tmp_path):
    import threading
    from podgoai.record.experiment_service import ExperimentService

    service = ExperimentService(lambda: None, threading.Lock(), threading.Lock(),
        lambda v: True, lambda: None, lambda: 'strict', path=tmp_path / 'jobs.sqlite',
        wdm_audio_guard=lambda **kwargs: kwargs)
    endpoint = {'host': 'Windows WDM-KS'}
    definition = {'kind': 'tone_job', 'audio_route': 'wdm-ks',
                  'device': {'input': endpoint, 'output': endpoint}}
    preflight = {'kind': 'preflight', 'state': 'pending'}
    job = {'definition': definition, 'tasks': [preflight]}
    assert service._review_for_capture(job) == {'allow_bounded_wdm_preflight': True}
    preflight.update(state='completed', result={'driver_fingerprint': 'fp-a'})
    assert service._review_for_capture(job) == {'verified_wdm_fingerprint': 'fp-a'}
    assert service._review_for_capture({**job, 'tasks': []}) == 'strict'
    definition['audio_route'] = 'asio'
    assert service._review_for_capture(job) == 'strict'


def test_output_resume_before_first_task_passes_through_launch_without_abort(tmp_path, monkeypatch):
    import threading
    from podgoai.record.experiment_service import ExperimentService

    service = ExperimentService(lambda: None, threading.Lock(), threading.Lock(),
        lambda v: True, lambda: None, lambda: {}, path=tmp_path / 'jobs.sqlite')
    job = {'state': 'prepared', 'tasks': [{'state': 'pending'}],
           'launch_block': {'state': 'blocked_audio_review'}}
    monkeypatch.setattr(service, 'status', lambda job_id: job)
    monkeypatch.setattr(service, 'launch', lambda job_id: {'job_id': job_id, 'state': 'running'})
    assert service.output_control('same-job', 'resume') == {'job_id': 'same-job', 'state': 'running'}
    store = service.store()
    try:
        assert store.receipt('output:same-job:abort') is None
    finally:
        store.close()

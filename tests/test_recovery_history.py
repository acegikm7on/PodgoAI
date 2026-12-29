"""Offline recovery and launch evidence, without a worker or stream."""
import json
import threading

import pytest

from podgoai.record.experiment_service import ExperimentService
from podgoai.record.jobs import JobStore, audio_failure


@pytest.fixture
def queue(tmp_path):
    path = tmp_path / 'jobs.sqlite'
    service = ExperimentService(None, threading.Lock(), threading.Lock(), lambda _: False,
                                None, lambda: {}, path=path)
    store = JobStore(path)
    store.create('job', {}, [dict(id='return', kind='output_restore', phase='recovering')])
    try:
        yield store, service
    finally:
        store.close()


def test_repeated_failure_archived_only_on_replacement_or_verified_finish(queue):
    store, service = queue
    for _ in range(2):
        with store.db:
            store.db.execute("UPDATE tasks SET state='running'")
        store.uncertain('job', 'return', RuntimeError('lost readback'))
    with pytest.raises(ValueError, match='verified'):
        store.reconcile('job', 'return', confirmed_done=True, result={'readback_verified':False})
    assert service.status('job')['tasks'][0]['error'] == 'lost readback'
    with store.db:
        store.db.execute("UPDATE tasks SET state='running'")
    with pytest.raises(ValueError, match='verified'):
        store.finish('job', 'return', {})
    store.finish('job', 'return', {'readback_verified':True})
    status = service.status('job')
    assert status['tasks'][0]['error'] is None
    assert [e['error'] for e in status['attempt_history']] == ['lost readback'] * 2
    assert store.db.execute('SELECT error FROM tasks').fetchone()[0] is None


@pytest.mark.parametrize('verified', [True, False, None])
def test_legacy_projection_does_not_rewrite_evidence(queue, verified):
    store, service = queue
    with store.db:
        store.db.execute("UPDATE tasks SET state='completed',error='old',result=?",
                         (json.dumps({'readback_verified':verified}),))
    for _ in range(2):
        status = service.status('job')
        assert status['tasks'][0]['error'] == (None if verified else 'old')
        assert bool(status['attempt_history']) is bool(verified)
    assert store.attempt_history('job') == []
    assert store.db.execute('SELECT error FROM tasks').fetchone()[0] == 'old'


@pytest.mark.parametrize('message,category', [
    ('audio_session_conflict: player', 'app_busy'),
    ('audio_session_inspection_failed', 'session_inspection_failed'),
    ('Failed to load ASIO driver -9999', 'asio_driver_load'),
    ('device topology changed', 'topology'),
    ('Error opening Stream [PaErrorCode -9999]', 'stream_open'),
    ('silent output capture', 'signal'),
    ('actual stream rate differs', 'stream_validation'),
    ('bulk read failure', None),
])
def test_audio_evidence(queue, message, category):
    store, service = queue
    store.uncertain('job', 'return', RuntimeError(message))
    status = service.status('job')
    assert status['tasks'][0].get('audio_failure') == category
    if category:
        assert status['audio_failures'][0]['block_basis'] == message
    store.reconcile('job', 'return', confirmed_done=False)
    assert service.status('job')['attempt_history'][0].get('audio_failure') == category
    assert audio_failure(message) == category


def test_partial_recovery_cannot_authorize_audio_retry(queue, monkeypatch):
    _, service = queue
    monkeypatch.setattr(service, 'status', lambda _: {
        'definition':{'kind':'measure_output'}, 'state':'recovery_required',
        'summary':{'recovery':{'output_restore':{'readback_verified':True}}}})
    assert service.retry_output_measurement('job')['state'] == 'recovery_required'
    assert service.worker is None


def test_review_block_and_clear_keep_basis_without_running_worker(queue):
    _, service = queue

    def refuse():
        raise RuntimeError('audio_session_conflict: player')

    service.audio_guard = refuse
    assert service.launch('job')['block_basis'] == 'app_busy'
    service.audio_guard = lambda: {'scope':'bounded_wdm_preflight', 'preflight_required':True,
                                   'stream_verified':False}
    assert not service.launch('job')['ok']  # worker gate refuses
    status = service.status('job')
    assert 'launch_block' not in status
    assert status['launch_clear']['previous_block']['block_basis'] == 'app_busy'
    assert status['launch_clear']['clear_basis'] == 'bounded_wdm_preflight'
    assert status['launch_clear']['stream_verified'] is False
    assert sorted(r['state'] for r in status['receipts'] if ':history:' in r['id']) == ['blocked', 'cleared']
    assert service.worker is None


def test_recovery_only_does_not_clear_audio_block(queue):
    store, service = queue
    store.create('live', {'kind':'live_tune'}, [dict(id='t', kind='live', phase='live')])
    store.uncertain('live', 't', RuntimeError('interrupted'))
    store.write_receipt('audio-review-block:live', 'live', 'blocked', {'error':'old'})
    service.launch('live')
    assert service.status('live')['launch_block'] == {'error':'old'}

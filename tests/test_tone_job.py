"""Generic tone job lifecycle on the fake pedal; no USB, audio stream or hardware."""
import copy

import pytest

from podgoai.preset import editor
from podgoai.record import output_job as out, tone_job as tj
from test_output_measurement import setup  # noqa: F401  (fixture)

COMBOS = [
    # Bypassed in the fixture: its knob is not part of the audible chain, so B reuses A.
    {'slot': 2, 'model': 'HD2_DM4TubeDrive', 'param': 'Drive', 'value': .6, 'audible': False},
    {'slot': 5, 'model': 'HD2_AmpGCougar800', 'param': 'ChVol', 'value': .6, 'audible': True},
]


def install_param_setter(pedal):
    from podgoai.tone.common import _chain_param_names
    def setter(slot, name, value):
        pedal.calls.append(('param', slot, name, value))
        e = editor.PresetEditor(copy.deepcopy(pedal.raw))
        e.set_param(slot, _chain_param_names(e, slot).index(name), value)
        pedal.raw = e.preset
        return {'ok': True}
    pedal.set_param = setter
    pedal.backup_preset = lambda *a: {'ok': True}


def definition(combo, *, target='01A', takes=('one', 'two'), save=False, purpose='setting_change', **extra):
    scope = {'wip_use': True}
    if save:
        scope.update(save_scope='target', save_original=True)
    job = {'purpose': purpose, 'target': {'preset': target},
           'allowed_changes': [{'slot': combo['slot'], 'expected_model': combo['model'], 'param': combo['param']}],
           'inputs': [{'take_id': t} for t in takes], 'scope': scope}
    return {'kind': 'tone_job', 'job': job, 'external_token': 'fixed-tonex', 'preflight': False,
            'changes': [{'slot': combo['slot'], 'param': combo['param'], 'value': combo['value']}], **extra}


from podgoai.record import device_binding, reamp  # noqa: E402

REAL_ASIO_ROUTE = device_binding.asio_route
REAL_REAMP = reamp.reamp_di
ROUTE = {'host': 'ASIO', 'device': 7, 'name': 'POD Go ASIO', 'channels': 4, 'rate': 48000,
         'evidence': {'enumerated': True, 'channels_ok': True, 'rate_ok': None, 'signal_received': None}}


@pytest.fixture(autouse=True)
def asio(monkeypatch):
    monkeypatch.setattr(device_binding, 'asio_route', lambda sd=None: copy.deepcopy(ROUTE))


def create(setup, d, job_id='tonejob00001'):
    install_param_setter(setup.pedal)
    if not hasattr(setup, 'routes'):
        setup.routes = []
        def routed(di, rate, i, o, timings, route=None, **kw):
            setup.routes.append(route)
            return setup.render(di, rate, i, o, timings)
        reamp.reamp_di = routed  # the setup fixture's monkeypatch restores the original
    d = tj.validate(d)
    setup.store.create(job_id, d, tj.plan(d))
    return job_id, tj.ToneAdapter(setup.pedal, setup.store, job_id, d)


@pytest.fixture(autouse=True)
def verified_alignment(monkeypatch):
    from podgoai.record import output_levels
    monkeypatch.setattr(output_levels, 'align', lambda di, output, rate: {
        'verified': True, 'lag_samples': 0, 'lag_ms': 0., 'method': 'test',
        'analysis_signature': output_levels.signature()})


def evidence(setup, job_id):
    from podgoai.record.status_summary import job_evidence
    return job_evidence(setup.store.snapshot(job_id), setup.store)


@pytest.mark.parametrize('combo', COMBOS)
def test_listen_only_job_records_a_b_and_returns_without_saving(setup, combo):
    original = out.native_id(setup.pedal.raw)
    job, a = create(setup, definition(combo))
    result = tj.run(setup.store, job, a)
    assert result['state'] == 'awaiting_listen', [(t['id'], t['error']) for t in result['tasks'] if t['error']]
    facts = evidence(setup, job)
    assert facts['edit_verified'] and facts['ab_ready'] and facts['listening_choice'] is None
    assert [c['side'] for c in facts['captures']] == ['a', 'a', 'b', 'b']
    assert all(c['new_capture'] for c in facts['captures'] if c['side'] == 'a')
    assert all(c['new_capture'] is combo['audible'] for c in facts['captures'] if c['side'] == 'b')
    assert facts['blocked_at']['kind'] == 'listen'
    tj.record_choice(setup.store, setup.store.snapshot(job), 'hold_both')
    result = tj.run(setup.store, job, a)
    facts = evidence(setup, job)
    assert result['state'] == 'completed'
    assert facts['listening_choice'] == 'hold_both' and not facts['storage_verified']
    assert facts['original_restored'] and facts['wip_restored']
    assert setup.pedal.slot == 0 and out.native_id(setup.pedal.raw) == original
    assert not any(c[0] == 'save' and c[1] == 0 for c in setup.pedal.calls)


@pytest.mark.parametrize('combo', COMBOS)
def test_adopted_b_is_saved_verified_away_back_then_wip_reset(setup, combo):
    job, a = create(setup, definition(combo, save=True))
    assert tj.run(setup.store, job, a)['state'] == 'awaiting_listen'
    tj.record_choice(setup.store, setup.store.snapshot(job), 'b')
    result = tj.run(setup.store, job, a)
    assert result['state'] == 'completed', [(t['id'], t['error']) for t in result['tasks'] if t['error']]
    facts = evidence(setup, job)
    assert facts['listening_choice'] == 'adopt_b'
    assert facts['storage_verified'] and facts['original_restored'] and facts['wip_restored']
    stored = editor.PresetEditor(copy.deepcopy(setup.pedal.saved[0][1]))
    from podgoai.tone.common import describe_preset
    block = describe_preset(stored.preset, 1, 0, 'Original')['chain'][combo['slot']]
    assert abs(block['params'][combo['param']] - combo['value']) < 1e-4
    assert setup.pedal.saved[4][0] == 'New Preset'
    recalls = [c for c in setup.pedal.calls if c[0] == 'recall']
    save_at = max(i for i, c in enumerate(setup.pedal.calls) if c[0] == 'save' and c[1] == 0)
    assert any(c == ('recall', 4) for c in setup.pedal.calls[save_at:]), recalls


def test_rhythm_02a_with_second_01a_di(setup):
    setup.pedal.saved[4] = ('Rhythm', copy.deepcopy(setup.pedal.raw))
    blank = copy.deepcopy(setup.pedal.saved[0][1])
    from podgoai.preset.preset import load_pgp
    from pathlib import Path
    from podgoai.preset.local_data import default_preset_path
    blank, _ = editor.PresetEditor.from_pgp(load_pgp(default_preset_path()))
    setup.pedal.saved[5] = ('New Preset', blank.preset)
    setup.pedal.list_presets = lambda *a: {'ok': True, 'presets': [
        {'slot': k, 'name': v[0]} for k, v in setup.pedal.saved.items()]}
    setup.pedal.recall(1, 4)
    job, a = create(setup, definition(COMBOS[0], target='02A', takes=('two',)))
    result = tj.run(setup.store, job, a)
    assert result['state'] == 'awaiting_listen', [(t['id'], t['error']) for t in result['tasks'] if t['error']]
    assert a.receipt('work')['slot'] == 5 and a.receipt('origin')['slot'] == 4
    tj.record_choice(setup.store, setup.store.snapshot(job), 'keep_a')
    assert tj.run(setup.store, job, a)['state'] == 'completed'
    assert setup.pedal.slot == 4 and setup.pedal.saved[4][0] == 'Rhythm'


def test_identical_chain_reuses_capture_and_refresh_a_records_only_a(setup):
    combo = COMBOS[1]
    job, a = create(setup, definition(combo))
    tj.run(setup.store, job, a)
    tj.record_choice(setup.store, setup.store.snapshot(job), 'keep_a')
    tj.run(setup.store, job, a)
    renders = len(setup.renders)
    job2, b = create(setup, definition(combo, refresh=['a'], refresh_reason='A sounded wrong'), 'tonejob00002')
    tj.run(setup.store, job2, b)
    facts = evidence(setup, job2)
    sides = {(c['side'], c['new_capture']) for c in facts['captures']}
    assert sides == {('a', True), ('b', False)}
    assert len(setup.renders) == renders + 2


def test_target_changed_mid_job_stops_before_writing_target(setup):
    combo = COMBOS[0]
    job, a = create(setup, definition(combo, save=True))
    tj.run(setup.store, job, a)
    changed = editor.PresetEditor(copy.deepcopy(setup.pedal.saved[0][1]))
    changed.set_param(5, 0, .33)
    setup.pedal.saved[0] = ('Original', changed.preset)
    tj.record_choice(setup.store, setup.store.snapshot(job), 'adopt_b')
    result = tj.run(setup.store, job, a)
    task = next(t for t in result['tasks'] if t['kind'] == 'finalize_apply')
    assert task['state'] == 'uncertain' and 'target_changed' in task['error']
    assert not any(c[0] == 'save' and c[1] == 0 for c in setup.pedal.calls)
    facts = evidence(setup, job)
    assert facts['blocked_at']['kind'] == 'finalize_apply' and not facts['storage_verified']


def test_uncertain_target_save_keeps_wip_and_resumes_by_storage_readback(setup):
    combo = COMBOS[1]
    job, a = create(setup, definition(combo, save=True))
    tj.run(setup.store, job, a)
    tj.record_choice(setup.store, setup.store.snapshot(job), 'adopt_b')
    original_save = setup.pedal.save_preset
    def lost(*args):
        original_save(*args)
        raise RuntimeError('save ACK lost')
    setup.pedal.save_preset = lost
    result = tj.run(setup.store, job, a)
    assert result['state'] == 'recovery_required'
    assert not a.receipt('work').get('released')
    assert a.receipt('recovery')['cleanup']['error'].startswith('held')
    setup.pedal.save_preset = original_save
    saves = len([c for c in setup.pedal.calls if c[0] == 'save' and c[1] == 0])
    result = tj.run(setup.store, job, a)
    assert result['state'] == 'completed', [(t['id'], t['error']) for t in result['tasks'] if t['error']]
    assert len([c for c in setup.pedal.calls if c[0] == 'save' and c[1] == 0]) == saves
    assert evidence(setup, job)['storage_verified'] and a.receipt('work')['released']


class Crash(BaseException):
    """Process death after the render reached disk, before the task result was stored."""


def test_response_lost_right_after_capture_resumes_from_cache_without_audio(setup, monkeypatch):
    combo = COMBOS[1]
    job, a = create(setup, definition(combo))
    finish = setup.store.finish
    def crash_once(job_id, task_id, *args, **kwargs):
        if task_id == 'capture-a-0' and not getattr(crash_once, 'done', False):
            crash_once.done = True
            raise Crash()
        return finish(job_id, task_id, *args, **kwargs)
    monkeypatch.setattr(setup.store, 'finish', crash_once)
    with pytest.raises(Crash):
        tj.run(setup.store, job, a)
    renders = len(setup.renders)
    setup.store.recover()  # server restart marks the running capture uncertain
    task = next(t for t in setup.store.snapshot(job)['tasks'] if t['id'] == 'capture-a-0')
    assert task['state'] == 'uncertain' and a.cached_capture(task)
    result = tj.run(setup.store, job, a)
    assert result['state'] == 'awaiting_listen', [(t['id'], t['error']) for t in result['tasks'] if t['error']]
    capture = next(t for t in result['tasks'] if t['id'] == 'capture-a-0')
    assert capture['result']['reused'] and not capture['result']['new_capture']
    assert len(setup.renders) == renders + 3  # a-1, b-0, b-1 only


def test_uncertain_capture_without_cache_never_reopens_audio(setup, monkeypatch):
    combo = COMBOS[1]
    job, a = create(setup, definition(combo))
    finish = setup.store.finish
    def crash(job_id, task_id, *args, **kwargs):
        if task_id == 'capture-a-0':
            raise Crash()
        return finish(job_id, task_id, *args, **kwargs)
    monkeypatch.setattr(setup.store, 'finish', crash)
    with pytest.raises(Crash):
        tj.run(setup.store, job, a)
    monkeypatch.setattr(setup.store, 'finish', finish)
    setup.store.recover()
    monkeypatch.setattr(tj.ToneAdapter, 'cached_capture', lambda self, task: False)
    renders = len(setup.renders)
    result = tj.run(setup.store, job, a)
    assert len(setup.renders) == renders
    assert a.receipt('failure')['error'] == 'capture_uncertain_audio_retry_requires_approval'
    assert result['state'] == 'blocked_device'
    assert evidence(setup, job)['original_restored']


def user_edit(setup, value):
    e = editor.PresetEditor(copy.deepcopy(setup.pedal.raw))
    e.set_param(5, 0, value)
    setup.pedal.raw = e.preset
    return out.native_id(setup.pedal.raw)


def DIRTY():
    return {'dirty': True, 'untracked_dirty': False, 'preset': (1, 0)}


def answer(setup, job, **kw):
    return tj.answer_permission(setup.store, setup.store.snapshot(job), tj.RELEASE_UNSAVED, **kw)


def test_unsaved_edits_wait_for_permission_then_resume_returns_the_edited_buffer(setup):
    from podgoai.tone.stash import protected
    edited = user_edit(setup, .41)
    job, a = create(setup, definition(COMBOS[1]))
    a.session_state = DIRTY
    with protected('experiment job '+job):
        result = tj.run(setup.store, job, a)
    assert result['state'] == 'awaiting_permission'
    assert setup.pedal.calls == []  # nothing written, recalled or saved
    request = evidence(setup, job)['permissions'][0]
    assert request['state'] == 'requested' and request['stage'] == 'prepare'
    assert request['target'] == {'setlist': 1, 'slot': '01A'} and request['current_fingerprint'] == edited
    assert evidence(setup, job)['blocked_at']['kind'] == 'prepare'
    # Consent for another preset or another buffer state never releases this one.
    assert answer(setup, job, target='02B', fingerprint=edited, approved=True)['error'] == 'permission_target_mismatch'
    assert answer(setup, job, target='01A', fingerprint='other', approved=True)['error'] == 'permission_fingerprint_mismatch'
    assert setup.store.snapshot(job)['state'] == 'awaiting_permission'
    assert answer(setup, job, target='01A', fingerprint=edited, approved=True)['ok']
    with protected('experiment job '+job):
        result = tj.run(setup.store, job, a)
        assert result['state'] == 'awaiting_listen', [(t['id'], t['error']) for t in result['tasks'] if t['error']]
        tj.record_choice(setup.store, setup.store.snapshot(job), 'keep_a')
        assert tj.run(setup.store, job, a)['state'] == 'completed'
    assert setup.pedal.slot == 0 and out.native_id(setup.pedal.raw) == edited
    assert not any(c[0] == 'save' and c[1] == 0 for c in setup.pedal.calls)


def test_buffer_changed_after_grant_asks_again(setup):
    first = user_edit(setup, .41)
    job, a = create(setup, definition(COMBOS[1]))
    a.session_state = DIRTY
    tj.run(setup.store, job, a)
    assert answer(setup, job, target={'setlist': 1, 'slot': 0}, fingerprint=first, approved=True)['ok']
    second = user_edit(setup, .55)
    result = tj.run(setup.store, job, a)
    assert result['state'] == 'awaiting_permission' and setup.pedal.calls == []
    request = evidence(setup, job)['permissions'][0]
    assert request['current_fingerprint'] == second
    assert request['previous'] == {'state': 'granted', 'fingerprint': first, 'target': {'setlist': 1, 'slot': '01A'}}


def test_denied_permission_cancels_before_any_write(setup):
    edited = user_edit(setup, .41)
    job, a = create(setup, definition(COMBOS[1]))
    a.session_state = DIRTY
    tj.run(setup.store, job, a)
    assert answer(setup, job, target='01A', fingerprint=edited, approved=False)['state'] == 'cancelled'
    assert setup.store.claim(job) is None
    assert setup.pedal.calls == [] and out.native_id(setup.pedal.raw) == edited
    assert evidence(setup, job)['permissions'][0]['state'] == 'denied'


def test_external_denial_is_recorded_without_changing_state(setup):
    job, a = create(setup, definition(COMBOS[1]))
    a.session_state = DIRTY
    tj.run(setup.store, job, a)
    reply = tj.external_denial(setup.store, setup.store.snapshot(job), 'prepare', 'client', 'tool approval auto-rejected')
    assert reply['state'] == 'awaiting_permission' and reply['recorded']['source'] == 'client'
    assert evidence(setup, job)['external_denials'] == [
        {'stage': 'prepare', 'source': 'client', 'reason': 'tool approval auto-rejected'}]
    assert any(e['kind'] == 'external_denial:0' for e in setup.store.events())


def test_job_worker_can_neither_clear_nor_replay_session_history():
    from podgoai.tone.common import ControlError
    from podgoai.tone.stash import SessionStash, protected, restore_session
    stash = SessionStash()
    stash.remember('param:5:Drive', {'kind': 'param', 'slot': 5, 'name': 'Drive', 'value': .3})
    with protected('experiment job x'):
        with pytest.raises(ControlError):
            stash.clear()
        with pytest.raises(ControlError):
            restore_session(stash, None)
    assert stash.dirty and stash.entries()
    stash.clear()
    assert not stash.dirty


def test_pedal_restart_after_adjust_invalidates_from_configure_and_reuses_captures(setup, monkeypatch):
    job, a = create(setup, definition(COMBOS[1]))
    finish = setup.store.finish
    def crash_once(job_id, task_id, *args, **kwargs):
        if task_id == 'capture-b-0' and not getattr(crash_once, 'done', False):
            crash_once.done = True
            raise Crash()
        return finish(job_id, task_id, *args, **kwargs)
    monkeypatch.setattr(setup.store, 'finish', crash_once)
    with pytest.raises(Crash):
        tj.run(setup.store, job, a)
    renders = len(setup.renders)
    setup.store.recover()
    setup.pedal.recall(1, a.receipt('work')['slot'])  # restart: buffer falls back to the stored WIP copy
    result = tj.run(setup.store, job, a)
    assert result['state'] == 'awaiting_listen', [(t['id'], t['error']) for t in result['tasks'] if t['error']]
    assert any(e['kind'] == 'invalidated:0' and '"from": "configure"' in e['payload'] for e in setup.store.events())
    facts = evidence(setup, job)
    assert facts['edit_verified']
    assert [c['new_capture'] for c in facts['captures']] == [False, False, False, True]
    assert len(setup.renders) == renders + 1  # only capture-b-1 had no stored render


def test_unknown_buffer_on_resume_stops_without_writing(setup, monkeypatch):
    job, a = create(setup, definition(COMBOS[1]))
    finish = setup.store.finish
    def crash(job_id, task_id, *args, **kwargs):
        if task_id == 'capture-b-0':
            raise Crash()
        return finish(job_id, task_id, *args, **kwargs)
    monkeypatch.setattr(setup.store, 'finish', crash)
    with pytest.raises(Crash):
        tj.run(setup.store, job, a)
    monkeypatch.setattr(setup.store, 'finish', finish)
    setup.store.recover()
    user_edit(setup, .12)
    result = tj.run(setup.store, job, a)
    assert 'resume_fingerprint_unknown' in a.receipt('failure')['error']
    assert result['state'] != 'awaiting_listen'


def test_asio_route_is_bound_before_writes_and_used_for_every_capture(setup):
    job, a = create(setup, definition(COMBOS[1]))
    assert tj.run(setup.store, job, a)['state'] == 'awaiting_listen'
    assert len(setup.routes) == 4 and all(r['host'] == 'ASIO' and r['device'] == 7 for r in setup.routes)
    route = evidence(setup, job)['audio_route']
    assert route['host'] == 'ASIO' and route['error_code'] is None
    assert route['evidence'] == {'enumerated': True, 'channels_ok': True, 'rate_ok': True, 'signal_received': True}
    captures = [t['result']['cache'] for t in setup.store.snapshot(job)['tasks'] if t['kind'].startswith('capture')]
    assert all(f'{job}' in c and 'captures' in c for c in captures)


class FakeSD:
    def __init__(self, hosts, devices):
        self.hosts, self.devices = hosts, devices
    def query_hostapis(self):
        return self.hosts
    def query_devices(self, index=None):
        return self.devices if index is None else self.devices[index]


WDM_ONLY = FakeSD([{'name': 'Windows WDM-KS'}], [
    {'name': 'POD Go Audio', 'hostapi': 0, 'max_input_channels': 4, 'max_output_channels': 4}])


def test_missing_asio_endpoint_blocks_before_any_write_without_wdm_fallback(setup, monkeypatch):
    monkeypatch.setattr(device_binding, 'asio_route', lambda sd=None: REAL_ASIO_ROUTE(WDM_ONLY))
    job, a = create(setup, definition(COMBOS[1]))
    result = tj.run(setup.store, job, a)
    assert result['state'] == 'blocked_device'
    assert setup.pedal.calls == [] and setup.renders == []
    facts = evidence(setup, job)
    assert facts['audio_route']['error_code'] == 'route_unverified'
    assert facts['audio_route']['evidence']['enumerated'] is False
    assert 'route_unverified' in facts['blocked_at']['error']


def test_prior_asio_driver_failure_blocks_next_job_before_device_writes(setup, monkeypatch):
    from podgoai.record import asio_driver_guard

    monkeypatch.setattr(asio_driver_guard, "_failure", None)
    asio_driver_guard.latch_asio_driver_load_error(
        ROUTE, RuntimeError("Failed to load ASIO driver (-9999)"),
        phase="capture_b",
    )
    job, adapter = create(setup, definition(COMBOS[1]))

    result = tj.run(setup.store, job, adapter)

    assert result["state"] == "blocked_device"
    assert setup.pedal.calls == []
    assert setup.renders == []


def test_reamp_refuses_a_changed_route_endpoint(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'sounddevice', WDM_ONLY)
    import numpy as np
    with pytest.raises(RuntimeError, match='route_unverified'):
        REAL_REAMP(np.zeros(10, dtype='float32'), 48000, 0, 0, {}, route={**ROUTE, 'device': 0})


def test_capture_key_ignores_job_and_preset_names_but_tracks_route(setup):
    job, a = create(setup, definition(COMBOS[1]))
    tj.run(setup.store, job, a)
    _, _, identity = a.input('one')
    key = a.capture_key(identity)
    other = tj.ToneAdapter(setup.pedal, setup.store, 'differentjob', a.d)
    for name in ('audio-route', 'render-state'):
        other.persist(name, a.receipt(name))
    assert other.capture_key(identity) == key
    other.persist('audio-route', {**ROUTE, 'name': 'Another ASIO'})
    assert other.capture_key(identity) != key


def test_reuse_from_job_records_the_source_job(setup):
    combo = COMBOS[1]
    job, a = create(setup, definition(combo))
    tj.run(setup.store, job, a)
    tj.record_choice(setup.store, setup.store.snapshot(job), 'keep_a')
    assert tj.run(setup.store, job, a)['state'] == 'completed'
    renders = len(setup.renders)
    job2, b = create(setup, definition(combo, reuse_from_job=job), 'tonejob00002')
    result = tj.run(setup.store, job2, b)
    assert result['state'] == 'awaiting_listen', [(t['id'], t['error']) for t in result['tasks'] if t['error']]
    assert len(setup.renders) == renders
    assert {c['reused_from_job'] for c in evidence(setup, job2)['captures']} == {job}


def test_tone_ab_window_pairs_same_di_for_setting_change(setup):
    from podgoai.record import output_listen as ol
    job, a = create(setup, definition(COMBOS[1]))
    tj.run(setup.store, job, a)
    record = ol.prepare_tone(setup.store, job, seconds=1.0)
    assert record['same_di'] is True and record['interpretation'] is None
    assert [i['take_id'] for i in record['inputs']] == ['one', 'two']
    assert all(i['normalized_playback']['available'] for i in record['inputs'])
    assert record['new_recordings'] == 0


def test_tone_ab_window_labels_guitar_operation_as_different_di(setup):
    from podgoai.record import output_listen as ol
    d = definition(COMBOS[0], purpose='guitar_operation')
    d['changes'] = []
    d['job']['inputs'] = [{'take_id': 'one', 'side': 'a'}, {'take_id': 'two', 'side': 'b'}]
    job, a = create(setup, d)
    tj.run(setup.store, job, a)
    record = ol.prepare_tone(setup.store, job, seconds=1.0)
    assert record['same_di'] is False and record['interpretation'] == ol.DIFFERENT_DI_NOTE
    assert record['inputs'][0]['take_id'] == 'one' and record['inputs'][0]['take_id_b'] == 'two'


def test_tone_ab_window_refuses_different_di_for_setting_change(setup):
    from podgoai.record import output_listen as ol
    job, a = create(setup, definition(COMBOS[1]))
    tj.run(setup.store, job, a)
    tasks = setup.store.snapshot(job)['tasks']
    b0 = next(t for t in tasks if t['id'] == 'capture-b-0')
    b1 = next(t for t in tasks if t['id'] == 'capture-b-1')
    import json as _json
    with setup.store.db:
        setup.store.db.execute('UPDATE tasks SET result=? WHERE job_id=? AND id=?', (_json.dumps(b1['result']), job, b0['id']))
    with pytest.raises(ol.ListenError, match='one DI on both sides'):
        ol.prepare_tone(setup.store, job, seconds=1.0)


def test_parameter_outside_allowed_changes_is_refused(setup):
    d = definition(COMBOS[0])
    d['changes'] = [{'slot': 5, 'param': 'ChVol', 'value': .5}]
    with pytest.raises(ValueError, match='not allowed'):
        tj.validate(d)


def test_guitar_operation_labels_result_as_not_a_setting_effect(setup):
    d = definition(COMBOS[0], purpose='guitar_operation')
    d['changes'] = []
    d['job']['inputs'] = [{'take_id': 'one', 'side': 'a'}, {'take_id': 'two', 'side': 'b'}]
    job, a = create(setup, d)
    result = tj.run(setup.store, job, a)
    listen = next(t for t in result['tasks'] if t['kind'] == 'listen')
    assert listen['result']['interpretation'] == 'different DI, not interpretable as a setting effect'

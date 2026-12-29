"""Slot/model-independent job definition; offline, no device access."""
import pytest

from podgoai.record.comparison_spec import attach_job, job_of, legacy_job, normalize_job_definition
from podgoai.record.experiments import resolve_slot

COMBOS = [
    # Rhythm preset 02A replaying the second 01A DI; Tube Drive on block 3.
    {'target': {'preset': '02A', 'snapshot': 1}, 'slot': 3, 'model': 'HD2_DM4TubeDrive',
     'param': 'Drive', 'inputs': [{'take_id': 'di-01a-2', 'content_sha256': 'b' * 64}]},
    # A different slot and model: Scream 808 on block 1 of 05C.
    {'target': {'preset': '05C', 'snapshot': 0}, 'slot': 1, 'model': 'HD2_DistScream808Mono',
     'param': 'Tone', 'inputs': [{'take_id': 'di-05c-1', 'content_sha256': 'c' * 64}]},
]


def raw(combo, **extra):
    return {'purpose': 'setting_change', 'target': combo['target'], 'inputs': combo['inputs'],
            'allowed_changes': [{'slot': combo['slot'], 'expected_model': combo['model'],
                                 'param': combo['param']}], **extra}


def chain(slot, model, params):
    rows = [{'slot': i, 'empty': True} for i in range(10)]
    rows[slot] = {'slot': slot, 'empty': False, 'model': model, 'enabled': True, 'params': params}
    return {'chain': rows}


@pytest.mark.parametrize('combo', COMBOS)
def test_definition_carries_target_inputs_and_catalog_units(combo):
    job = normalize_job_definition(raw(combo))
    from podgoai.tone.common import parse_slot
    assert job['target']['preset'] == parse_slot(combo['target']['preset'])
    assert job['target']['target_fingerprint'] is None
    change = job['allowed_changes'][0]
    assert change['range'] is not None and change['unit']
    assert job['inputs'][0]['content_sha256'] == combo['inputs'][0]['content_sha256']
    assert job['same_di_required'] and job['scope']['save_scope'] == 'none'


@pytest.mark.parametrize('combo', COMBOS)
def test_parameter_missing_from_model_is_refused_at_intake(combo):
    bad = raw(combo)
    bad['allowed_changes'][0]['param'] = 'NoSuchKnob'
    with pytest.raises(ValueError, match='does not exist'):
        normalize_job_definition(bad)


def test_range_outside_catalog_limits_is_refused():
    bad = raw(COMBOS[1])
    bad['allowed_changes'][0]['range'] = [0.0, 1.5]
    with pytest.raises(ValueError, match='exceeds'):
        normalize_job_definition(bad)


def test_same_di_rule_applies_only_to_setting_change():
    combo = COMBOS[0]
    sided = [{'take_id': 'a', 'content_sha256': 'a' * 64, 'side': 'a'},
             {'take_id': 'b', 'content_sha256': 'b' * 64, 'side': 'b'}]
    with pytest.raises(ValueError, match='same DI'):
        normalize_job_definition({**raw(combo), 'inputs': sided})
    job = normalize_job_definition({**raw(combo), 'purpose': 'guitar_operation', 'inputs': sided})
    assert not job['same_di_required']


def test_save_target_needs_its_own_permission():
    with pytest.raises(ValueError, match='save_original'):
        normalize_job_definition({**raw(COMBOS[0]), 'scope': {'save_scope': 'target', 'wip_use': True}})


def test_content_hash_mismatch_is_refused():
    with pytest.raises(ValueError, match='changed'):
        normalize_job_definition(raw(COMBOS[0]), takes=lambda take: 'f' * 64)


@pytest.mark.parametrize('combo', COMBOS)
def test_prepare_refuses_model_mismatch_and_missing_parameter(combo):
    job = normalize_job_definition(raw(combo))
    assert resolve_slot(job, chain(combo['slot'], combo['model'], {combo['param']: .5})) == combo['slot']
    with pytest.raises(ValueError, match='model_mismatch'):
        resolve_slot(job, chain(combo['slot'], 'HD2_FXLoopMono1', {combo['param']: .5}))
    with pytest.raises(ValueError, match='unknown_parameter'):
        resolve_slot(job, chain(combo['slot'], combo['model'], {'Other': .5}))


def test_legacy_definitions_map_through_the_same_validation():
    tc1 = job_of({'tc': 'tc1', 'takes': ['one'], 'fixed_gain': .2})
    assert tc1['profile']['strategy'] == 'local_search' and tc1['profile']['fixed'] == {'Gain': .2}
    assert {c['param'] for c in tc1['allowed_changes']} == {'Tone', 'Level'}
    tc2 = job_of({'tc': 'tc2', 'takes': ['one'], 'slot': 3, 'candidates': [{'Drive': .4}],
                  'save_wip': True, 'finalization': {'target_slot': '02A'}})
    assert tc2['profile']['ranking'] == 'sustain_gap' and tc2['profile']['require_sustain_transfer']
    assert tc2['allowed_changes'][0]['slot'] == 3 and tc2['scope']['save_scope'] == 'target'
    assert tc2['target']['preset'] == 4
    output = legacy_job({'kind': 'measure_output', 'takes': ['x'], 'source_slot': '02A', 'isolate': True})
    assert output['purpose'] == 'preset_output' and output['allowed_changes'] == []


def test_attach_is_idempotent_for_stored_definitions():
    first = attach_job({'job': raw(COMBOS[0])})
    assert attach_job(first)['job'] == first['job']

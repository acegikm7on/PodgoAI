"""Bounded TC2 search with separate loudness, sustain and spectrum decisions."""

import math

import numpy as np

from podgoai.analyze import TONE_BANDS
from podgoai.analyze.weighting import WEIGHTS, weighted_mae, metadata as weighting_metadata

EQ = ('Bass', 'Mid', 'Treble')
WORKFLOW_VERSION = 2
WORKFLOW = 'drive_then_level_then_tone_v2'
BANDS = tuple(name for name, _, _ in TONE_BANDS)


def validate_search(definition, levels):
    settings = definition['sustain_search']
    if not isinstance(settings, dict) or definition['tc'] != 'tc2' or definition['purpose'] != 'optimize':
        raise ValueError('sustain_search is a TC2 optimization option')
    if len(definition['takes']) != 3 or len(set(definition['takes'])) != 3 or levels != [0.0]:
        raise ValueError('sustain_search requires three distinct original DI takes at unity')
    candidates = definition['candidates']
    if set(candidates[0]) != {'Drive', 'Output', *EQ} or len({c['Drive'] for c in candidates}) != len(candidates):
        raise ValueError('provide one Tube Drive candidate per Drive with all five knobs')
    if any(abs(c[k]-.5)>1e-6 for c in candidates for k in EQ):
        raise ValueError('TC2 Drive search requires Bass/Mid/Treble=0.5')
    if any(abs(c['Output']-candidates[0]['Output'])>1e-6 for c in candidates):
        raise ValueError('TC2 Drive search requires one fixed Output across candidates')
    if settings.get('workflow_version', WORKFLOW_VERSION) != WORKFLOW_VERSION:
        raise ValueError('legacy TC2 workflow requires an explicit new definition')
    settings['workflow_version'] = WORKFLOW_VERSION
    points = settings.get('output_points')
    if (not isinstance(points, list) or len(points) != 2
            or not all(type(x) in (float, int) and 0 <= x <= 1 for x in points)
            or points[1]-points[0] < .01):
        raise ValueError('output_points must be two ascending approved values within 0..1')
    ranges = definition['target'].get('feature_ranges', {})
    if any('band_db_'+band not in ranges for band in BANDS):
        raise ValueError('confirm a target interval for each of the ten POD Go bands')
    if float(definition['target'].get('active_rms_db', 0)) != 0:
        raise ValueError('TC2 sustain search uses 0 dB as its level target')
    if not math.isfinite(float(settings.get('target_pct', 20.))):
        raise ValueError('target_pct must be finite')
    if len(candidates)+11 > definition.get('max_measurements', 24):
        raise ValueError('sustain_search exceeds max_measurements')


def search(adapter, job):
    """Keep the USB route for the batch, with isolated streams per render."""
    from podgoai.record.ab_capture import _with_reamp, reamp_preset, audible_digest
    from podgoai.record.optimize import read_sides

    if adapter.d['sustain_search'].get('workflow_version') != WORKFLOW_VERSION:
        raise ValueError('TC2 workflow changed; start an explicit new definition before device access')
    original = adapter.state()
    def run(dry, rate, incoming, outgoing):
        side_a, _side_b = read_sides(adapter.pedal, adapter.d['snapshot_a'], adapter.d['snapshot_b'])
        reference = reamp_preset(side_a)
        result = _search(adapter, job, (incoming, outgoing), reference)
        observed_a, _observed_b = read_sides(adapter.pedal, adapter.d['snapshot_a'], adapter.d['snapshot_b'])
        if audible_digest(reference) != audible_digest(reamp_preset(observed_a)):
            raise RuntimeError('reference A changed during sustain batch')
        return result
    try:
        result = _with_reamp(adapter.pedal, np.zeros(1, dtype=np.float32), 48000, run)
        if result['clips']:
            adapter.saved_round(result['parameters'], result['clips'])
        return result
    except Exception as operation_error:
        prepared = next(task['result']['state'] for task in job['tasks']
                        if task['kind']=='prepare' and task['state']=='completed')
        expected = prepared['chain'][adapter.d['slot']]['params']
        try:
            adapter.call('set_snapshot', adapter.d['snapshot_b'])
            for knob in adapter.d['candidates'][0]:
                adapter.call('set_param', adapter.d['slot'], knob, expected[knob])
            restored = adapter.state()['chain'][adapter.d['slot']]['params']
            if any(abs(restored[k]-expected[k]) > .0001 for k in adapter.d['candidates'][0]):
                raise RuntimeError('sustain knob restore readback differs')
            adapter.call('set_snapshot', original['snapshot'])
            details = dict(getattr(operation_error,'details',{}) or {})
            details.setdefault('state','failed')
            details['knob_recovery'] = {'verified':True, 'expected':expected, 'observed':restored}
            operation_error.details = details
        except Exception as recovery_error:
            error = RuntimeError('sustain recovery required: '+str(recovery_error))
            error.details = {'state':'recovery_required', 'recovery':{
                'expected_parameters':expected, 'expected_snapshot':original['snapshot'],
                'expected_input':(original.get('input',{}).get('@input') or {}).get('source'), 'verified':False}}
            raise error from operation_error
        raise


def _search(adapter, job, render_route, reference_a):
    """Commit input results through measure_round's existing durable receipts."""
    definition = adapter.d
    target = definition['target']
    tolerance = float(target.get('tolerance_db', .5))
    goal = float(definition['sustain_search'].get('target_pct', 20.))
    reports = []

    def measure(label, parameters, *, short=True):
        adapter.check_control()
        for previous in reports:
            cached = previous.get('result') or {}
            scope = cached.get('measurement_scope', 'montage' if previous.get('short',True) else 'full_inputs')
            if cached.get('parameters') == parameters and scope == ('montage' if short else 'full_inputs'):
                reports.append({'step':label, 'result':cached, 'short':short, 'reused_step':previous['step']})
                return cached
        task = {'id': 'sustain-search:'+label, 'payload': {'parameters': parameters}}
        from podgoai.record.experiments import digest
        from podgoai.analyze import MEASUREMENT_VERSION
        key = 'sustain-step:'+adapter.job_id+':'+digest({
            'workflow_version':WORKFLOW_VERSION, 'label':label, 'parameters':parameters, 'short':short, 'analysis':MEASUREMENT_VERSION})
        receipt = adapter.store.receipt(key)
        if receipt:
            import json
            result = json.loads(receipt['payload'])
        else:
            result = adapter.measure_round(task, job, short=short, render_route=render_route,
                                           reference_a=reference_a)['result']
            adapter.store.write_receipt(key, adapter.job_id, 'measured', result)
        reports.append({'step': label, 'result': result, 'short':short})
        return result

    def rms(result):
        row = result['clips'][0]
        from podgoai.analyze.event_level import aggregate as selected_level
        level = selected_level(result['clips'],target.get('level_metric','active_rms')).get('b_minus_a_db')
        if (row.get('measurement_valid') is not True or row.get('clip_samples') != 0
                or level is None or not math.isfinite(level)):
            return None
        return level

    def spectrum(result):
        bands = result['clips'][0].get('band_delta_level_matched_db') or {}
        if any(bands.get(b) is None or not math.isfinite(bands[b]) for b in BANDS):
            return None
        return np.array([bands[b] for b in BANDS])

    ranges = [target['feature_ranges']['band_db_'+band] for band in BANDS]
    low, high = np.asarray(ranges).T

    def band_error(values):
        return weighted_mae(np.maximum(np.maximum(low-values, values-high), 0))

    def eligible(result):
        level = rms(result)
        sustain = result['sustain'][0]
        return (level is not None and abs(level) <= tolerance and sustain['valid']
                and isinstance(sustain.get('gap_reduction_pct'), (int,float))
                and math.isfinite(sustain['gap_reduction_pct'])
                and sustain['gap_reduction_pct'] > 0 and spectrum(result) is not None)

    # Phase 1: only Drive moves. EQ is neutral and Output is held fixed.
    # Loudness and tone are recorded but must not influence Drive ranking.
    drive_candidates = []
    for index, candidate in enumerate(definition['candidates']):
        if any(abs(candidate[k]-.5)>1e-6 for k in EQ):
            raise ValueError('TC2 Drive search requires Bass/Mid/Treble=0.5')
        if abs(candidate['Output']-definition['candidates'][0]['Output'])>1e-6:
            raise ValueError('TC2 Drive search requires one fixed Output across candidates')
        measured = measure(f'drive-{index}-sustain', candidate)
        clips = measured.get('clips') or []
        sustain = measured.get('sustain') or []
        valid = (bool(clips) and all(c.get('measurement_valid') is True and c.get('clip_samples') == 0 for c in clips)
                 and bool(sustain) and all(row.get('valid') and
                     isinstance(row.get('gap_reduction_pct'), (int,float)) and
                     math.isfinite(row['gap_reduction_pct']) and row['gap_reduction_pct'] > 0
                     for row in sustain))
        if valid:
            error = max(abs(row['gap_reduction_pct']-goal) for row in sustain)
            drive_candidates.append((error, index, measured))
        else:
            reports.append({'step':f'drive-{index}-rejected','reason':'invalid_or_nonpositive_sustain_capture'})

    def stopped(reason, parameters):
        return {'parameters':parameters,'clips':[],'sustain':[],
                'assessment':{'feasible':False},'search':reports,'reason':reason,
                'workflow':WORKFLOW,'phase_order':['drive','level','tone']}

    if not drive_candidates:
        return stopped('no_valid_drive_candidate', definition['candidates'][0])
    drive_result = min(drive_candidates, key=lambda item:item[:2])[2]
    selected = dict(drive_result['parameters'])
    reports.append({'step':'drive-selected','parameters':selected,
                    'sustain':drive_result['sustain'],'selection':'sustain target error only; stable candidate order for ties'})

    # Phase 2: fix selected Drive, match only Output, then verify the fit.
    left, right = definition['sustain_search']['output_points']
    first = measure('level-low', {**selected, 'Output':left})
    second = measure('level-high', {**selected, 'Output':right})
    y0,y1 = rms(first),rms(second)
    if y0 is None or y1 is None or y1-y0 < .1 or not y0 <= 0 <= y1:
        return stopped('invalid_or_unbracketed_level_model', selected)
    level_slope = (y1-y0)/(right-left)
    output = max(left, min(right, left-y0*(right-left)/(y1-y0)))
    center = measure('level-match', {**selected, 'Output':output})
    if not eligible(center):
        return stopped('level_match_verification_failed', selected)
    level_models = {selected['Drive']:level_slope}
    parameters = center['parameters']
    phase_checks = {'drive_selection_sustain':drive_result['sustain'],
                    'after_level_sustain':center['sustain'],
                    'drive_fixed_after_selection':selected['Drive'],
                    'note':'Output/EQ can change downstream nonlinear response; report sustain again, do not silently reselect Drive'}
    # Phase 3: only now inspect ten-band tone errors and move EQ if needed.
    baseline = spectrum(center)
    columns, moves, level_columns = [], [], []
    for knob in (EQ if band_error(baseline)>1e-9 else ()):
        step = .05 if parameters[knob] <= .95 else -.05
        probe = measure('eq-'+knob, {**parameters, knob: parameters[knob]+step})
        values = spectrum(probe)
        if values is None or rms(probe) is None:
            break
        columns.append((values-baseline)/step)
        level_columns.append((rms(probe)-rms(center))/step)
        moves.append(step)
    eq_report = {'frequency_weighting': weighting_metadata(), 'bands': list(BANDS), 'knobs': list(EQ),
                 'probe_moves': moves, 'columns_db_per_unit': [v.tolist() for v in columns],
                 'level_db_per_unit': level_columns}
    if len(columns) == len(EQ):
        desired = np.clip(baseline, low, high)
        model = np.column_stack(columns)
        condition = float(np.linalg.cond(model))
        eq_report['condition_number'] = condition if math.isfinite(condition) else None
        if np.any(desired != baseline) and np.linalg.matrix_rank(model) == len(EQ) and np.linalg.cond(model) < 1e4:
            weights = np.sqrt(np.asarray(WEIGHTS))
            proposal = np.linalg.lstsq(model*weights[:,None], (desired-baseline)*weights, rcond=None)[0]
            proposal = np.clip(proposal, -.05, .05)
            corrected = {**parameters, **{k: float(np.clip(parameters[k]+v, 0, 1))
                                          for k,v in zip(EQ, proposal)}}
            predicted_level = rms(center)+float(np.dot(level_columns, proposal))
            corrected['Output'] = float(np.clip(parameters['Output']-
                predicted_level/level_models[parameters['Drive']], left, right))
            eq_report['proposed_parameters'] = corrected
            if corrected != parameters:
                check = measure('eq-combined', corrected)
                eq_report['observed_bands'] = spectrum(check).tolist() if spectrum(check) is not None else None
                eq_report['observed_level_db'] = rms(check)
                if (eligible(check) and band_error(spectrum(check)) < band_error(baseline)
                        and abs(check['sustain'][0]['gap_reduction_pct']-goal)
                            <= abs(center['sustain'][0]['gap_reduction_pct']-goal)):
                    parameters = corrected

    # Recheck the actual combined setting before spending three full renders.
    # Never reselect Drive to repair a level/EQ error. At most one measured
    # Output correction, within the already approved bracket and render budget.
    preflight = measure('pre-full', parameters)
    level = rms(preflight)
    if level is None or not preflight.get('sustain') or not preflight['sustain'][0]['valid']:
        return stopped('pre_full_invalid', parameters)
    if abs(level) > tolerance:
        corrected = {**parameters, 'Output':float(np.clip(
            parameters['Output']-level/level_slope, left, right))}
        if corrected != parameters:
            preflight = measure('pre-full-level-trim', corrected)
            if eligible(preflight):
                parameters = corrected
    if not eligible(preflight) or band_error(spectrum(preflight)) > 1e-9:
        return {**preflight, 'assessment':{**preflight.get('assessment',{}),
                    'feasible':False, 'constraint_violations':[
                        *preflight.get('assessment',{}).get('constraint_violations',[]),
                        {'constraint':'full_input_validation_not_run'}]},
                'search':reports, 'eq_response':eq_report,
                'workflow':WORKFLOW, 'phase_order':['drive','level','tone'],
                'phase_checks':phase_checks, 'reason':'short_candidate_not_ready_for_full',
                'full_input_validation_required':True}
    final = measure('full', parameters, short=False)
    errors = [{'id':row['id'], 'target_pct':goal,
               'error_pct':row['gap_reduction_pct']-goal if row['gap_reduction_pct'] is not None else None}
              for row in final['sustain']]
    return {**final, 'search': reports, 'eq_response': eq_report,
            'workflow':WORKFLOW,'phase_order':['drive','level','tone'], 'phase_checks':phase_checks,
            'sustain_target_pct':goal, 'sustain_target_errors':errors}

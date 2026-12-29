"""Offline reuse of compatible render WAVs for local Tone/Level identification.

No pedal, audio stream, or old measurement JSON is used as an analysis fallback.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import uuid
from pathlib import Path

import numpy as np

from podgoai.analyze import MEASUREMENT_VERSION
from podgoai.record.takes import takes_dir


def analysis_signature():
    import podgoai.analyze as analysis
    digest = hashlib.sha256(str(MEASUREMENT_VERSION).encode())
    folder = Path(analysis.__file__).parent
    # Keep same-number analysis edits from silently sharing derived priors.
    for path in sorted(folder.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    from importlib.metadata import version, PackageNotFoundError
    for dependency in ('pyloudnorm','visqol-python'):
        try: digest.update((dependency+':'+version(dependency)).encode())
        except PackageNotFoundError: digest.update((dependency+':unavailable').encode())
    digest.update(np.__version__.encode())
    return digest.hexdigest()


def _render_side(side):
    side = copy.deepcopy(side)
    # All cached reamps use USB 3/4, regardless of the live input before tuning.
    source = (side.get('input') or {}).get('@input')
    if isinstance(source, dict):
        source['value'], source['source'] = 4, 'USB 3/4'
    return side


def _coordinate(preset):
    blocks = [b for b in preset.get('chain', [])
              if b.get('model') == 'HD2_DistScream808Mono' and b.get('enabled') is True]
    if len(blocks) != 1:
        return None
    try:
        xy = tuple(round(float(blocks[0]['params'][k]), 4) for k in ('Tone', 'Level'))
    except (KeyError, TypeError, ValueError):
        return None
    return xy if all(math.isfinite(v) and 0 <= v <= 1 for v in xy) else None


def collect_render_history(clips, side_a, side_b, snapshot_a, snapshot_b,
                           external_token, center, *, radius=.05,
                           max_candidates=32, boundary_hook=None):
    """Return same-contract measurements from WAVs, with zero device operations.

    Intersect coordinates across every requested clip; do not silently train
    on only a subset. Persist analysis by WAV content + input/chain identity +
    current analysis version/signature. Missing/incompatible assets are skipped.
    """
    from podgoai.record.ab_capture import (
        audible_digest, input_identity, _cache_file, _load_cached_tone,
        _tone_delta, REAMP_SAMPLE_RATE,
    )
    from podgoai.record.jacobian import fixed_chain_digest
    from podgoai.record.optimize import _measure_rows
    from podgoai.record.reamp import resample
    from podgoai.record.performance import count
    from podgoai.analyze import compare_same_di

    if max_candidates < 0:
        raise ValueError('max_candidates must not be negative')
    diagnostics = {'source': 'render_cache', 'compatible_coordinates': 0,
                   'reanalyzed_pairs': 0, 'analysis_cache_hits': 0, 'rejected': {}}
    def reject(reason):
        diagnostics['rejected'][reason] = diagnostics['rejected'].get(reason, 0) + 1
    if not clips or not external_token.strip() or max_candidates == 0:
        return {'samples': [], 'diagnostics': diagnostics}
    a, b = copy.deepcopy(side_a), copy.deepcopy(side_b)
    # Older verified_sides records retain the pre-route input source. Route
    # identity v3 separately fixes USB 3/4. Accept that exact metadata or the
    # USB-source projection, never a different gate/output/fixed chain.
    a_variants = [a, _render_side(a)]
    wanted_fixed = {fixed_chain_digest(s, external_token) for s in (b, _render_side(b))}
    signature = analysis_signature()
    candidates = []
    for clip in clips:
        identity = input_identity(clip['di'], clip['samplerate'], clip['id'], external_token)
        token = json.dumps(identity, sort_keys=True)
        a_path = None
        for variant in a_variants:
            candidate = _cache_file(clip['id'], snapshot_a, audible_digest(variant, token))
            try:
                meta = json.loads(candidate.with_suffix('.json').read_text(encoding='utf8'))
                if (meta.get('input_identity') == identity and
                        meta.get('samplerate') == REAMP_SAMPLE_RATE and
                        audible_digest(meta.get('preset', {}), token) == audible_digest(variant, token)
                        and candidate.is_file()):
                    a_path = candidate
                    break
            except (OSError, ValueError, TypeError):
                continue
        if a_path is None:
            reject('reference_missing_or_invalid')
            return {'samples': [], 'diagnostics': diagnostics}
        prefix = a_path.name.rsplit(f'-snap{snapshot_a}-', 1)[0]
        found = {}
        for path in sorted(a_path.parent.glob(prefix + f'-snap{snapshot_b}-*.json')):
            if boundary_hook:
                boundary_hook()
            try:
                meta = json.loads(path.read_text(encoding='utf8'))
                preset = meta.get('preset', {})
                xy = _coordinate(preset)
                if (meta.get('input_identity') != identity or
                        meta.get('samplerate') != REAMP_SAMPLE_RATE or
                        fixed_chain_digest(preset, external_token) not in wanted_fixed):
                    reject('candidate_contract_mismatch'); continue
                if xy is None or max(abs(xy[i] - center[i]) for i in (0, 1)) > radius + 1e-8:
                    continue
                wave = path.with_suffix('.wav')
                # Filename and preset must agree; never associate a mislabeled render.
                if wave != _cache_file(clip['id'], snapshot_b, audible_digest(preset, token)) or not wave.is_file():
                    reject('candidate_missing_or_mislabeled'); continue
                found[xy] = (wave, a_path, identity, clip)
            except (OSError, ValueError, TypeError, KeyError):
                reject('candidate_metadata_invalid')
        candidates.append(found)
    coordinates = set(candidates[0]).intersection(*(set(c) for c in candidates[1:]))
    coordinates = sorted(coordinates, key=lambda xy: (sum((xy[i]-center[i])**2 for i in (0, 1)), xy))[:max_candidates]
    diagnostics['compatible_coordinates'] = len(coordinates)
    samples = []
    loaded_waves = {}
    for xy in coordinates:
        rows = []
        for found in candidates:
            if boundary_hook:
                boundary_hook()
            wave, reference, identity, clip = found[xy]
            try:
                hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (reference, wave)]
                key_data = {'identity': identity, 'a': audible_digest(a),
                            'fixed_b': sorted(wanted_fixed), 'xy': xy, 'wave_hashes': hashes,
                            'measurement_version': MEASUREMENT_VERSION,
                            'analysis_signature': signature}
                key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
                path = takes_dir() / 'ab' / 'history-analysis' / (key + '.json')
                measured = None
                if path.is_file():
                    try:
                        stored = json.loads(path.read_text(encoding='utf8'))
                        if stored.get('key') == key and stored.get('row', {}).get('analysis_signature') == signature:
                            measured = stored['row']
                            diagnostics['analysis_cache_hits'] += 1
                            count('history_analysis_cache_hits')
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                if measured is None:
                    tones = []
                    for p in (reference, wave):
                        cache_key = (str(p), json.dumps(identity, sort_keys=True))
                        if cache_key not in loaded_waves:
                            loaded_waves[cache_key] = _load_cached_tone(p, REAMP_SAMPLE_RATE, identity)
                        tones.append(loaded_waves[cache_key])
                    if any(t is None for t in tones):
                        reject('wave_invalid'); break
                    dry = resample(clip['di'], clip['samplerate'], REAMP_SAMPLE_RATE)
                    compared = compare_same_di(*tones, dry, REAMP_SAMPLE_RATE)
                    measured = _measure_rows({'tone_b_minus_a': _tone_delta(compared),
                        'note': compared.get('note'), 'reused_b': True}, clip['id'], clip.get('role', ''))
                    if measured.get('measurement_valid') is not True:
                        reject('analysis_invalid'); break
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
                    temporary.write_text(json.dumps({'key': key, 'row': measured}), encoding='utf8')
                    os.replace(temporary, path)
                    diagnostics['reanalyzed_pairs'] += 1
                    count('history_render_reanalyses')
                if (measured.get('id') != clip['id'] or measured.get('measurement_version') != MEASUREMENT_VERSION
                        or measured.get('measurement_valid') is not True or measured.get('analysis_signature') != signature):
                    reject('analysis_contract_invalid'); break
                rows.append(copy.deepcopy(measured))
            except (OSError, ValueError, TypeError, KeyError):
                reject('analysis_or_asset_error'); break
        if len(rows) == len(clips):
            samples.append({'parameters': dict(zip(('tone', 'level'), xy)),
                            'metrics': {'clips': rows, 'new_b_renders': 0}})
    return {'samples': samples, 'diagnostics': diagnostics}


def fit_history_prior(samples, center, *, chain_digest, external_token, di_ids,
                      target=None, radius=.05, max_condition=1000.):
    """Fit signed RMS + ten octave-band dB errors, rejecting rank-deficient local data.

    Residuals describe in-sample model fit; they are not repeatability/noise or
    a claim that a candidate is feasible. Predictions still require confirmation.
    """
    from podgoai.record.jacobian import _clip_map, _ready
    from podgoai.record.feature_target import features
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('radius must be finite and positive')
    report = {'source': 'history_regression', 'accepted': False, 'sample_count': 0}
    usable = {}
    signature = analysis_signature()
    required_features = set((target or {}).get('feature_ranges', {}))
    for sample in samples:
        try:
            xy = tuple(float(sample['parameters'][k]) for k in ('tone', 'level'))
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in xy): continue
            if max(abs(xy[i]-center[i]) for i in (0, 1)) > radius + 1e-8: continue
            metrics = copy.deepcopy(sample['metrics'])
            metrics['level_metric'] = (target or {}).get('level_metric', 'active_rms')
            raw = metrics.get('clips', [])
            if not raw or any(c.get('measurement_version') != MEASUREMENT_VERSION or
                    c.get('measurement_valid') is not True or c.get('analysis_signature') != signature or c.get('clip_samples') != 0 for c in raw): continue
            rows = _clip_map(metrics)
            if len(rows) != len(raw) or any(not _ready(c) for c in rows.values()): continue
            if any(not all(isinstance(features(c).get(f), (float, int)) and math.isfinite(features(c)[f])
                           for f in required_features) for c in rows.values()): continue
            usable[xy] = rows
        except (KeyError, ValueError, TypeError):
            continue
    report['sample_count'] = len(usable)
    if len(usable) < 3:
        return None, {**report, 'reason': 'insufficient_compatible_samples'}
    groups = list(usable.values())
    clip_ids = set(groups[0])
    if any(set(g) != clip_ids for g in groups):
        return None, {**report, 'reason': 'incomplete_clip_set'}
    axis = (np.asarray(list(usable), dtype=float) - np.asarray(center)) / radius
    design = np.column_stack([np.ones(len(axis)), axis])
    singular = np.linalg.svd(design, compute_uv=False)
    rank = int(np.linalg.matrix_rank(design))
    condition = float(singular[0]/singular[-1]) if singular[-1] > 0 else float('inf')
    report.update(design_rank=rank, condition_number=condition if math.isfinite(condition) else None)
    if rank < 3 or condition > max_condition:
        return None, {**report, 'reason': 'rank_deficient_or_ill_conditioned'}
    columns = {}; residuals = {}
    for clip_id in sorted(clip_ids):
        rows = [g[clip_id] for g in groups]
        values = np.asarray([[c['active_rms_db'], *c['shape_delta']] for c in rows], dtype=float)
        coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
        delta = values - design @ coefficients
        slopes = coefficients[1:] / radius
        available = set.intersection(*(set(k for k,v in features(c).items()
                         if isinstance(v, (int,float)) and math.isfinite(v)) for c in rows))
        feature_slopes = {}
        for name in sorted(available):
            fit = np.linalg.lstsq(design, [features(c)[name] for c in rows], rcond=None)[0]
            feature_slopes[name] = {'tone': float(fit[1]/radius), 'level': float(fit[2]/radius)}
        columns[clip_id] = {'drms_dtone': float(slopes[0,0]), 'drms_dlevel': float(slopes[1,0]),
            'dshape_dtone': slopes[0,1:].tolist(), 'dshape_dlevel': slopes[1,1:].tolist(),
            'features': feature_slopes}
        residuals[clip_id] = {'rms_rmse_db': float(np.sqrt(np.mean(delta[:,0]**2))),
                              'shape_mean_absolute_residual': float(np.mean(np.abs(delta[:,1:])))}
    report.update(accepted=True, reason=None, residuals=residuals)
    prior = {'measurement_version': MEASUREMENT_VERSION, 'analysis_signature': signature,
             'chain_digest': chain_digest, 'external_token': external_token, 'di_ids': list(di_ids),
             'center': dict(zip(('tone','level'), center)), 'radius': radius, 'J': columns,
             'source': 'history_regression', 'fit_report': report}
    return prior, report

"""Pool A-output modal windows; compare B at those same aligned times."""
import math
import numpy as np

BIN_DB = 0.5
VERSION = 1


def window_stats(a, b, rate: int) -> dict:
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if rate <= 0 or len(a) != len(b) or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {'version': VERSION, 'valid': False, 'bins': []}

    n = max(1, round(rate * 0.01))
    starts = np.arange(0, len(a), n)
    counts = np.minimum(n, len(a) - starts)

    ap = np.add.reduceat(a * a, starts) / counts
    bp = np.add.reduceat(b * b, starts) / counts

    db = 10 * np.log10(np.maximum(ap, 1e-30))
    active = (ap > 0) & (db >= max(float(db.max()) - 30.0, -120.0))
    indices = np.floor(db / BIN_DB).astype(int)

    bins = []
    if np.any(active):
        active_indices = indices[active]
        active_ap = ap[active]
        active_bp = bp[active]

        min_idx = int(active_indices.min())
        shifted = active_indices - min_idx
        bin_counts = np.bincount(shifted)
        bin_ap = np.bincount(shifted, weights=active_ap)
        bin_bp = np.bincount(shifted, weights=active_bp)

        present = np.flatnonzero(bin_counts > 0)
        for p in present:
            bins.append({
                'index': int(p + min_idx),
                'count': int(bin_counts[p]),
                'a_power_sum': float(bin_ap[p]),
                'b_power_sum': float(bin_bp[p]),
            })

    return {
        'version': VERSION,
        'valid': bool(bins),
        'window_ms': 10.0,
        'bin_db': BIN_DB,
        'bins': bins,
    }


def aggregate(clips: list) -> dict:
    clips = list(clips)
    pooled: dict[int, list] = {}
    if not clips:
        return {'valid': False, 'reason': 'missing_modal_stats'}

    for clip in clips:
        stats = clip.get('a_mode_level') or {}
        if not stats.get('valid') or stats.get('version') != VERSION or stats.get('bin_db') != BIN_DB:
            return {'valid': False, 'reason': 'missing_or_incompatible_modal_stats'}
        for row in stats['bins']:
            total = pooled.setdefault(row['index'], [0, 0.0, 0.0])
            total[0] += row['count']
            total[1] += row['a_power_sum']
            total[2] += row['b_power_sum']

    if not pooled:
        return {'valid': False, 'reason': 'silent_A'}

    # A tied mode uses the louder bin; report all ties so this is reproducible.
    maximum = max(v[0] for v in pooled.values())
    ties = sorted(k for k, v in pooled.items() if v[0] == maximum)
    index = ties[-1]
    count, ap, bp = pooled[index]

    if ap <= 0 or bp <= 0 or not all(math.isfinite(x) for x in (ap, bp)):
        return {'valid': False, 'reason': 'silent_or_invalid_modal_output'}

    return {
        'valid': True,
        'metric': 'a_mode',
        'window_ms': 10.0,
        'bin_db': BIN_DB,
        'a_modal_bin_dbfs': [index * BIN_DB, (index + 1) * BIN_DB],
        'tied_bins': [k * BIN_DB for k in ties],
        'selected_windows': count,
        'a_dbfs': 10 * math.log10(ap / count),
        'b_dbfs': 10 * math.log10(bp / count),
        'b_minus_a_db': 10 * math.log10(bp / ap),
        'files': len(clips),
    }


def model_clips(metrics: dict | None) -> list:
    """Private linear-model view: one pooled level scalar, per-clip texture."""
    clips = (metrics or {}).get('clips') or []
    metric=(metrics or {}).get('level_metric')
    if metric in ('attack_common_sustain','bs1770'):
        from podgoai.analyze.event_level import clip_value
        return [{**row,'diagnostic_active_rms_db':row.get('active_rms_db'),
                 'active_rms_db':clip_value(row,metric),'model_level_metric':metric} for row in clips]
    if (metrics or {}).get('level_metric') != 'a_mode':
        return clips
    result = aggregate(clips)
    return [
        {
            **row,
            'diagnostic_active_rms_db': row.get('active_rms_db'),
            'active_rms_db': result.get('b_minus_a_db'),
            'model_level_metric': 'a_mode',
        }
        for row in clips
    ]

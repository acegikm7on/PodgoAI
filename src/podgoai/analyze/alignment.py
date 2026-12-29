"""Residual delay diagnostic using level envelopes and sub-millisecond sample refinement.

Measures reamp latency between dry DI and wet processed signal:
1. Coarse envelope cross-correlation across 1 ms blocks (robust to phase/distortion).
2. Fine sample-accurate search around the peak for exact sample-level alignment.
"""
from __future__ import annotations

import numpy as np


def residual_delay(dry, wet, rate: int, max_ms: float = 100.0, *, _band_fallback: bool = True, _envelope_mode: str = "linear") -> dict:
    block = max(1, int(rate / 1000))

    def envelope(x):
        x = np.asarray(x, dtype=float).reshape(-1)
        n = x.size // block
        if n == 0:
            return np.zeros(0, dtype=float)
        values = np.sqrt(np.mean(x[: n * block].reshape(n, block) ** 2, axis=1))
        if _envelope_mode == "log":
            values = np.log(np.maximum(values, max(1e-12, float(values.max()) * .001)))
        return values

    a, b = envelope(dry), envelope(wet)
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    if n < 20 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"verified": False, "reason": "insufficient_signal"}

    # FFT cross-correlation plus prefix sums avoids repeated long dot products.
    size = 1 << (2 * n - 1).bit_length()
    cross = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    pa = np.concatenate(([0.0], np.cumsum(a)))
    pb = np.concatenate(([0.0], np.cumsum(b)))
    qa = np.concatenate(([0.0], np.cumsum(a * a)))
    qb = np.concatenate(([0.0], np.cumsum(b * b)))
    scores = []
    limit = min(int(max_ms), n // 4)
    for lag in range(-limit, limit + 1):
        aa = max(0, -lag)
        az = min(n, n - lag)
        ba = max(0, lag)
        bz = min(n, n + lag)
        count = az - aa
        sa = pa[az] - pa[aa]
        sb = pb[bz] - pb[ba]
        va = max(0.0, qa[az] - qa[aa] - sa * sa / count)
        vb = max(0.0, qb[bz] - qb[ba] - sb * sb / count)
        norm = np.sqrt(va * vb)
        covariance = cross[lag if lag >= 0 else size + lag] - sa * sb / count
        scores.append((float(covariance / norm) if norm > 1e-12 else -1.0, lag))

    score, lag = max(scores)
    separated = max((s for s, l in scores if abs(l - lag) > 5), default=-1.0)
    verified = score >= 0.7 and (score - separated) >= 0.02 and abs(lag) < limit

    coarse_samples = int(lag * block)
    final_samples = coarse_samples

    # Fine sample-accurate refinement around peak
    if verified and coarse_samples >= 0 and _envelope_mode == "linear":
        x_dry = np.asarray(dry, dtype=float).reshape(-1)
        x_wet = np.asarray(wet, dtype=float).reshape(-1)
        seg_len = min(len(x_dry), 8000)
        if seg_len > block:
            seg_dry = x_dry[:seg_len]
            norm_d = np.linalg.norm(seg_dry)
            if norm_d > 1e-9:
                search_offsets = range(max(0, coarse_samples - block), min(len(x_wet) - seg_len, coarse_samples + block + 1))
                fine_candidates = []
                for off in search_offsets:
                    seg_w = x_wet[off : off + seg_len]
                    norm_w = np.linalg.norm(seg_w)
                    if norm_w > 1e-9:
                        r = float(np.dot(seg_dry, seg_w) / (norm_d * norm_w))
                        fine_candidates.append((abs(r), off, r))
                if fine_candidates:
                    best_abs, best_off, best_r = max(fine_candidates, key=lambda x: x[0])
                    # If sample correlation is strong (>= 0.65), refine to sample-accurate offset
                    if best_abs >= 0.65:
                        final_samples = best_off

    lag_ms = float(final_samples / rate * 1000.0)

    result = {
        "verified": verified,
        "lag_samples": int(final_samples),
        "lag_ms": round(lag_ms, 3) if lag_ms != int(lag_ms) else int(lag_ms),
        "correlation": score,
        "peak_margin": score - separated,
        "reason": None if verified else "ambiguous_or_weak_envelope_correlation",
    }

    if not verified and _band_fallback:
        consensus = _band_consensus(dry, wet, rate, max_ms)
        if consensus is not None:
            return {**consensus, 'broadband_diagnostic': result}
        # Heavy gain compresses the level envelope; the pitched waveform survives.
        waveform = waveform_delay(dry, wet, rate, max_ms)
        if waveform['verified']:
            return {**waveform, 'broadband_diagnostic': result}
        return {**result, 'waveform_diagnostic': waveform}
    return result


def _chance_bound(segments, agreeing, tolerance, max_lag):
    """Upper bound on N independent unrelated segments agreeing this well.

    Assumes uniformly random peak lags (noise); a union bound over every lag
    center. A diagnostic of strength, not a calibrated probability for audio.
    """
    from math import comb
    lags = 2 * max_lag + 1
    p = min(1.0, (2 * tolerance + 1) / lags)
    tail = sum(comb(segments, j) * p ** j * (1 - p) ** (segments - j)
               for j in range(agreeing, segments + 1))
    return float(min(1.0, lags * tail))


def waveform_delay(dry, wet, rate: int, max_ms: float = 100.0, *,
                   segment_seconds: float | None = None, tolerance_ms: float = 0.5) -> dict:
    """Delay from the pitched waveform, verified by independent segments.

    Distortion flattens the level envelope but keeps the fundamental's zero
    crossings. Both signals get the same band-pass (150 Hz .. 1.5 kHz) and
    soft limiter, then each active DI segment is correlated with the wet signal
    on its own. A delay is verified only when several independent segments
    pick the same lag (within `tolerance_ms`) with a clear peak, so a single
    lucky peak or unrelated audio never establishes alignment. No audio is
    modified; the filters exist only to locate the delay.
    """
    from scipy.signal import butter, sosfilt
    base = {'verified': False, 'method': 'waveform_segment_consensus', 'lag_samples': None,
            'lag_ms': None, 'correlation': None, 'peak_margin': None,
            'band_hz': None, 'segments': [], 'valid_segments': 0, 'supporting_segments': 0}

    def fail(reason, **extra):
        return {**base, 'reason': reason, **extra}

    x = np.asarray(dry, dtype=float).reshape(-1)
    y = np.asarray(wet, dtype=float).reshape(-1)
    if rate <= 0 or not x.size or not y.size or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return fail('insufficient_signal')
    high = min(1500.0, .45 * rate)
    if high <= 300.0:
        return fail('sample_rate_too_low')
    max_lag = max(1, int(round(rate * max_ms / 1000.0)))
    tolerance = max(1, int(round(rate * tolerance_ms / 1000.0)))
    exclusion = max(2 * tolerance, int(round(rate * .002)))
    if segment_seconds is None:  # about six independent looks, each 1.5 .. 4 s
        segment_seconds = min(4.0, max(1.5, x.size / rate / 6.0))
    seg = min(int(round(segment_seconds * rate)), x.size // 3)
    if seg < rate // 2:
        return fail('insufficient_signal_for_independent_segments')
    sos = butter(3, [150.0, high], fs=rate, btype='bandpass', output='sos')
    a, b = sosfilt(sos, x), sosfilt(sos, y)
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa <= 1e-12 or sb <= 1e-12:
        return fail('insufficient_signal')
    a, b = np.tanh(a / (.5 * sa)), np.tanh(b / (.5 * sb))
    cumulative = np.concatenate(([0.0], np.cumsum(b * b)))
    band_rms = [float(np.sqrt(np.mean(a[i:i + seg] ** 2))) for i in range(0, x.size - seg + 1, seg)]
    floor = max(1e-6, .1 * max(band_rms, default=0.0))
    rows = []
    for index, start in enumerate(range(0, x.size - seg + 1, seg)):
        if band_rms[index] < floor:
            continue
        piece = a[start:start + seg]
        lo, hi = max(0, start - max_lag), min(b.size, start + seg + max_lag)
        window = b[lo:hi]
        if window.size < seg:
            continue
        size = 1 << (seg + window.size - 1).bit_length()
        corr = np.fft.irfft(np.fft.rfft(window, size) * np.conj(np.fft.rfft(piece, size)), size)
        offsets = np.arange(0, window.size - seg + 1)
        energy = cumulative[lo + offsets + seg] - cumulative[lo + offsets]
        norm = np.sqrt(float(np.sum(piece * piece)) * np.maximum(energy, 1e-18))
        score = corr[offsets] / norm
        lags = lo + offsets - start
        inside = np.abs(lags) <= max_lag
        score, lags = score[inside], lags[inside]
        if not score.size:
            continue
        peak = int(np.argmax(np.abs(score)))
        away = np.abs(lags - lags[peak]) > exclusion
        rival = float(np.max(np.abs(score[away]))) if away.any() else 0.0
        height = float(abs(score[peak]))
        ratio = height / rival if rival > 1e-12 else float('inf')
        rows.append({'start_s': round(start / rate, 3), 'lag_samples': int(lags[peak]),
                     'correlation': round(height, 4), 'peak_ratio': round(min(ratio, 99.0), 3),
                     'polarity': 1 if score[peak] >= 0 else -1,
                     'supported': bool(height >= .15 and ratio >= 1.1)})
    base.update(segments=rows, valid_segments=len(rows), band_hz=[150.0, round(high, 1)])
    supported = [r for r in rows if r['supported']]
    if len(rows) < 3:
        return fail('too_few_active_segments', segments=rows, valid_segments=len(rows))
    if len(supported) < 3:
        return fail('segments_lack_clear_peak', supporting_segments=len(supported))
    center = float(np.median([r['lag_samples'] for r in supported]))
    agreeing = [r for r in supported if abs(r['lag_samples'] - center) <= tolerance]
    polarity = 1 if sum(r['polarity'] for r in agreeing) >= 0 else -1
    agreeing = [r for r in agreeing if r['polarity'] == polarity]
    chosen = {id(r) for r in agreeing}
    for r in rows:
        r['agrees'] = id(r) in chosen
    fraction = len(agreeing) / len(rows)
    if len(agreeing) < 3 or fraction < .6:
        return fail('segments_disagree', supporting_segments=len(agreeing),
                    segment_agreement=round(fraction, 3))
    lag = int(round(float(np.median([r['lag_samples'] for r in agreeing]))))
    lags = [r['lag_samples'] for r in agreeing]
    bound = _chance_bound(len(rows), len(agreeing), tolerance, max_lag)
    return {**base, 'verified': True, 'reason': None, 'lag_samples': lag,
            'lag_ms': round(1000.0 * lag / rate, 3), 'polarity': polarity,
            'correlation': float(np.median([r['correlation'] for r in agreeing])),
            'peak_margin': float(np.median([r['correlation'] * (1 - 1 / r['peak_ratio'])
                                            for r in agreeing])),
            'peak_ratio': float(np.median([r['peak_ratio'] for r in agreeing])),
            'supporting_segments': len(agreeing), 'segment_agreement': round(fraction, 3),
            'spread_ms': round(1000.0 * (max(lags) - min(lags)) / rate, 3),
            'tolerance_ms': tolerance_ms, 'chance_agreement_bound': bound,
            'segments': rows}


def _band_consensus(dry, wet, rate, max_ms):
    """Require independent, audible bands to agree; never lower correlation gates.

    Filters are used only to estimate delay, never to change measured audio.
    All individually verified bands must agree within one millisecond.
    """
    from scipy.signal import butter, sosfilt
    left,right=(np.asarray(x,dtype=float).reshape(-1) for x in (dry,wet))
    total=[float(np.mean(x*x)) for x in (left,right)]
    if min(total)<=1e-18:return None
    bands=[]
    for low,high in ((80.,350.),(350.,1200.),(1200.,5000.)):
        high=min(high,.45*rate)
        if high<=low*1.2:continue
        sos=butter(3,[low,high],fs=rate,btype='bandpass',output='sos')
        a,b=sosfilt(sos,left),sosfilt(sos,right)
        if min(float(np.mean(a*a))/total[0],float(np.mean(b*b))/total[1])<.01:continue
        bands.append((low,high,a,b))
    for mode in ('linear','log'):
        verified=[]
        for low,high,a,b in bands:
            report=residual_delay(a,b,rate,max_ms,_band_fallback=False,_envelope_mode=mode)
            if report['verified']:verified.append({'band_hz':[low,high],**report})
        if len(verified)<2:continue
        lags=[r['lag_samples'] for r in verified]
        if max(lags)-min(lags)>max(1,round(rate*.001)):continue
        lag=int(round(float(np.median(lags))))
        return {'verified':True,'method':'multi_band_consensus' if mode=='linear' else 'multi_band_log_consensus',
                'envelope_feature':mode,'lag_samples':lag,'lag_ms':round(1000*lag/rate,3),
                'correlation':min(r['correlation'] for r in verified),
                'peak_margin':min(r['peak_margin'] for r in verified),'reason':None,
                'consensus_bands':verified,'consensus_tolerance_ms':1.0}
    return None

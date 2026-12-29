"""DI-onset paired RMS: 30 ms attack (63%) + common voiced sustain (37%).

Relative-to-own-event envelope endpoints are invariant to constant gain.
No per-sample B gate, extra tail energy, release or loudness normalization.
Heuristic comparison model, not a calibrated perceptual loudness standard.
"""
from __future__ import annotations
import math
import numpy as np

METRIC = 'attack_common_sustain'
MODEL = 'di_attack30_common_sustain_63_37_v2'
ATTACK_WEIGHT = .63
SUSTAIN_WEIGHT = .37
FIELDS = ('attack_db', 'common_sustain_db', 'attack_common_sustain_db', 'sustain_duration_delta_ms')


def _levels(x, hop):
    return np.array([np.sqrt(np.mean(x[i:i+hop] ** 2)) for i in range(0,len(x),hop)])


def di_onsets(dry, rate):
    hop=max(1,round(.01*rate));levels=_levels(dry,hop)
    if not len(levels):return []
    floor=max(1e-9,float(levels.max())*10**(-30/20));events=[]
    for i,value in enumerate(levels):
        previous=float(np.mean(levels[max(0,i-3):i])) if i else 0.
        sample=i*hop
        if value>floor and value>2*previous and (not events or sample-events[-1]>=round(.06*rate)):
            events.append(sample)
    return events


def _voiced_end(signal, start, limit, attack_len, hop):
    # Own-event relative threshold, never an absolute gate that drops a quiet B.
    levels=_levels(signal[start:limit],hop)
    anchor=levels[:max(1,math.ceil(attack_len/hop))]
    peak=float(np.max(anchor,initial=0.))
    if peak<=1e-12:return None
    threshold=peak*10**(-30/20)
    first=math.ceil(attack_len/hop)
    for i in range(first,max(first,len(levels)-2)):
        if np.all(levels[i:i+3]<threshold):return min(limit,start+i*hop)
    return limit


def measure(di,a,b,rate,*,alignment_verified=True):
    invalid={'valid':False,'model':MODEL,'metric':METRIC,'unit':'dB','events':[],
             'weights':{'attack':ATTACK_WEIGHT,'common_sustain':SUSTAIN_WEIGHT},'attack_window_ms':30,
             'calibrated_for_user':False,
             'calibration_scope':'heuristic level comparison; not calibrated for an individual listener and not validated across effects or monitoring levels',
             'frequency_weighted_diagnostic':None,**{key:None for key in FIELDS}}
    if rate<=0:return {**invalid,'reason':'invalid_samplerate'}
    dry,left,right=(np.asarray(x,dtype=float).reshape(-1) for x in (di,a,b))
    if not alignment_verified:return {**invalid,'reason':'signal_alignment_unverified'}
    if not len(dry) or min(len(left),len(right))<len(dry):return {**invalid,'reason':'render_length_mismatch'}
    if not all(np.isfinite(x).all() for x in (dry,left,right)):return {**invalid,'reason':'non_finite_audio'}
    events=di_onsets(dry,rate);hop=max(1,round(.01*rate));attack_len=max(1,round(.03*rate))
    minimum=max(1,round(.02*rate));rows=[];skipped=[]
    for index,start in enumerate(events):
        limit=events[index+1] if index+1<len(events) else len(dry)
        attack_end=start+attack_len
        if limit<attack_end+minimum:
            skipped.append({'start_sample':start,'reason':'event_too_short'});continue
        ends=[_voiced_end(x,start,limit,attack_len,hop) for x in (dry,left,right)]
        if any(end is None for end in ends):
            return {**invalid,'reason':'silent_event_in_paired_signal','failed_event_sample':start}
        common_end=min(ends)
        if common_end<attack_end+minimum:
            skipped.append({'start_sample':start,'reason':'insufficient_common_sustain'});continue
        def delta(lo,hi):
            ap=float(np.mean(left[lo:hi]**2));bp=float(np.mean(right[lo:hi]**2))
            if min(ap,bp)<=1e-24:return None
            return 10*math.log10(bp/ap)
        attack=delta(start,attack_end);sustain=delta(attack_end,common_end)
        if attack is None or sustain is None:return {**invalid,'reason':'zero_paired_window_energy'}
        rows.append({'start_sample':start,'attack_end_sample':attack_end,'common_end_sample':common_end,
                     'di_end_sample':ends[0],'a_end_sample':ends[1],'b_end_sample':ends[2],
                     'attack_db':attack,'common_sustain_db':sustain,
                     'attack_common_sustain_db':ATTACK_WEIGHT*attack+SUSTAIN_WEIGHT*sustain,
                     'sustain_duration_delta_ms':1000*(ends[2]-ends[1])/rate})
    if not rows:return {**invalid,'reason':'no_valid_di_events','skipped_events':skipped}
    attack=float(np.median([r['attack_db'] for r in rows]));sustain=float(np.median([r['common_sustain_db'] for r in rows]))
    return {**invalid,'valid':True,'reason':None,'events':rows,'skipped_events':skipped,
            'attack_db':attack,'common_sustain_db':sustain,'attack_common_sustain_db':ATTACK_WEIGHT*attack+SUSTAIN_WEIGHT*sustain,
            'sustain_duration_delta_ms':float(np.median([r['sustain_duration_delta_ms'] for r in rows])),
            'aggregation':'median attack and sustain dB per DI event; weighted 63:37',
            'endpoint_policy':'own first-30ms peak -30dB; 3 consecutive 10ms frames; common end capped by DI release/next onset',
            'release_and_extra_sustain_in_level':False,
            'frequency_weighted_diagnostic':_k_diagnostic(left,right,rate,rows)}



def _k_diagnostic(left,right,rate,rows):
    """K-filter full signals once, then use the unchanged paired raw windows.

    Not LUFS: no BS.1770 block integration/gating or calibrated SPL is implied.
    It remains diagnostic so frequency weighting cannot silently move adoption.
    """
    from pyloudnorm import Meter
    from podgoai.analyze.weighting import CENTERS,k_power_response
    invalid={'valid':False,'primary':False,'model':'k_weighted_attack63_common_sustain37_v1',
             'unit':'dB K-weighted energy ratio','is_lufs':False}
    if rate/2<=1682:return {**invalid,'reason':'sample_rate_too_low'}
    filtered=[]
    for source in (left,right):
        signal=source.copy()
        for stage in Meter(rate,filter_class='DeMan')._filters.values():
            signal=stage.apply_filter(signal)
        if not np.isfinite(signal).all():return {**invalid,'reason':'non_finite_filtered_audio'}
        filtered.append(signal)
    values=[]
    for row in rows:
        point=[]
        for lo,hi in ((row['start_sample'],row['attack_end_sample']),
                      (row['attack_end_sample'],row['common_end_sample'])):
            ap=float(np.mean(filtered[0][lo:hi]**2));bp=float(np.mean(filtered[1][lo:hi]**2))
            if min(ap,bp)<=1e-24:return {**invalid,'reason':'zero_paired_window_energy'}
            point.append(10*math.log10(bp/ap))
        values.append(point)
    attack,sustain=np.median(values,axis=0)
    centers=[f for f in CENTERS if f<rate/2]
    gains=10*np.log10(k_power_response(centers,rate))
    return {**invalid,'valid':True,'reason':None,'attack_db':float(attack),
            'common_sustain_db':float(sustain),
            'attack_common_sustain_db':float(ATTACK_WEIGHT*attack+SUSTAIN_WEIGHT*sustain),
            'window_policy':'same DI onsets and raw A/B common endpoints as primary; filtering never selects windows',
            'centers_hz':centers,'response_at_centers_db':gains.tolist(),
            'frequency_policy':'continuous DeMan K filter; centers describe response, not tone-similarity weights',
            'calibrated_for_user':False}


def clip_value(clip,metric=METRIC):
    if metric==METRIC:
        report=clip.get('event_level') or {}
        return report.get('attack_common_sustain_db') if report.get('valid') and report.get('model')==MODEL else None
    if metric=='bs1770':
        report=(((clip.get('perceptual') or {}).get('standard') or {}).get('loudness') or {})
        return report.get('integrated_delta_lu') if report.get('valid') else None
    return clip.get('active_rms_db')


def aggregate(clips,metric=METRIC):
    if metric=='a_mode':
        from podgoai.analyze.modal_level import aggregate as modal
        return modal(clips)
    values=[clip_value(c,metric) for c in clips]
    valid=bool(values) and all(v is not None and np.isfinite(v) for v in values)
    return {'valid':valid,'metric':metric,'model':MODEL if metric==METRIC else metric,
            'unit':'LU' if metric=='bs1770' else 'dB',
            'b_minus_a_db':float(np.median(values)) if valid else None,'files':len(values),
            'aggregation':'median display only; each file must pass'}

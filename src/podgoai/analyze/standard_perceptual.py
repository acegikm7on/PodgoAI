"""BS.1770/EBU loudness and ViSQOL Audio; separate level and similarity units."""
from functools import lru_cache
from importlib.metadata import version
import math
import numpy as np

MODEL='bs1770_visqol_audio_v1'


def _finite(x):
    return float(x) if np.isfinite(x) else None


def _blocks(x,rate,seconds):
    width=round(seconds*rate);hop=round(.1*rate)
    if len(x)<width:return np.zeros(0)
    sums=np.r_[0.,np.cumsum(np.asarray(x,dtype=float)**2)]
    starts=np.arange(0,len(x)-width+1,hop)
    return (sums[starts+width]-sums[starts])/width


def _lufs(power):
    with np.errstate(divide='ignore',invalid='ignore'):
        return -.691+10*np.log10(power)


def loudness_pair(a,b,di,rate):
    import pyloudnorm as pyln
    if len(a)<round(.4*rate):return {'valid':False,'reason':'less_than_400ms'}
    meter=pyln.Meter(rate,filter_class='DeMan')
    with np.errstate(divide='ignore',invalid='ignore'):
        ia=_finite(meter.integrated_loudness(a));ib=_finite(meter.integrated_loudness(b))
    weighted=[]
    for x in (a,b):
        y=np.array(x,dtype=float,copy=True)
        for stage in meter._filters.values(): y=stage.apply_filter(y)
        weighted.append(y)
    reports={}
    for key,seconds in (('momentary',.4),('short_term',3.)):
        pa,pb=(_blocks(x,rate,seconds) for x in weighted)
        pd=_blocks(di,rate,seconds)
        la,lb=_lufs(pa),_lufs(pb)
        active=(pd>0)&(pd>=pd.max()*1e-4) if pd.size else np.zeros(0,dtype=bool)
        select=active & np.isfinite(la) & np.isfinite(lb)
        delta=lb[select]-la[select]
        row={'window_seconds':seconds,'hop_seconds':.1,'standard_meter_gated':False,
             'active_selection':'same DI windows, -40 dB from strongest DI block; applied only to paired summary',
             'total_windows':len(pd),'selected_windows':int(np.sum(select)),
             'median_delta_lu':float(np.median(delta)) if delta.size else None,
             'p10_delta_lu':float(np.quantile(delta,.1)) if delta.size else None,
             'p90_delta_lu':float(np.quantile(delta,.9)) if delta.size else None,
             'dynamic_regions':{}}
        if np.any(select):
            q1,q2=np.quantile(pd[select],[1/3,2/3])
            for name,mask in [('soft',pd<=q1),('medium',(pd>q1)&(pd<=q2)),('loud',pd>q2)]:
                values=(lb-la)[select & mask]
                row['dynamic_regions'][name]={'windows':len(values),'median_delta_lu':float(np.median(values)) if values.size else None}
        reports[key]=row
    return {'valid':ia is not None and ib is not None,'model':'ITU-R BS.1770-4 DeMan / EBU M,S,I',
            'implementation':'pyloudnorm '+version('pyloudnorm'), 'unit':'LU','target_delta_lu':0.,
            'integrated_a_lufs':ia,'integrated_b_lufs':ib,
            'integrated_delta_lu':ib-ia if ia is not None and ib is not None else None,
            **reports,'scope':'mono digital signal loudness; not calibrated SPL or full-band masking'}


@lru_cache(maxsize=1)
def _visqol_api():
    import os
    os.environ.setdefault('NUMBA_NUM_THREADS','4')
    from visqol import VisqolApi
    api=VisqolApi();api.create(mode='audio')
    return api


def tone_similarity(a,b,rate):
    if len(a)<rate:return {'valid':False,'reason':'less_than_one_second_for_audio_patches'}
    if rate!=48000:
        from scipy.signal import resample_poly
        gcd=math.gcd(int(rate),48000)
        a=resample_poly(a,48000//gcd,rate//gcd);b=resample_poly(b,48000//gcd,rate//gcd)
    result=_visqol_api().measure_from_arrays(np.asarray(a,dtype=float),np.asarray(b,dtype=float),sample_rate=48000)
    score=_finite(result.vnsim);mos=_finite(result.moslqo)
    return {'valid':score is not None and mos is not None,'model':'ViSQOL Audio',
            'implementation':'visqol-python '+version('visqol-python')+' (independent Python port)',
            'reference_implementation':'google/visqol; this runtime is not the Google C++ binary',
            'normalization':'ViSQOL native whole-signal RMS/SPL matching; loudness measured separately on unmodified audio',
            'sample_rate':48000,'nsim':score,'nsim_unit':'dimensionless, higher means more similar',
            'mos_lqo':mos,'mos_scope':'audio-quality model estimate, not guitar preference or similarity probability',
            'frequency_centers_hz':[float(x) for x in result.center_freq_bands],
            'per_band_nsim':[_finite(x) for x in result.fvnsim]}


def report(a,b,di,rate,*,include_visqol=True):
    arrays=[np.asarray(x,dtype=float).reshape(-1) for x in (a,b,di)]
    n=min(map(len,arrays));a,b,di=[x[:n] for x in arrays]
    if n==0 or rate<=0 or not all(np.isfinite(x).all() for x in arrays):
        return {'model':MODEL,'complete':False,'loudness':{'valid':False},'tone_similarity':{'valid':False},'reason':'invalid_audio'}
    out={'model':MODEL,'loudness':{},'tone_similarity':{},'calibrated_for_user':False}
    steps=[('loudness',loudness_pair,(a,b,di,rate))]
    if include_visqol:
        steps.append(('tone_similarity',tone_similarity,(a,b,rate)))
    else:
        out['tone_similarity']={'valid':False,'skipped':True,'reason':'skipped_during_search'}
    for name,fn,args in steps:
        try:out[name]=fn(*args)
        except Exception as exc:out[name]={'valid':False,'reason':type(exc).__name__+': '+str(exc)}
    out['complete']=bool(out['loudness'].get('valid') and (out['tone_similarity'].get('valid') if include_visqol else True))
    return out

"""Shared conservative tone importance; K-weighted spectral level is a separate diagnostic.

Weights are a heuristic common profile, not validated full-band masking or a
psychoacoustic model. Raw spectra and explicit per-band limits stay unchanged.
"""
import math
import numpy as np

PROFILE = 'guitar_common_conservative_v1'
CENTERS = (31.25,62.5,125.,250.,500.,1000.,2000.,4000.,8000.,16000.)
WEIGHTS = (.04,.06,.10,.12,.13,.14,.14,.12,.09,.06)


def weighted_mae(values):
    if not isinstance(values,(list,tuple,np.ndarray)):
        return None
    try:
        a=np.asarray(values,dtype=float)
    except (TypeError,ValueError):
        return None
    if a.shape!=(len(WEIGHTS),) or not np.isfinite(a).all():return None
    return float(np.dot(np.abs(a),WEIGHTS))


def metadata():
    return {'profile':PROFILE,'centers_hz':list(CENTERS),'tone_weights':list(WEIGHTS),
            'scope':'common effect-independent tone ranking; explicit band limits remain hard constraints',
            'loudness':'separate K-weighted spectral delta; not integrated LUFS or full-mix masking'}


def k_power_response(freqs,rate):
    """Magnitude-squared DeMan K response on FFT bins, not a time-gated LUFS meter.

    General-rate bilinear parameters match BS.1770's published 48kHz stages.
    Reference design: pyloudnorm DeMan filters / Brecht DeMan loudness.py.
    """
    f=np.asarray(freqs,dtype=float)
    if rate<=0 or rate/2<=1682:raise ValueError('sample rate too low for K response')
    k=math.tan(math.pi*1681.9744509555319/rate);q=.7071752369554193
    vh=10**(3.99984385397/20);vb=vh**.499666774155;den=1+k/q+k*k
    shelf_b=np.array([vh+vb*k/q+k*k,2*(k*k-vh),vh-vb*k/q+k*k])/den
    shelf_a=np.array([1.,2*(k*k-1)/den,(1-k/q+k*k)/den])
    k=math.tan(math.pi*38.13547087613982/rate);q=.5003270373253953;den=1+k/q+k*k
    hp_b=np.array([1.,-2.,1.]);hp_a=np.array([1.,2*(k*k-1)/den,(1-k/q+k*k)/den])
    z=np.exp(-2j*np.pi*f/rate)
    response=np.ones(f.shape,dtype=float)
    for b,a in ((shelf_b,shelf_a),(hp_b,hp_a)):
        h=(b[0]+b[1]*z+b[2]*z*z)/(a[0]+a[1]*z+a[2]*z*z)
        response*=np.abs(h)**2
    return response


def k_spectral_db(freqs,power):
    if power is None or len(freqs)<2:return None
    rate=2*float(freqs[-1])
    if rate/2<=1682:return None
    total=float(np.dot(np.asarray(power,dtype=float),k_power_response(freqs,rate)))
    return 10*math.log10(total) if total>0 and math.isfinite(total) else None

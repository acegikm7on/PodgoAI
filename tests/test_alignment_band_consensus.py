import numpy as np
from podgoai.analyze.alignment import residual_delay


def test_colored_envelope_bands_must_agree_and_audio_is_not_modified():
    from scipy.signal import butter,sosfilt
    rate=48000;rng=np.random.default_rng(20);n=rate*2;t=np.arange(n)/rate
    low=sosfilt(butter(3,[90,300],fs=rate,btype='bandpass',output='sos'),rng.normal(size=n))
    mid=sosfilt(butter(3,[400,1000],fs=rate,btype='bandpass',output='sos'),rng.normal(size=n))
    high=sosfilt(butter(3,[1500,4000],fs=rate,btype='bandpass',output='sos'),rng.normal(size=n))
    a=low*(1+.8*np.sin(2*np.pi*2*t))+mid*(1+.8*np.sin(2*np.pi*3.7*t))+high*(1+.8*np.sin(2*np.pi*5.1*t))
    b=.05*low*(1+.8*np.sin(2*np.pi*2*t))+mid*(1+.8*np.sin(2*np.pi*3.7*t))+high*(1+.8*np.sin(2*np.pi*5.1*t))
    lag=1800;b=np.r_[np.zeros(lag),b[:-lag]];original=a.copy()
    r=residual_delay(a,b,rate)
    assert r['verified'] and abs(r['lag_samples']-lag)<=48
    assert np.array_equal(a,original)


def test_unrelated_noise_or_silence_never_establishes_alignment():
    rng=np.random.default_rng(21)
    assert not residual_delay(rng.normal(size=48000),rng.normal(size=48000),48000)['verified']
    assert not residual_delay(np.zeros(48000),np.zeros(48000),48000)['verified']


def test_log_envelope_validates_compressed_signal_without_lowering_confidence():
    rate=48000;rng=np.random.default_rng(31);n=rate*2;t=np.arange(n)/rate
    envelope=np.exp(2.5*np.sin(2*np.pi*2.3*t)+np.sin(2*np.pi*4.7*t))
    carrier=rng.normal(size=n)
    a=envelope*carrier;b=envelope**.2*carrier
    lag=1872;b=np.r_[np.zeros(lag),b[:-lag]]
    r=residual_delay(a,b,rate,_band_fallback=False,_envelope_mode='log')
    assert r['verified'] and abs(r['lag_samples']-lag)<=48
    assert r['correlation']>=.7 and r['peak_margin']>=.02


def test_log_consensus_rejects_unrelated_quiet_noise():
    from podgoai.analyze.alignment import _band_consensus
    rng=np.random.default_rng(32)
    assert _band_consensus(rng.normal(size=96000),rng.normal(size=96000)*1e-5,48000,100) is None

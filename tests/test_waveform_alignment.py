"""Waveform segment-consensus DI-to-output delay on compressed output. Offline; no USB or audio."""
import numpy as np

from podgoai.analyze.alignment import residual_delay, waveform_delay

RATE = 48000


def plucks(seconds, seed, rate=RATE):
    """Decaying harmonic notes with sharp onsets, like a DI of picked notes."""
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    signal = np.zeros(n)
    t = np.arange(int(.45 * rate)) / rate
    for start in range(int(.2 * rate), n - len(t), int(.5 * rate)):
        f = rng.uniform(100., 400.)  # varied pitch, so no repeated period fools the peak
        note = sum(np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6)) / h for h in (1, 2, 3, 4))
        signal[start:start + len(t)] += note * np.exp(-3 * t) * .3
    return signal


def high_gain(dry, lag, rate=RATE, seed=3):
    """Hard clipping, a noise floor and a long decay: the level envelope is flat."""
    rng = np.random.default_rng(seed)
    clipped = np.tanh(40 * dry)
    from scipy.signal import butter, sosfilt
    tone = sosfilt(butter(2, [120, 3500], fs=rate, btype='bandpass', output='sos'), clipped)
    wet = tone * .25 + rng.normal(size=len(tone)) * .02
    return np.r_[np.zeros(lag), wet][:len(dry) + rate]


def test_waveform_consensus_verifies_compressed_high_gain_output():
    dry = plucks(14, 1)
    wet = high_gain(dry, 1837)
    envelope = residual_delay(dry, wet, RATE, _band_fallback=False)
    assert not envelope['verified']  # the level envelope alone cannot decide this
    found = residual_delay(dry, wet, RATE)
    assert found['verified'] and found['method'] == 'waveform_segment_consensus'
    assert abs(found['lag_samples'] - 1837) <= 48  # chain filters add sub-ms group delay
    assert found['supporting_segments'] >= 3 and found['spread_ms'] <= 1.0
    assert found['chance_agreement_bound'] < 1e-2  # three independent 4 s segments
    assert found['broadband_diagnostic']['verified'] is False


def test_waveform_delay_rejects_unrelated_silent_or_single_segment_evidence():
    dry = plucks(14, 1)
    rng = np.random.default_rng(5)
    assert not waveform_delay(dry, rng.normal(size=len(dry)), RATE)['verified']
    assert not waveform_delay(np.zeros(RATE * 8), np.zeros(RATE * 8), RATE)['verified']
    assert not waveform_delay(dry[:RATE], high_gain(dry, 500)[:RATE], RATE)['verified']
    # Only one 4 s stretch is related; the rest is a different performance.
    wet = high_gain(plucks(14, 2), 1837)
    wet[4 * RATE:8 * RATE] = high_gain(dry, 1837)[4 * RATE:8 * RATE]
    assert not waveform_delay(dry, wet, RATE)['verified']
    assert np.array_equal(dry, plucks(14, 1))

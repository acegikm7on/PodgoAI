from __future__ import annotations

import numpy as np
import pytest

from audio_analysis_signals import (
    DEFAULT_SAMPLE_RATE,
    GUITAR_DI_RMS_DBFS,
    NONLINEAR_LEVELS_DBFS,
    add_white_noise_dbfs,
    amplitude_sweep,
    impulse,
    log_sweep,
    multitone,
    rms_dbfs,
    shift_samples,
    sine,
    tone_burst,
    white_noise,
)


@pytest.mark.parametrize(
    "signal",
    [
        sine(440.0, 1.0),
        white_noise(1.0),
        multitone((110.0, 440.0, 1760.0), 1.0),
        log_sweep(1.0, 40.0, 18_000.0),
    ],
)
def test_common_excitation_signals_have_configured_rms(signal):
    assert rms_dbfs(signal) == pytest.approx(GUITAR_DI_RMS_DBFS, abs=1e-10)


def test_nonlinear_level_steps_and_absolute_noise_floor():
    signal = amplitude_sweep(220.0, hold_s=0.25)
    step = int(0.25 * DEFAULT_SAMPLE_RATE)
    measured = [rms_dbfs(signal[i * step : (i + 1) * step]) for i in range(3)]
    assert measured == pytest.approx(NONLINEAR_LEVELS_DBFS, abs=1e-10)

    clean = sine(440.0, 1.0)
    noisy = add_white_noise_dbfs(clean, -65.0, seed=13)
    measured_noise = noisy - clean
    assert rms_dbfs(measured_noise) == pytest.approx(-65.0, abs=1e-10)
    assert rms_dbfs(noisy) == pytest.approx(GUITAR_DI_RMS_DBFS, abs=0.01)


def test_impulse_peak_burst_level_and_controlled_non_circular_shift():
    impulse_signal = impulse(0.1, peak_dbfs=-6.0)
    assert 20.0 * np.log10(np.max(np.abs(impulse_signal))) == pytest.approx(-6.0)

    burst = tone_burst(220.0, 1.0, 0.25, level_dbfs=-28.0, start_s=0.2)
    active = burst[int(0.2 * DEFAULT_SAMPLE_RATE) : int(0.45 * DEFAULT_SAMPLE_RATE)]
    assert rms_dbfs(active) == pytest.approx(-28.0, abs=1e-10)

    source = np.arange(8, dtype=np.float64)
    delayed = shift_samples(source, 2)
    assert delayed.tolist() == [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    advanced = shift_samples(source, -2)
    assert advanced.tolist() == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 0.0]

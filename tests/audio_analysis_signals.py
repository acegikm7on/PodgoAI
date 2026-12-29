"""Deterministic, level-controlled signals for offline analyzer validation.

These are test fixtures, not product APIs. Levels are digital RMS dBFS unless
the helper explicitly says peak. A -28 dBFS target is a configurable guitar-DI
test reference, not a calibrated POD Go input specification.
"""
from __future__ import annotations

import math

import numpy as np


DEFAULT_SAMPLE_RATE = 48_000
GUITAR_DI_RMS_DBFS = -28.0
NONLINEAR_LEVELS_DBFS = (-36.0, -28.0, -18.0)


def rms_dbfs(samples: np.ndarray) -> float:
    """Return full-buffer RMS in dBFS, or negative infinity for silence."""
    data = np.asarray(samples, dtype=np.float64).reshape(-1)
    if not data.size:
        raise ValueError("samples must not be empty")
    rms = float(np.sqrt(np.mean(np.square(data))))
    return 20.0 * math.log10(rms) if rms > 0.0 else -math.inf


def _scale_rms(samples: np.ndarray, level_dbfs: float) -> np.ndarray:
    data = np.asarray(samples, dtype=np.float64)
    current = float(np.sqrt(np.mean(np.square(data)))) if data.size else 0.0
    if current <= 0.0 or not math.isfinite(current):
        raise ValueError("cannot set RMS level on empty or silent signal")
    target = 10.0 ** (float(level_dbfs) / 20.0)
    return data * (target / current)


def set_rms_dbfs(samples: np.ndarray, level_dbfs: float) -> np.ndarray:
    """Return a copy scaled to the requested finite-buffer RMS dBFS."""
    return _scale_rms(np.asarray(samples, dtype=np.float64), level_dbfs)


def sine(
    frequency_hz: float,
    duration_s: float,
    *,
    samplerate: int = DEFAULT_SAMPLE_RATE,
    level_dbfs: float = GUITAR_DI_RMS_DBFS,
    phase_rad: float = 0.0,
) -> np.ndarray:
    """Generate a sine with exactly normalized finite-buffer RMS."""
    if samplerate <= 0 or duration_s <= 0:
        raise ValueError("samplerate and duration_s must be positive")
    if not 0.0 < frequency_hz < samplerate / 2.0:
        raise ValueError("frequency_hz must be between zero and Nyquist")
    count = max(1, int(round(duration_s * samplerate)))
    time = np.arange(count, dtype=np.float64) / float(samplerate)
    return _scale_rms(np.sin(2.0 * np.pi * frequency_hz * time + phase_rad), level_dbfs)


def white_noise(
    duration_s: float,
    *,
    samplerate: int = DEFAULT_SAMPLE_RATE,
    level_dbfs: float = GUITAR_DI_RMS_DBFS,
    seed: int = 0,
) -> np.ndarray:
    """Generate seeded white noise normalized to the requested RMS dBFS."""
    if samplerate <= 0 or duration_s <= 0:
        raise ValueError("samplerate and duration_s must be positive")
    count = max(1, int(round(duration_s * samplerate)))
    noise = np.random.default_rng(seed).standard_normal(count)
    return _scale_rms(noise, level_dbfs)


def impulse(
    duration_s: float,
    *,
    samplerate: int = DEFAULT_SAMPLE_RATE,
    peak_dbfs: float = -6.0,
    offset_s: float = 0.005,
) -> np.ndarray:
    """Generate a single impulse; its amplitude is specified as peak dBFS."""
    if samplerate <= 0 or duration_s <= 0 or offset_s < 0:
        raise ValueError("invalid samplerate, duration_s, or offset_s")
    count = max(1, int(round(duration_s * samplerate)))
    index = int(round(offset_s * samplerate))
    if index >= count:
        raise ValueError("offset_s must fall inside the signal")
    result = np.zeros(count, dtype=np.float64)
    result[index] = 10.0 ** (float(peak_dbfs) / 20.0)
    return result


def log_sweep(
    duration_s: float,
    start_hz: float,
    end_hz: float,
    *,
    samplerate: int = DEFAULT_SAMPLE_RATE,
    level_dbfs: float = GUITAR_DI_RMS_DBFS,
) -> np.ndarray:
    """Generate a phase-continuous exponential sweep with normalized RMS."""
    if samplerate <= 0 or duration_s <= 0:
        raise ValueError("samplerate and duration_s must be positive")
    nyquist = samplerate / 2.0
    if not 0.0 < start_hz < nyquist or not 0.0 < end_hz < nyquist:
        raise ValueError("sweep frequencies must be between zero and Nyquist")
    if start_hz == end_hz:
        raise ValueError("start_hz and end_hz must differ")
    count = max(1, int(round(duration_s * samplerate)))
    time = np.arange(count, dtype=np.float64) / float(samplerate)
    rate = math.log(end_hz / start_hz) / duration_s
    phase = 2.0 * np.pi * start_hz * np.expm1(rate * time) / rate
    return _scale_rms(np.sin(phase), level_dbfs)


def multitone(
    frequencies_hz: tuple[float, ...] | list[float],
    duration_s: float,
    *,
    samplerate: int = DEFAULT_SAMPLE_RATE,
    level_dbfs: float = GUITAR_DI_RMS_DBFS,
) -> np.ndarray:
    """Generate a deterministic equal-amplitude multi-tone signal."""
    if not frequencies_hz or len(set(frequencies_hz)) != len(frequencies_hz):
        raise ValueError("frequencies_hz must contain distinct frequencies")
    count = max(1, int(round(duration_s * samplerate)))
    time = np.arange(count, dtype=np.float64) / float(samplerate)
    signal = np.zeros(count, dtype=np.float64)
    for index, frequency in enumerate(frequencies_hz):
        if not 0.0 < frequency < samplerate / 2.0:
            raise ValueError("each frequency must be between zero and Nyquist")
        # Fixed, non-aligned phases reduce pathological crest-factor peaks.
        phase = (index * 0.6180339887498949 % 1.0) * 2.0 * np.pi
        signal += np.sin(2.0 * np.pi * frequency * time + phase)
    return _scale_rms(signal, level_dbfs)


def amplitude_sweep(
    frequency_hz: float,
    levels_dbfs: tuple[float, ...] = NONLINEAR_LEVELS_DBFS,
    hold_s: float = 0.25,
    *,
    samplerate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Generate consecutive fixed-level sine segments for nonlinear tests."""
    if not levels_dbfs:
        raise ValueError("levels_dbfs must not be empty")
    return np.concatenate(
        [
            sine(
                frequency_hz,
                hold_s,
                samplerate=samplerate,
                level_dbfs=level,
            )
            for level in levels_dbfs
        ]
    )


def tone_burst(
    frequency_hz: float,
    duration_s: float,
    burst_s: float,
    *,
    samplerate: int = DEFAULT_SAMPLE_RATE,
    level_dbfs: float = GUITAR_DI_RMS_DBFS,
    start_s: float = 0.0,
) -> np.ndarray:
    """Generate a gated sine with the active burst normalized to RMS dBFS."""
    if samplerate <= 0 or duration_s <= 0 or burst_s <= 0 or start_s < 0:
        raise ValueError("invalid samplerate, duration, burst, or start")
    if not 0.0 < frequency_hz < samplerate / 2.0:
        raise ValueError("frequency_hz must be between zero and Nyquist")
    count = max(1, int(round(duration_s * samplerate)))
    start = int(round(start_s * samplerate))
    end = min(count, start + int(round(burst_s * samplerate)))
    if start >= count or end <= start:
        raise ValueError("burst must overlap the signal")
    time = np.arange(count, dtype=np.float64) / float(samplerate)
    result = np.zeros(count, dtype=np.float64)
    result[start:end] = _scale_rms(
        np.sin(2.0 * np.pi * frequency_hz * time[start:end]),
        level_dbfs,
    )
    return result


def add_white_noise_dbfs(
    samples: np.ndarray,
    noise_dbfs: float = -65.0,
    *,
    seed: int = 1,
) -> np.ndarray:
    """Add independent white noise at an absolute RMS dBFS level."""
    data = np.asarray(samples, dtype=np.float64).reshape(-1)
    if not data.size:
        raise ValueError("samples must not be empty")
    noise = np.random.default_rng(seed).standard_normal(data.size)
    return data + _scale_rms(noise, noise_dbfs)


def shift_samples(samples: np.ndarray, shift: int) -> np.ndarray:
    """Shift by integer samples without circular wrap; output length is unchanged."""
    data = np.asarray(samples).reshape(-1)
    result = np.zeros_like(data)
    if abs(shift) >= data.size:
        return result
    if shift > 0:
        result[shift:] = data[:-shift]
    elif shift < 0:
        result[:shift] = data[-shift:]
    else:
        result[:] = data
    return result
